"""Export V21 learned-critic versus hand-value trajectories for the website.

The comparison uses the existing V21 checkpoints and the same battery,
reserve level R=6, windows, and terminal marks as the attribution study.
Each seed is a real closed-loop trajectory, not an interpolation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.baseline_bids import heuristic_value_bid
from solar_bidding.model import Battery
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "website/v21_learning.json"
ATTRIBUTION = ROOT / "reports/v21_attribution/v21_attribution.csv"
CONTRASTS = ROOT / "reports/v21_attribution/v21_contrasts.csv"
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)
SEEDS = [42, 43, 44, 45, 46]
WINDOWS = {
    "oct_stress_2026": "October 2026 stress",
    "jun_stress_2025": "June 2025 stress",
    "dec_2025": "December 2025 calm",
}


def battery() -> Battery:
    return Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )


def rounded(values) -> list[float]:
    return [round(float(x), 6) for x in values]


def trajectory_payload(summary: dict, frame: pd.DataFrame) -> dict:
    terminal = float(summary["terminal_mark_aud"])
    initial = 10.0
    energy = frame.energy_after_mwh.to_numpy(float)
    reward = frame.reward_aud.to_numpy(float)
    cumulative = np.cumsum(reward)
    return dict(
        energy=rounded(energy),
        discharge=rounded(frame.discharge_mw),
        reward=rounded(reward),
        cumulative=rounded(cumulative),
        cumulative_net=rounded(cumulative + terminal * (energy - initial)),
        net_val_aud=round(float(summary["net_val_aud"]), 6),
        incremental_battery_aud=round(float(summary["incremental_battery_aud"]), 6),
        final_energy_mwh=round(float(summary["final_energy_mwh"]), 6),
        cycles_efc=round(float(summary["cycles_efc"]), 6),
    )


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    attribution = pd.read_csv(ATTRIBUTION)
    contrasts = pd.read_csv(CONTRASTS)
    data: dict = dict(
        schema=1,
        reserve_mwh=6.0,
        note=(
            "Learned critic versus hand-designed continuation value at the same "
            "reserve level R=6. One seed is displayed; the summary is the "
            "five-seed paired mean. These are V21 experiments, not the V46 rule."
        ),
        windows={},
    )
    for window, label in WINDOWS.items():
        entry = REGIMES[window]
        frame = load_frame(window)
        mark = terminal_mark(frame, window)
        start = int(entry["start"])
        steps = int(entry["steps"])
        times = [
            pd.to_datetime(frame.timestamp.iloc[start + i]).strftime("%Y-%m-%dT%H:%M:%S")
            for i in range(steps)
        ]
        prices = rounded(frame.RRP.iloc[start : start + steps])
        hand_summary, hand_frame = evaluate_with_trajectory(
            None,
            frame,
            start,
            steps,
            battery(),
            device,
            terminal=mark,
            reserve_mwh=0.0,
            bid_builder=lambda fr, t, e, b, cap: heuristic_value_bid(
                fr, t, e, b, cap, reserve_mwh=6.0
            ),
        )
        entry_payload = dict(
            key=window,
            label=label,
            times=times,
            prices=prices,
            terminal_mark_aud=round(float(mark), 6),
            hand=trajectory_payload(hand_summary, hand_frame),
            learned={},
        )
        for seed in SEEDS:
            critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
            checkpoint = ROOT / f"reports/v19_stress_dfl/checkpoints/qp_grid6_seed_{seed}.pt"
            critic.load_state_dict(
                torch.load(checkpoint, map_location=device, weights_only=False)
            )
            critic.eval()
            summary, frame_out = evaluate_with_trajectory(
                critic,
                frame,
                start,
                steps,
                battery(),
                device,
                terminal=mark,
                reserve_mwh=6.0,
                p_d_grid=GRID6,
            )
            payload = trajectory_payload(summary, frame_out)
            learned_row = attribution[
                (attribution.controller == "learned_critic_R6")
                & (attribution.window == window)
                & (attribution.seed == seed)
            ].iloc[0]
            hand_row = attribution[
                (attribution.controller == "heuristic_value_R6")
                & (attribution.window == window)
            ].iloc[0]
            diff = payload["incremental_battery_aud"] - entry_payload["hand"][
                "incremental_battery_aud"
            ]
            expected_diff = float(learned_row.incremental_battery_aud) - float(
                hand_row.incremental_battery_aud
            )
            if abs(diff - expected_diff) > 1e-3:
                raise ValueError(
                    f"{window} seed {seed}: {diff} != {expected_diff}"
                )
            entry_payload["learned"][str(seed)] = payload
            print(f"{window} seed {seed}: diff={diff:+.3f}")
        contrast = contrasts[
            (contrasts.controller_a == "learned_critic_R6")
            & (contrasts.controller_b == "heuristic_value_R6")
            & (contrasts.window == window)
        ].iloc[0]
        entry_payload["paired"] = dict(
            mean_aud=round(float(contrast["mean"]), 6),
            ci95_low=round(float(contrast["ci95_low"]), 6),
            ci95_high=round(float(contrast["ci95_high"]), 6),
            positive_seeds=int(contrast["positive_seeds"]),
        )
        data["windows"][window] = entry_payload
        print(f"exported {window}")
    OUT.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
