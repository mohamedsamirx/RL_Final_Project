"""Export precomputed October reserve trajectories for the interactive website."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import numpy as np
import torch

from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.model import Battery

from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import (
    evaluate_with_trajectory,
    perfect_foresight_oracle,
    stress_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "website/reserve_data.json"
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)
RESERVES = [0.0, 2.0, 4.0, 6.0, 8.0]


def main() -> None:
    torch.set_num_threads(1)
    regime = "oct_stress_2026"
    entry = REGIMES[regime]
    frame = load_frame(regime)
    mark = terminal_mark(frame, regime)
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4)
    critic.load_state_dict(
        torch.load(
            ROOT / "reports/v19_stress_dfl/checkpoints/qp_grid6_seed_42.pt",
            map_location="cpu",
            weights_only=False,
        )
    )
    critic.eval()
    oracle = perfect_foresight_oracle(
        frame, entry["start"], entry["steps"], battery, terminal=mark
    )
    prices = frame.RRP.iloc[entry["start"] : entry["start"] + entry["steps"]].to_numpy(float)
    mask = prices >= 5000.0
    oracle_spike = float(
        np.sum(
            (prices[mask] - battery.degradation_aud_mwh)
            * (5.0 / 60.0)
            * oracle["discharge_mw"][mask]
        )
    )
    policy_table = pd.read_csv(
        ROOT / "reports/v20_adaptive_reserve/v20_policy_summary.csv"
    ).set_index("policy")
    fixed0_calm = float(policy_table.loc["fixed0", "calm_cost_dec_jul_nov"])

    reserve_data = []
    for reserve in RESERVES:
        summary, trajectory = evaluate_with_trajectory(
            critic,
            frame,
            entry["start"],
            entry["steps"],
            battery,
            torch.device("cpu"),
            terminal=mark,
            reserve_mwh=reserve,
            p_d_grid=GRID6,
        )
        metrics = stress_metrics(
            trajectory,
            threshold=5000.0,
            battery_initial_mwh=battery.initial_mwh,
            degradation_aud_mwh=battery.degradation_aud_mwh,
            connection_mw=battery.connection_mw,
        )
        capture = (
            metrics["spike_battery_discharge_revenue_aud"] / oracle_spike
            if oracle_spike > 1e-9
            else float("nan")
        )
        rows = []
        for row in trajectory.itertuples(index=False):
            rows.append(
                dict(
                    t=str(row.timestamp),
                    p=round(float(row.price), 4),
                    e=round(float(row.energy_before_mwh), 4),
                    d=round(float(row.discharge_mw), 4),
                    r=round(float(row.reserve_mwh), 4),
                )
            )
        policy_name = f"fixed{int(reserve)}"
        policy = policy_table.loc[policy_name]
        reserve_data.append(
            dict(
                reserve_mwh=reserve,
                october_incremental_aud=round(
                    float(summary["incremental_battery_aud"]), 2
                ),
                june_incremental_aud=round(
                    float(policy["jun_incremental"]), 2
                ),
                june_capture=round(float(policy["jun_battery_capture"]), 4),
                calm_total_dec_jul_nov=round(
                    float(policy["calm_cost_dec_jul_nov"]), 2
                ),
                calm_cost_vs_r0=round(
                    fixed0_calm - float(policy["calm_cost_dec_jul_nov"]), 2
                ),
                five_window_mean=round(float(policy["five_window_mean"]), 2),
                worst_window=round(float(policy["worst_window"]), 2),
                october_capture=round(float(capture), 4),
                soc_before_first_spike_mwh=round(
                    float(metrics["soc_before_first_spike_mwh"]), 3
                ),
                missed_spike_intervals=int(metrics["missed_spike_intervals"]),
                infeasible_intervals=int(summary["infeasible_intervals"]),
                trajectory=rows,
            )
        )
    payload = dict(
        window=REGIMES[regime]["label"],
        start=str(frame.timestamp.iloc[entry["start"]]),
        end=str(frame.timestamp.iloc[entry["start"] + entry["steps"] - 1]),
        threshold_aud_mwh=5000.0,
        source=dict(
            critic="reports/v19_stress_dfl/checkpoints/qp_grid6_seed_42.pt",
            evaluation="scripts/v19_evaluation.py",
            note="Precomputed V20/V21 simulation; no browser policy recomputation.",
        ),
        reserves=reserve_data,
    )
    OUT.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            dict(
                output=str(OUT),
                rows=sum(len(item["trajectory"]) for item in reserve_data),
                reserves=RESERVES,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
