"""V20 fixed-versus-adaptive reserve study.

The critic is the frozen `qp_grid6` model (six-band grid, no reserve).  The
reserve is a test-time policy overlay, so every row differs only in the reserve
rule, not in the critic or the six-band action space.

Fixed reserves: 0, 2, 4, 6, 8 MWh.
Adaptive rules: SOC-scaled, volatility-triggered, evening-window, and a causal
risk score.  All rules use only current SOC, lagged prices, lagged solar and
the interval timestamp.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.adaptive_reserve import policy_registry
from solar_bidding.dab_net_v2 import ConcaveValueCritic

from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_stress_regime, evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v20_adaptive_reserve"
SEEDS = [42, 43, 44, 45, 46]
WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
STRESS_WINDOWS = {"oct_stress_2026", "jun_stress_2025"}
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)
POLICIES = [
    "fixed0",
    "fixed2",
    "fixed4",
    "fixed6",
    "fixed8",
    "soc_scaled",
    "volatility",
    "evening",
    "risk_score",
    "spike_guard",
]


def _battery():
    from solar_bidding.model import Battery

    return Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )


def _worker(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
    critic.load_state_dict(
        torch.load(job["path"], map_location=device, weights_only=False)
    )
    critic.eval()
    policy = policy_registry()[job["policy"]]
    regime = job["window"]
    entry = REGIMES[regime]
    if regime in STRESS_WINDOWS:
        result = evaluate_stress_regime(
            critic,
            regime,
            device,
            threshold=5000.0,
            reserve_policy=policy,
            p_d_grid=GRID6,
        )
        result["incremental_battery_aud"] = result["policy_incremental_battery_aud"]
        result["cycles_efc"] = result["policy_cycles_efc"]
    else:
        frame = load_frame(regime)
        mark = terminal_mark(frame, regime)
        summary, _trajectory = evaluate_with_trajectory(
            critic,
            frame,
            entry["start"],
            entry["steps"],
            _battery(),
            device,
            terminal=mark,
            reserve_policy=policy,
            p_d_grid=GRID6,
        )
        result = summary
        result["battery_capture_ratio"] = np.nan
        result["hybrid_capture_ratio"] = np.nan
        result["spike_incremental_hybrid_aud"] = np.nan
        result["soc_before_first_spike_mwh"] = np.nan
        result["missed_spike_intervals"] = np.nan
    result.update(job)
    return result


def _paired(frame: pd.DataFrame, a: str, b: str, window: str, metric: str) -> dict:
    left = (
        frame[(frame.policy == a) & (frame.window == window)]
        .sort_values("seed")[metric]
        .to_numpy()
    )
    right = (
        frame[(frame.policy == b) & (frame.window == window)]
        .sort_values("seed")[metric]
        .to_numpy()
    )
    diff = left - right
    n = len(diff)
    from scipy import stats

    crit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
    se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return dict(
        policy_a=a,
        policy_b=b,
        window=window,
        metric=metric,
        mean=float(np.mean(diff)),
        std=float(np.std(diff, ddof=1)) if n > 1 else 0.0,
        ci95_low=float(np.mean(diff) - crit * se),
        ci95_high=float(np.mean(diff) + crit * se),
        positive_seeds=int((diff > 0).sum()),
        per_seed=diff.tolist(),
    )


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in SEEDS:
        path = ROOT / f"reports/v19_stress_dfl/checkpoints/qp_grid6_seed_{seed}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        for policy in POLICIES:
            for window in WINDOWS:
                jobs.append(
                    dict(
                        seed=seed,
                        path=str(path),
                        policy=policy,
                        window=window,
                    )
                )
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(_worker, jobs), 1):
            rows.append(result)
            if index % 20 == 0 or index == len(jobs):
                print(f"evaluated {index}/{len(jobs)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v20_reserve_grid.csv", index=False)

    per_policy_window = (
        frame.groupby(["policy", "window"])
        .agg(
            mean_incremental_aud=("incremental_battery_aud", "mean"),
            std_incremental_aud=("incremental_battery_aud", "std"),
            mean_battery_capture=("battery_capture_ratio", "mean"),
            mean_hybrid_capture=("hybrid_capture_ratio", "mean"),
            mean_hybrid_incremental_aud=("spike_incremental_hybrid_aud", "mean"),
            mean_soc_before_spike=("soc_before_first_spike_mwh", "mean"),
            mean_missed_spikes=("missed_spike_intervals", "mean"),
            mean_cycles=("cycles_efc", "mean"),
            total_infeasible_intervals=("infeasible_intervals", "sum"),
        )
        .reset_index()
    )
    per_policy_window.to_csv(OUT / "v20_per_policy_window.csv", index=False)

    # Policy-level trade-off: stress gain, calm cost, five-window mean, worst window.
    pivot = per_policy_window.pivot(
        index="policy", columns="window", values="mean_incremental_aud"
    )
    policy_summary = pd.DataFrame(index=pivot.index)
    policy_summary["stress_gain_oct_jun"] = (
        pivot["oct_stress_2026"] + pivot["jun_stress_2025"]
    )
    policy_summary["calm_cost_dec_jul_nov"] = (
        pivot["dec_2025"] + pivot["jul_2025"] + pivot["fresh_nov_2026"]
    )
    policy_summary["five_window_mean"] = pivot.mean(axis=1)
    policy_summary["worst_window"] = pivot.min(axis=1)
    policy_summary["oct_incremental"] = pivot["oct_stress_2026"]
    policy_summary["jun_incremental"] = pivot["jun_stress_2025"]
    capture = per_policy_window.pivot(
        index="policy", columns="window", values="mean_battery_capture"
    )
    policy_summary["oct_battery_capture"] = capture["oct_stress_2026"]
    policy_summary["jun_battery_capture"] = capture["jun_stress_2025"]
    policy_summary = policy_summary.reset_index()
    policy_summary.to_csv(OUT / "v20_policy_summary.csv", index=False)

    contrasts = []
    for adaptive in ["soc_scaled", "volatility", "evening", "risk_score"]:
        for baseline in ["fixed0", "fixed4", "fixed6"]:
            for window in WINDOWS:
                contrasts.append(
                    _paired(frame, adaptive, baseline, window, "incremental_battery_aud")
                )
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame.to_csv(OUT / "v20_contrasts.csv", index=False)

    summary = dict(
        seeds=SEEDS,
        windows=WINDOWS,
        policies=POLICIES,
        policy_summary=policy_summary.to_dict("records"),
        per_policy_window=per_policy_window.to_dict("records"),
        contrasts=contrasts,
        infeasibility=dict(
            total=int(frame.infeasible_intervals.sum()),
            by_policy=frame.groupby("policy").infeasible_intervals.sum().to_dict(),
        ),
    )
    (OUT / "v20_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
