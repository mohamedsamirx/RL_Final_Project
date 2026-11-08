"""Evaluate the trained V20 MLP reserve selector on the five study windows."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.adaptive_reserve import MLPReserve
from solar_bidding.dab_net_v2 import ConcaveValueCritic

from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_stress_regime, evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v20_adaptive_reserve"
SEEDS = [42, 43, 44, 45, 46]
WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
STRESS_WINDOWS = {"oct_stress_2026", "jun_stress_2025"}
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)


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


def _worker(job):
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
    policy = MLPReserve(checkpoint=job["checkpoint"])
    entry = REGIMES[job["window"]]
    if job["window"] in STRESS_WINDOWS:
        result = evaluate_stress_regime(
            critic,
            job["window"],
            device,
            threshold=5000.0,
            reserve_policy=policy,
            p_d_grid=GRID6,
        )
        result["incremental_battery_aud"] = result["policy_incremental_battery_aud"]
        result["cycles_efc"] = result["policy_cycles_efc"]
    else:
        frame = load_frame(job["window"])
        mark = terminal_mark(frame, job["window"])
        summary, _ = evaluate_with_trajectory(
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
    result["policy"] = "mlp"
    result.update(job)
    return result


def main(
    workers: int = 3,
    checkpoint: str = "reports/v20_adaptive_reserve/selector_mlp.pt",
    prefix: str = "v20_mlp",
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ROOT / checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    jobs = []
    for seed in SEEDS:
        path = ROOT / f"reports/v19_stress_dfl/checkpoints/qp_grid6_seed_{seed}.pt"
        for window in WINDOWS:
            jobs.append(
                dict(
                    seed=seed,
                    path=str(path),
                    window=window,
                    checkpoint=str(checkpoint_path),
                )
            )
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(_worker, jobs), 1):
            rows.append(result)
            if index % 5 == 0 or index == len(jobs):
                print(f"evaluated {index}/{len(jobs)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / f"{prefix}_results.csv", index=False)

    per_window = (
        frame.groupby("window")
        .agg(
            mean_incremental_aud=("incremental_battery_aud", "mean"),
            std_incremental_aud=("incremental_battery_aud", "std"),
            mean_battery_capture=("battery_capture_ratio", "mean"),
            mean_hybrid_capture=("hybrid_capture_ratio", "mean"),
            mean_hybrid_incremental_aud=("spike_incremental_hybrid_aud", "mean"),
            mean_soc_before_spike=("soc_before_first_spike_mwh", "mean"),
            mean_missed_spikes=("missed_spike_intervals", "mean"),
            mean_cycles=("cycles_efc", "mean"),
            total_infeasible=("infeasible_intervals", "sum"),
        )
        .reset_index()
    )
    per_window.to_csv(OUT / f"{prefix}_per_window.csv", index=False)
    pivot = per_window.set_index("window")["mean_incremental_aud"]
    summary = dict(
        policy="mlp",
        stress_gain_oct_jun=float(
            pivot.get("oct_stress_2026", np.nan) + pivot.get("jun_stress_2025", np.nan)
        ),
        calm_cost_dec_jul_nov=float(
            pivot.get("dec_2025", np.nan)
            + pivot.get("jul_2025", np.nan)
            + pivot.get("fresh_nov_2026", np.nan)
        ),
        five_window_mean=float(pivot.mean()),
        worst_window=float(pivot.min()),
        per_window=per_window.to_dict("records"),
        total_infeasible=int(frame.infeasible_intervals.sum()),
    )
    (OUT / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--checkpoint", default="reports/v20_adaptive_reserve/selector_mlp.pt"
    )
    parser.add_argument("--prefix", default="v20_mlp")
    args = parser.parse_args()
    main(workers=args.workers, checkpoint=args.checkpoint, prefix=args.prefix)
