"""V19 stress holdouts: June 2025 NEM event and held-out synthetic stress.

The October 2026 window was used to develop the reserve size.  This script
evaluates the frozen V19 variants on two stress sets that were not used for
that development choice:

1. the June 2025 NEM wind-drought event (12 June 2025, up to AU$17,026/MWh);
2. three held-out synthetic block-bootstrap + GPD stress scenarios generated
   with seeds 999-1001, disjoint from the training simulator seed 20261107.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.stress import StressGenerator

from train_differentiable_hypograph_critic import load_training_data
from v19_evaluation import (
    DT_H,
    _battery,
    evaluate_stress_regime,
    evaluate_with_trajectory,
    perfect_foresight_oracle,
    stress_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v19_stress_dfl/holdout"
SEEDS = [42, 43, 44, 45, 46]
SYNTHETIC_SEEDS = [999, 1000, 1001]
MODELS = {
    "V17 C": "reports/v17_training_study/critic_combined_seed_{seed}.pt",
    "V18 C1_B0": "reports/v18_validation/factorial/checkpoints/D1_C1_B0_seed_{seed}.pt",
    "qp_grid6": "reports/v19_stress_dfl/checkpoints/qp_grid6_seed_{seed}.pt",
    "qp_reserve4": "reports/v19_stress_dfl/checkpoints/qp_reserve4_seed_{seed}.pt",
    "qp_reserve6": "reports/v19_stress_dfl/checkpoints/qp_reserve6_seed_{seed}.pt",
}
RESERVE = {
    "V17 C": (0.0, None),
    "V18 C1_B0": (0.0, None),
    "qp_grid6": (0.0, (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)),
    "qp_reserve4": (4.0, (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)),
    "qp_reserve6": (6.0, (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)),
}


def _synthetic_frame(seed: int) -> pd.DataFrame:
    path = OUT / f"synthetic_{seed}.csv"
    if path.exists():
        frame = pd.read_csv(path)
        frame["timestamp"] = pd.to_datetime(frame.timestamp)
        return frame
    historical = load_training_data()
    generator = StressGenerator(historical)
    frame = generator.generate(
        8,
        seed=seed,
        spike_probability=0.70,
        min_spike_aud_mwh=5000.0,
        magnitude_scale=2.0,
        max_spike_duration=18,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def _synthetic_metrics(critic, frame, reserve_mwh, p_d_grid, device):
    start = 288
    steps = len(frame) - start
    terminal = float(frame.RRP.iloc[:288].median())
    summary, trajectory = evaluate_with_trajectory(
        critic,
        frame,
        start,
        steps,
        _battery(),
        device,
        terminal=terminal,
        reserve_mwh=reserve_mwh,
        p_d_grid=p_d_grid,
    )
    metrics = stress_metrics(trajectory, threshold=5000.0)
    oracle = perfect_foresight_oracle(
        frame, start, steps, _battery(), terminal=terminal
    )
    prices = frame.RRP.iloc[start : start + steps].to_numpy(float)
    mask = prices >= 5000.0
    oracle_spike = float(
        np.sum(
            (prices[mask] - _battery().degradation_aud_mwh)
            * DT_H
            * oracle["discharge_mw"][mask]
        )
    )
    metrics["oracle_spike_revenue_aud"] = oracle_spike
    metrics["spike_capture_ratio"] = (
        metrics["spike_revenue_aud"] / oracle_spike if oracle_spike > 1e-9 else np.nan
    )
    metrics["oracle_net_val_aud"] = oracle["net_val_aud"]
    metrics["oracle_cycles_efc"] = oracle["cycles_efc"]
    metrics["policy_net_val_aud"] = summary["net_val_aud"]
    metrics["incremental_battery_aud"] = summary["incremental_battery_aud"]
    metrics["cycles_efc"] = summary["cycles_efc"]
    return metrics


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
    reserve_mwh, grid = RESERVE[job["model"]]
    if job["window"] == "jun_stress_2025":
        result = evaluate_stress_regime(
            critic,
            job["window"],
            device,
            threshold=5000.0,
            reserve_mwh=reserve_mwh,
            p_d_grid=grid,
        )
        result["incremental_battery_aud"] = result["policy_incremental_battery_aud"]
        result["cycles_efc"] = result["policy_cycles_efc"]
    else:
        frame = _synthetic_frame(int(job["window"].removeprefix("synthetic_")))
        result = _synthetic_metrics(critic, frame, reserve_mwh, grid, device)
    result.update(job)
    return result


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in SYNTHETIC_SEEDS:
        _synthetic_frame(seed)
    jobs = []
    for model in MODELS:
        for seed in SEEDS:
            path = ROOT / MODELS[model].format(seed=seed)
            for window in ["jun_stress_2025"] + [
                f"synthetic_{s}" for s in SYNTHETIC_SEEDS
            ]:
                jobs.append(dict(model=model, seed=seed, path=str(path), window=window))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(_worker, jobs), 1):
            rows.append(result)
            if index % 10 == 0 or index == len(jobs):
                print(f"evaluated {index}/{len(jobs)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v19_stress_holdout.csv", index=False)

    summary = {}
    for window, group in frame.groupby("window"):
        summary[window] = {}
        for model, sub in group.groupby("model"):
            summary[window][model] = dict(
                n=int(len(sub)),
                mean_incremental_aud=float(sub.incremental_battery_aud.mean()),
                std_incremental_aud=float(sub.incremental_battery_aud.std(ddof=1)),
                mean_spike_revenue_aud=float(sub.spike_revenue_aud.mean()),
                mean_capture=float(sub.spike_capture_ratio.mean()),
                mean_soc_before_spike=float(sub.soc_before_first_spike_mwh.mean()),
                mean_missed_spikes=float(sub.missed_spike_intervals.mean()),
                mean_cycles=float(sub.cycles_efc.mean()),
            )
    (OUT / "v19_stress_holdout_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
