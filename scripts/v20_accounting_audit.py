"""V20 P0 accounting audit: corrected battery and hybrid spike metrics.

Re-evaluates the frozen V19 models on the October 2026 and June 2025 real
stress windows.  The old V19 capture ratio divided hybrid-plant revenue by a
battery-only oracle; this script reports the corrected battery-only capture,
the hybrid incremental spike revenue, and every infeasible execution.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from solar_bidding.dab_net_v2 import ConcaveValueCritic

from v19_evaluation import evaluate_stress_regime

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v20_accounting"
SEEDS = [42, 43, 44, 45, 46]
WINDOWS = ["oct_stress_2026", "jun_stress_2025"]
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)
MODELS = {
    "V17 C": dict(
        path="reports/v17_training_study/critic_combined_seed_{seed}.pt",
        reserve=0.0,
        grid=None,
    ),
    "V18 C1_B0": dict(
        path="reports/v18_validation/factorial/checkpoints/D1_C1_B0_seed_{seed}.pt",
        reserve=0.0,
        grid=None,
    ),
    "stress_base": dict(
        path="reports/v19_stress_dfl/checkpoints/stress_base_seed_{seed}.pt",
        reserve=0.0,
        grid=None,
    ),
    "qp_grid6": dict(
        path="reports/v19_stress_dfl/checkpoints/qp_grid6_seed_{seed}.pt",
        reserve=0.0,
        grid=GRID6,
    ),
    "qp_reserve4": dict(
        path="reports/v19_stress_dfl/checkpoints/qp_reserve4_seed_{seed}.pt",
        reserve=4.0,
        grid=GRID6,
    ),
    "qp_reserve6": dict(
        path="reports/v19_stress_dfl/checkpoints/qp_reserve6_seed_{seed}.pt",
        reserve=6.0,
        grid=GRID6,
    ),
}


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
    result = evaluate_stress_regime(
        critic,
        job["window"],
        device,
        threshold=5000.0,
        reserve_mwh=job["reserve"],
        p_d_grid=job["grid"],
    )
    result.update(job)
    return result


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, config in MODELS.items():
        for seed in SEEDS:
            path = ROOT / config["path"].format(seed=seed)
            if not path.exists():
                raise FileNotFoundError(path)
            for window in WINDOWS:
                jobs.append(
                    dict(
                        model=name,
                        seed=seed,
                        path=str(path),
                        reserve=config["reserve"],
                        grid=config["grid"],
                        window=window,
                    )
                )
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(_worker, jobs), 1):
            rows.append(result)
            if index % 10 == 0 or index == len(jobs):
                print(f"evaluated {index}/{len(jobs)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v20_accounting_audit.csv", index=False)

    summary = {}
    for window, group in frame.groupby("window"):
        summary[window] = {}
        for model, sub in group.groupby("model"):
            summary[window][model] = dict(
                n=int(len(sub)),
                mean_incremental_aud=float(sub.policy_incremental_battery_aud.mean()),
                mean_battery_discharge_revenue_aud=float(
                    sub.spike_battery_discharge_revenue_aud.mean()
                ),
                mean_oracle_battery_revenue_aud=float(
                    sub.oracle_battery_spike_revenue_aud.mean()
                ),
                mean_battery_capture=float(sub.battery_capture_ratio.mean()),
                mean_hybrid_incremental_aud=float(
                    sub.spike_incremental_hybrid_aud.mean()
                ),
                mean_hybrid_capture=float(sub.hybrid_capture_ratio.mean()),
                mean_soc_before_spike=float(sub.soc_before_first_spike_mwh.mean()),
                mean_missed_spikes=float(sub.missed_spike_intervals.mean()),
                total_infeasible_intervals=int(sub.infeasible_intervals.sum()),
                total_infeasible_spike_intervals=int(
                    sub.infeasible_spike_intervals.sum()
                ),
                total_infeasible_attempted_revenue=float(
                    sub.infeasible_attempted_revenue_aud.sum()
                ),
                total_oracle_hybrid_infeasible_intervals=int(
                    sub.oracle_hybrid_infeasible_intervals.sum()
                ),
            )
    (OUT / "v20_accounting_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
