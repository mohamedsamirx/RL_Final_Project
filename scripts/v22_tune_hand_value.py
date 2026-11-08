"""Tune the hand-designed concave value function on non-evaluation periods.

Grid over the base value and scarcity value in heuristic_value_cuts. The
controller is the six-band scenario LP with the hand cuts and R=6.
Tuning windows: March 2026, August 2026 and November 2025.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.baseline_bids import GRID6, heuristic_value_cuts
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import solve_hypograph_continuation_scenario_lp_bid

from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v22_pcis"
TUNING_WINDOWS = ["mar_2026", "aug_2026", "nov_2025"]
EVAL_WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
BASES = [20.0, 35.0, 50.0, 80.0]
SCARCITIES = [40.0, 85.0, 120.0, 160.0]
RESERVE = 6.0


def _battery() -> Battery:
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
    battery = _battery()
    slopes, intercepts = heuristic_value_cuts(
        battery,
        base_value=job["base_value"],
        scarcity_value=job["scarcity_value"],
    )

    def builder(frame, t, energy, battery, cap):
        return solve_hypograph_continuation_scenario_lp_bid(
            frame,
            t,
            energy,
            battery,
            cap,
            slopes=slopes,
            intercepts=intercepts,
            beta_cvar=0.05,
            reserve_mwh=RESERVE,
            reserve_price_threshold=5000.0,
            p_d_grid=np.asarray(GRID6, dtype=float),
        )

    frame = load_frame(job["window"])
    entry = REGIMES[job["window"]]
    summary, _ = evaluate_with_trajectory(
        None,
        frame,
        entry["start"],
        entry["steps"],
        battery,
        None,
        terminal=terminal_mark(frame, job["window"]),
        reserve_mwh=RESERVE,
        p_d_grid=GRID6,
        bid_builder=builder,
    )
    return dict(
        **job,
        incremental_battery_aud=float(summary["incremental_battery_aud"]),
        infeasible_intervals=int(summary["infeasible_intervals"]),
    )


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        dict(base_value=base, scarcity_value=scarcity, window=window)
        for base in BASES
        for scarcity in SCARCITIES
        for window in TUNING_WINDOWS
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(_worker, jobs), 1):
            rows.append(result)
            if index % 10 == 0 or index == len(jobs):
                print(f"tuned {index}/{len(jobs)}", flush=True)
    tuning = pd.DataFrame(rows)
    tuning.to_csv(OUT / "hand_value_tuning.csv", index=False)
    means = (
        tuning.groupby(["base_value", "scarcity_value"])
        .incremental_battery_aud.agg(["mean", "min"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    best = means.iloc[0]
    eval_jobs = [
        dict(
            base_value=float(best.base_value),
            scarcity_value=float(best.scarcity_value),
            window=window,
        )
        for window in EVAL_WINDOWS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        eval_rows = list(pool.map(_worker, eval_jobs))
    eval_frame = pd.DataFrame(eval_rows)
    eval_frame.to_csv(OUT / "hand_value_tuned_eval.csv", index=False)
    payload = dict(
        tuning_windows=TUNING_WINDOWS,
        evaluation_windows=EVAL_WINDOWS,
        reserve_mwh=RESERVE,
        best=dict(
            base_value=float(best.base_value),
            scarcity_value=float(best.scarcity_value),
            tuning_mean=float(best["mean"]),
            tuning_min=float(best["min"]),
        ),
        evaluation=eval_frame.to_dict("records"),
    )
    (OUT / "hand_value_tuning_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
