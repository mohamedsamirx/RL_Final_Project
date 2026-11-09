"""V27 regime-diverse candidate returns.

Evaluates the 14-ladder hand pool on the V27 validation windows:
Feb, Mar, Apr, May, Jun, Oct 2025 plus September calm.  Test returns are merged
from the existing V26/V27 panel.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event
from v26_factorial import _pool

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
VALIDATION = (
    "v27_val_2025_02_short",
    "v27_val_2025_03_cluster",
    "v27_val_2025_04_short",
    "v27_val_2025_05_long",
    "v27_val_2025_06_long_highopp",
    "v27_val_2025_10_single20k",
    "sep_2025",
)
TEST_EVENTS = (
    "nov_2025_stress",
    "dec_2025_calm",
    "dec_2025_stress",
    "jan_2026",
    "feb_2026",
    "mar_2026",
    "apr_2026",
    "jun_2026",
    "jul_2026",
    "aug_2026",
    "sep_2026",
    "oct_2026_stress",
    "oct_2026_calm",
    "nov_2026",
)


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    event_row, _, _ = evaluate_event(
        job["event"], job["controller"], collect_diagnostics=False
    )
    return dict(
        candidate=job["candidate"],
        ladder_json=job["ladder_json"],
        event=job["event"],
        revenue=float(event_row["incremental_battery_aud"]),
        infeasible=int(event_row["infeasible_intervals"]),
    )


def _run(jobs: list[dict], workers: int) -> pd.DataFrame:
    if workers <= 1:
        return pd.DataFrame([_job(job) for job in jobs])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(_job, jobs)))


def main(workers: int = 6) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pool_candidates = _pool({})
    jobs = []
    for candidate in pool_candidates:
        controller = dict(
            name=candidate["candidate"],
            kind="lp",
            value="hand",
            base_value=110.0,
            scarcity_value=40.0,
            ladder=candidate["ladder"],
            reserve_mwh=0.0,
            beta_cvar=0.05,
        )
        for event in VALIDATION:
            jobs.append(
                dict(
                    candidate=candidate["candidate"],
                    ladder_json=json.dumps(
                        [[float(a), float(b)] for a, b in candidate["ladder"]]
                    ),
                    event=event,
                    controller=controller,
                )
            )
    raw = _run(jobs, workers)
    raw.to_csv(OUT / "v27_regime_returns.csv", index=False)
    validation_pivot = raw.pivot(index="candidate", columns="event", values="revenue")
    old = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    merged = pd.concat(
        [validation_pivot, old[list(TEST_EVENTS)]], axis=1
    )
    merged.to_csv(OUT / "v27_regime_pivot.csv")
    payload = dict(
        validation_events=list(VALIDATION),
        test_events=list(TEST_EVENTS),
        n_candidates=len(pool_candidates),
        n_runs=len(raw),
        total_infeasible=int(raw.infeasible.sum()),
        pool=[
            dict(
                candidate=candidate["candidate"],
                ladder=[[float(a), float(b)] for a, b in candidate["ladder"]],
            )
            for candidate in pool_candidates
        ],
    )
    (OUT / "v27_regime_returns.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(payload, indent=2))
    print(merged.round(1).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    main(workers=args.workers)
