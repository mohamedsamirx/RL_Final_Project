"""V27 candidate-ladder returns for selection-rule comparison.

Evaluates the predeclared 17-ladder pool with the hand value (110/40) on the
three V26 shield-validation events and the 14 frozen test windows.  No critic
or dual feedback is involved: this isolates the shield-selection problem.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event
from v26_common import SHIELD, TEST
from v26_factorial import _pool

OUT = Path(__file__).resolve().parents[1] / "reports/v27"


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
    pool = _pool({})
    jobs = []
    for candidate in pool:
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
        for event in SHIELD + TEST:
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
    raw.to_csv(OUT / "v27_candidate_returns.csv", index=False)
    pivot = raw.pivot(index="candidate", columns="event", values="revenue")
    pivot.to_csv(OUT / "v27_candidate_returns_pivot.csv")
    payload = dict(
        pool=[
            dict(
                candidate=candidate["candidate"],
                ladder=[[float(a), float(b)] for a, b in candidate["ladder"]],
            )
            for candidate in pool
        ],
        validation_events=list(SHIELD),
        test_events=list(TEST),
        n_candidates=len(pool),
        n_runs=len(raw),
        total_infeasible=int(raw.infeasible.sum()),
    )
    (OUT / "v27_candidate_returns.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(payload, indent=2))
    print(pivot.round(1).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    main(workers=args.workers)
