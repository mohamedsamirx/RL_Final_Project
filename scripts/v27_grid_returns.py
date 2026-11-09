"""Evaluate a predeclared monotone ladder grid.

Thresholds are fixed at 350/1500/5000/15000 AUD/MWh.  Reserves at each
threshold are integers in {0,2,4,6,8,10,12} with the monotonicity
r350 >= r1500 >= r5000 >= r15000.  This yields 210 ladders that are defined
independently of the V26 candidate search.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
THRESHOLDS = (350.0, 1500.0, 5000.0, 15000.0)
VALUES = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)


def grid() -> list[dict]:
    ladders = []
    for reserves in itertools.product(VALUES, repeat=4):
        if any(reserves[i] < reserves[i + 1] for i in range(3)):
            continue
        name = "grid_" + "_".join(str(int(value)) for value in reserves)
        ladders.append(
            dict(
                candidate=name,
                ladder=[[threshold, reserve] for threshold, reserve in zip(THRESHOLDS, reserves)],
            )
        )
    return ladders


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    row, _, _ = evaluate_event(job["event"], job["controller"], collect_diagnostics=False)
    return dict(
        candidate=job["candidate"],
        event=job["event"],
        revenue=float(row["incremental_battery_aud"]),
        infeasible=int(row["infeasible_intervals"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", nargs="+", required=True)
    parser.add_argument("--output", default="v27_grid_independent")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    ladders = grid()
    jobs = []
    for candidate in ladders:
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
        for event in args.events:
            jobs.append(
                dict(candidate=candidate["candidate"], event=event, controller=controller)
            )
    if args.workers <= 1:
        raw = pd.DataFrame([_job(job) for job in jobs])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            raw = pd.DataFrame(list(pool.map(_job, jobs)))
    raw.to_csv(OUT / f"{args.output}_returns.csv", index=False)
    pivot = raw.pivot(index="candidate", columns="event", values="revenue")
    pivot.to_csv(OUT / f"{args.output}_pivot.csv")
    payload = dict(
        events=list(args.events),
        n_candidates=len(ladders),
        n_runs=len(raw),
        total_infeasible=int(raw.infeasible.sum()),
        ladders=[dict(candidate=c["candidate"], ladder=c["ladder"]) for c in ladders],
    )
    (OUT / f"{args.output}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("n_candidates", "n_runs", "total_infeasible")}, indent=2))


if __name__ == "__main__":
    main()
