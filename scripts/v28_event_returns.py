"""V28: evaluate the 14-ladder pool and scalar on new independent events."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event
from v26_factorial import _pool

OUT = Path(__file__).resolve().parents[1] / "reports/v28"


def _candidate_job(job: dict) -> dict:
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


def _scalar_job(event: str) -> dict:
    controller = dict(
        name="scalar",
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        reserve_mwh=16.0,
        ladder=None,
        beta_cvar=0.05,
    )
    row, _, _ = evaluate_event(event, controller, collect_diagnostics=False)
    return dict(
        event=event,
        revenue=float(row["incremental_battery_aud"]),
        infeasible=int(row["infeasible_intervals"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", nargs="+", required=True)
    parser.add_argument("--output", default="v28_new_returns")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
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
        for event in args.events:
            jobs.append(
                dict(candidate=candidate["candidate"], event=event, controller=controller)
            )
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        raw = pd.DataFrame(list(executor.map(_candidate_job, jobs)))
        scalar = pd.DataFrame(list(executor.map(_scalar_job, args.events)))
    raw.to_csv(OUT / f"{args.output}_candidates.csv", index=False)
    scalar.to_csv(OUT / f"{args.output}_scalar.csv", index=False)
    pivot = raw.pivot(index="candidate", columns="event", values="revenue")
    pivot.to_csv(OUT / f"{args.output}_pivot.csv")
    payload = dict(
        events=list(args.events),
        n_candidates=len(pool),
        n_runs=len(raw),
        total_infeasible=int(raw.infeasible.sum()),
    )
    (OUT / f"{args.output}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    print(pivot.round(1).to_string())


if __name__ == "__main__":
    main()
