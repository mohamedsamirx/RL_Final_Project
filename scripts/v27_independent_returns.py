"""V27 independent validation returns.

Evaluates the 14-ladder hand pool and the tuned scalar on the 2024 windows:
2024-01 (long moderate, the Jan-2026 analogue), 2024-05 (long high-opportunity),
2024-09 (single 15k), 2024-11 (long), 2024-12 (short cluster).  These windows
predate the V26 hand-value tuning (Jan/Jun/Jul 2025) and the V26 shield
validation (Feb/Apr/Oct 2025), so they form a cleaner selection block.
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
NEW = (
    "v27_val_2024_01_long_moderate",
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2024_12_short",
)
OLD_RETURNS = ("v27_regime_pivot.csv", "v27_regime_scalar.csv")


def _candidate_job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    row, _, _ = evaluate_event(job["event"], job["controller"], collect_diagnostics=False)
    return dict(
        candidate=job["candidate"],
        ladder_json=job["ladder_json"],
        event=job["event"],
        revenue=float(row["incremental_battery_aud"]),
        infeasible=int(row["infeasible_intervals"]),
    )


def _scalar_job(event: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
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
        for event in NEW:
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
    if workers <= 1:
        raw = pd.DataFrame([_candidate_job(job) for job in jobs])
        scalar = pd.DataFrame([_scalar_job(event) for event in NEW])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool_exec:
            raw = pd.DataFrame(list(pool_exec.map(_candidate_job, jobs)))
            scalar = pd.DataFrame(list(pool_exec.map(_scalar_job, NEW)))
    raw.to_csv(OUT / "v27_independent_returns.csv", index=False)
    scalar.to_csv(OUT / "v27_independent_scalar_new.csv", index=False)
    new_pivot = raw.pivot(index="candidate", columns="event", values="revenue")
    old_pivot = pd.read_csv(OUT / OLD_RETURNS[0], index_col=0)
    old_scalar = pd.read_csv(OUT / OLD_RETURNS[1]).set_index("event").revenue
    test_scalar = pd.read_csv(OUT / "v27_scalar_returns.csv").set_index("event").revenue
    merged = pd.concat([new_pivot, old_pivot], axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated()]
    merged.to_csv(OUT / "v27_independent_pivot.csv")
    scalar_all = pd.concat(
        [scalar.set_index("event").revenue, old_scalar, test_scalar]
    )
    scalar_all = scalar_all[~scalar_all.index.duplicated()]
    scalar_all.to_csv(OUT / "v27_independent_scalar.csv")
    payload = dict(
        new_events=list(NEW),
        candidates=[c["candidate"] for c in pool],
        n_candidates=len(pool),
        n_runs=len(raw),
        total_infeasible=int(raw.infeasible.sum()),
        pool=[
            dict(
                candidate=c["candidate"],
                ladder=[[float(a), float(b)] for a, b in c["ladder"]],
            )
            for c in pool
        ],
    )
    (OUT / "v27_independent_returns.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(payload, indent=2))
    print(merged.round(1).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    main(workers=args.workers)
