"""Evaluate the 14-ladder pool and scalar on the 2024-06 calm window."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event
from v26_factorial import _pool

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
EVENT = "v27_val_2024_06_calm"


def _job(job: dict) -> dict:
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


def main() -> None:
    pool = _pool({})
    jobs = []
    for candidate in pool:
        jobs.append(
            dict(
                candidate=candidate["candidate"],
                ladder_json=json.dumps(
                    [[float(a), float(b)] for a, b in candidate["ladder"]]
                ),
                event=EVENT,
                controller=dict(
                    name=candidate["candidate"],
                    kind="lp",
                    value="hand",
                    base_value=110.0,
                    scarcity_value=40.0,
                    ladder=candidate["ladder"],
                    reserve_mwh=0.0,
                    beta_cvar=0.05,
                ),
            )
        )
    scalar = dict(
        name="scalar",
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        reserve_mwh=16.0,
        ladder=None,
        beta_cvar=0.05,
    )
    jobs.append(dict(candidate="scalar", ladder_json="null", event=EVENT, controller=scalar))
    with ProcessPoolExecutor(max_workers=6) as executor:
        raw = pd.DataFrame(list(executor.map(_job, jobs)))
    raw.to_csv(OUT / "v27_calm_returns.csv", index=False)
    candidate_rows = raw[raw.candidate != "scalar"]
    pivot = pd.read_csv(OUT / "v27_independent_pivot.csv", index_col=0)
    pivot[EVENT] = candidate_rows.set_index("candidate").revenue
    pivot.to_csv(OUT / "v27_independent_pivot.csv")
    scalar_frame = pd.read_csv(OUT / "v27_independent_scalar.csv").set_index("event")
    scalar_value = float(raw[raw.candidate == "scalar"].revenue.iloc[0])
    scalar_frame.loc[EVENT, "revenue"] = scalar_value
    scalar_frame.to_csv(OUT / "v27_independent_scalar.csv")
    print(raw.to_string(index=False))
    print("scalar", scalar_value)


if __name__ == "__main__":
    main()
