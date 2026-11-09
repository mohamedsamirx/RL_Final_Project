"""V29: battery-duration generalization (10, 20, 40 MWh)."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import evaluate_event
from v27_regime_selection import TEST
from v28_independent10 import EVENTS

OUT = Path(__file__).resolve().parents[1] / "reports/v29"
CAPACITIES = (10.0, 20.0, 40.0)
LADDERS = {
    "mild": [[350, 2], [1500, 2], [5000, 1], [15000, 0]],
    "def_4_4_4_0": [[350, 4], [1500, 4], [5000, 4], [15000, 0]],
    "def_6_4_2_0": [[350, 6], [1500, 4], [5000, 2], [15000, 0]],
    "def_12_8_4_0": [[350, 12], [1500, 8], [5000, 4], [15000, 0]],
    "def_6_6_6_2": [[350, 6], [1500, 6], [5000, 6], [15000, 2]],
}


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    row, _, _ = evaluate_event(
        job["event"],
        job["controller"],
        collect_diagnostics=False,
        battery_config=dict(
            capacity_mwh=job["capacity"], initial_mwh=0.5 * job["capacity"]
        ),
    )
    return dict(
        capacity=job["capacity"],
        controller=job["name"],
        event=job["event"],
        revenue=float(row["incremental_battery_aud"]),
        infeasible=int(row["infeasible_intervals"]),
    )


def main(workers: int = 6) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for capacity in CAPACITIES:
        scale = capacity / 20.0
        for name, ladder in LADDERS.items():
            jobs.append(
                dict(
                    capacity=capacity,
                    name=name,
                    event=None,
                    controller=dict(
                        name=name,
                        kind="lp",
                        value="hand",
                        base_value=110.0,
                        scarcity_value=40.0,
                        ladder=[[price, reserve * scale] for price, reserve in ladder],
                        reserve_mwh=0.0,
                        beta_cvar=0.05,
                    ),
                )
            )
        jobs.append(
            dict(
                capacity=capacity,
                name="scalar",
                event=None,
                controller=dict(
                    name="scalar",
                    kind="lp",
                    value="hand",
                    base_value=110.0,
                    scarcity_value=40.0,
                    ladder=None,
                    reserve_mwh=16.0 * scale,
                    beta_cvar=0.05,
                ),
            )
        )
    all_jobs = []
    for job in jobs:
        for event in [*EVENTS, *TEST]:
            all_jobs.append({**job, "event": event})
    with ProcessPoolExecutor(max_workers=workers) as executor:
        raw = pd.DataFrame(list(executor.map(_job, all_jobs)))
    raw.to_csv(OUT / "v29_duration_returns.csv", index=False)
    rows = []
    for capacity in CAPACITIES:
        subset = raw[raw.capacity == capacity]
        pivot = subset.pivot(index="controller", columns="event", values="revenue")
        validation = pivot[EVENTS]
        test = pivot[TEST]
        scalar_test = float(test.loc["scalar"].mean())
        norm = validation.div(validation.loc["scalar"], axis=1)
        scores = norm.mean(axis=1) + 0.25 * norm.min(axis=1)
        selected = str(scores.idxmax())
        rows.append(
            dict(
                capacity=capacity,
                selected=selected,
                score=float(scores[selected]),
                test_mean=float(test.loc[selected].mean()),
                test_gain_scalar=float(test.loc[selected].mean() - scalar_test),
                scalar_test_mean=scalar_test,
                ladder_scale=capacity / 20.0,
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "v29_duration_selection.csv", index=False)
    payload = dict(
        capacities=list(CAPACITIES),
        events=[*EVENTS, *TEST],
        table=table.to_dict("records"),
        note=(
            "Reserves and the scalar are scaled by capacity/20 so the protected "
            "fraction of capacity is held fixed. The hand value scales linearly "
            "with capacity."
        ),
    )
    (OUT / "v29_duration_selection.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
