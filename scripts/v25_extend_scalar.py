"""Extend the V25 scalar-reserve grid if the tuned value hits the boundary."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from v25_common import (
    OUT,
    TRAIN_EVENTS,
    VALID_BASELINE_EVENTS,
    score,
    write_json,
)
from v25_tune import _hand_controller, _run

EXTRA_RESERVES = [16.0, 18.0, 20.0]


def main(workers: int = 4) -> None:
    tuning = json.loads((OUT / "v25_tuning.json").read_text())
    base = float(tuning["hand_value"]["base_value"])
    scarcity = float(tuning["hand_value"]["scarcity_value"])
    events = tuple(TRAIN_EVENTS) + tuple(VALID_BASELINE_EVENTS)
    jobs = [
        dict(
            candidate=f"R{reserve}",
            event=event,
            controller=_hand_controller(base, scarcity, reserve_mwh=reserve),
        )
        for reserve in EXTRA_RESERVES
        for event in events
    ]
    raw = _run(jobs, workers)
    rows = []
    for reserve in EXTRA_RESERVES:
        group = raw[raw.candidate == f"R{reserve}"]
        values = group.incremental_battery_aud.tolist()
        rows.append(
            dict(
                reserve_mwh=reserve,
                mean=float(np.mean(values)),
                minimum=float(np.min(values)),
                score=score(values),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    old = pd.read_csv(OUT / "v25_scalar_tuning.csv")
    combined = (
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        .drop_duplicates(subset=["reserve_mwh"], keep="last")
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )
    combined.to_csv(OUT / "v25_scalar_tuning.csv", index=False)
    best = combined.iloc[0]
    tuning["scalar"] = dict(
        reserve_mwh=float(best.reserve_mwh),
        score=float(best.score),
        mean=float(best["mean"]),
        minimum=float(best.minimum),
    )
    write_json(OUT / "v25_tuning.json", tuning)
    print(combined.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
