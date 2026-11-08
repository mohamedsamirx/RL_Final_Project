"""Check whether the selected hand value sits on the parameter-grid boundary."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from v25_common import OUT, TRAIN_EVENTS, VALID_BASELINE_EVENTS, score
from v25_tune import _hand_controller, _run

BASES = [110.0, 140.0, 170.0]
SCARCITIES = [40.0, 85.0, 120.0]


def main(workers: int = 4) -> None:
    tuning = json.loads((OUT / "v25_tuning.json").read_text())
    events = tuple(TRAIN_EVENTS) + tuple(VALID_BASELINE_EVENTS)
    jobs = [
        dict(
            candidate=f"base{base}_scarcity{scarcity}",
            event=event,
            controller=_hand_controller(base, scarcity, reserve_mwh=6.0),
        )
        for base in BASES
        for scarcity in SCARCITIES
        for event in events
    ]
    raw = _run(jobs, workers)
    rows = []
    for base in BASES:
        for scarcity in SCARCITIES:
            group = raw[raw.candidate == f"base{base}_scarcity{scarcity}"]
            values = group.incremental_battery_aud.tolist()
            rows.append(
                dict(
                    base_value=base,
                    scarcity_value=scarcity,
                    mean=float(np.mean(values)),
                    minimum=float(np.min(values)),
                    score=score(values),
                    values_json=json.dumps(values),
                )
            )
    table = pd.DataFrame(rows).sort_values("score", ascending=False)
    table.to_csv(OUT / "v25_hand_value_boundary.csv", index=False)
    print(table.drop(columns=["values_json"]).to_string(index=False))
    print("current", tuning["hand_value"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
