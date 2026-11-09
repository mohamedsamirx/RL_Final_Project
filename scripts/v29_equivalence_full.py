"""V29: full 210-ladder behavioral-equivalence matrix.

Records bid vectors for every ladder in the predeclared 210-ladder grid on the
two events that separate the top-10 most strongly: January 2026 and 2024-05.
Two ladders are equivalent on an event when every bid vector is identical.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v19_evaluation import evaluate_with_trajectory
from v25_common import _controller_bid, battery, load_event

OUT = Path(__file__).resolve().parents[1] / "reports/v29"
V27 = Path(__file__).resolve().parents[1] / "reports/v27"
EVENTS = ["jan_2026", "v27_val_2024_05_long_highopp"]


def _vector(bid) -> tuple:
    generation = tuple(
        (round(float(band.price_aud_mwh), 6), round(float(band.mw), 6))
        for band in bid.generation_bands
    )
    consumption = tuple(
        (round(float(band.price_aud_mwh), 6), round(float(band.mw), 6))
        for band in bid.consumption_bands
    )
    return generation, consumption


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    frame, start, steps, terminal, _ = load_event(job["event"])
    bat = battery()
    controller = dict(
        name=job["candidate"],
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        ladder=job["ladder"],
        reserve_mwh=0.0,
        beta_cvar=0.05,
    )
    vectors = []

    def builder(fr, t, energy, battery_obj, cap):
        bid = _controller_bid(controller, fr, t, energy, battery_obj, cap)
        vectors.append(_vector(bid))
        return bid

    summary, _ = evaluate_with_trajectory(
        None,
        frame,
        start,
        steps,
        bat,
        None,
        terminal=terminal,
        bid_builder=builder,
    )
    payload = json.dumps(vectors, separators=(",", ":")).encode()
    return dict(
        candidate=job["candidate"],
        event=job["event"],
        bid_sha256=hashlib.sha256(payload).hexdigest(),
        intervals=len(vectors),
        revenue=float(summary["incremental_battery_aud"]),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ladders = json.loads((V27 / "v27_grid_independent.json").read_text())["ladders"]
    jobs = [
        dict(candidate=item["candidate"], ladder=item["ladder"], event=event)
        for item in ladders
        for event in EVENTS
    ]
    with ProcessPoolExecutor(max_workers=6) as executor:
        raw = pd.DataFrame(list(executor.map(_job, jobs)))
    raw.to_csv(OUT / "v29_equivalence_full_runs.csv", index=False)
    groups = {}
    for event, subset in raw.groupby("event"):
        mapping = {}
        for row in subset.itertuples(index=False):
            mapping.setdefault(row.bid_sha256, []).append(row.candidate)
        groups[event] = list(mapping.values())
    payload = dict(
        events=EVENTS,
        n_ladders=len(ladders),
        n_runs=len(raw),
        groups=groups,
        class_counts={event: len(items) for event, items in groups.items()},
        note=(
            "Bid vectors are compared at every interval. A class is a set of "
            "ladders with identical bid sequences on the event."
        ),
    )
    (OUT / "v29_equivalence_full.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "n_ladders": payload["n_ladders"],
                "n_runs": payload["n_runs"],
                "class_counts": payload["class_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
