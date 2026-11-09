"""V28: behavioral equivalence of near-tied shield ladders.

Runs the top-10 grid ladders and records the bid vector at every dispatch
interval.  Two ladders are behaviorally equivalent on an event when every bid
vector is identical (to 1e-6).  This distinguishes parameter non-identification
from economically meaningful policy differences.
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

OUT = Path(__file__).resolve().parents[1] / "reports/v28"
V27 = Path(__file__).resolve().parents[1] / "reports/v27"
EVENTS = [
    "jan_2026",
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_11_long",
    "v27_val_2025_03_cluster",
]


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
    top = pd.read_csv(V27 / "v27_grid_selection_validation.csv").head(10)
    ladders = {
        item["candidate"]: item["ladder"]
        for item in json.loads((V27 / "v27_grid_independent.json").read_text())["ladders"]
    }
    jobs = [
        dict(candidate=row.candidate, ladder=ladders[row.candidate], event=event)
        for row in top.itertuples(index=False)
        for event in EVENTS
    ]
    with ProcessPoolExecutor(max_workers=6) as executor:
        raw = pd.DataFrame(list(executor.map(_job, jobs)))
    raw.to_csv(OUT / "v28_equivalence_runs.csv", index=False)
    # For each event, group candidates by bid hash.
    groups = {}
    for event, subset in raw.groupby("event"):
        mapping = {}
        for row in subset.itertuples(index=False):
            mapping.setdefault(row.bid_sha256, []).append(row.candidate)
        groups[event] = list(mapping.values())
    # Pairwise equivalence count across events.
    candidates = top.candidate.tolist()
    pair_counts = {a: {} for a in candidates}
    for a in candidates:
        for b in candidates:
            same = 0
            for event in EVENTS:
                ha = raw[(raw.candidate == a) & (raw.event == event)].bid_sha256.iloc[0]
                hb = raw[(raw.candidate == b) & (raw.event == event)].bid_sha256.iloc[0]
                same += int(ha == hb)
            pair_counts[a][b] = same
    payload = dict(
        events=EVENTS,
        candidates=candidates,
        groups=groups,
        pair_equivalence_counts=pair_counts,
        note=(
            "A pair with count 5 has identical bid vectors on all five events; "
            "count 0 means it differs on every event. Revenue equality is not "
            "used as evidence of equivalence."
        ),
    )
    (OUT / "v28_equivalence.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(groups, indent=2))
    print("\nequivalence counts (top-10):")
    print(pd.DataFrame(pair_counts).to_string())


if __name__ == "__main__":
    main()
