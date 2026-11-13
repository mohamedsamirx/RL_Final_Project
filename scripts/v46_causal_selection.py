"""V46 causal selection audit.

The adversarial review's strongest methodological objection is that slope
-4.0 was selected after looking at the whole panel.  This script asks whether
a causal selector would have chosen it using only prior events.

It reads ``v46_boundary_events.csv`` (all slopes on all 14 V27 validation
events) and applies two causal rules:

``expanding``
    At event k, train on events 1..k-1 only; choose the slope with the
    highest mean event gain among slopes with no training-event loss; fall
    back to the scalar R=16 when no slope is feasible.

``loeo``
    For each event, train on the other 13 events with the same criterion.

The event order is chronological by the date embedded in the event name.
This is a within-family selection audit, not a fresh holdout: the candidate
family itself came from an earlier exploratory sweep.  The value of the test
is that no future event enters a selection decision.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports/v46"
DATE = re.compile(r"(\d{4})_(\d{2})")


def event_date(name: str) -> str:
    match = DATE.search(name)
    if not match:
        raise ValueError(f"no date in event name: {name}")
    return f"{match.group(1)}-{match.group(2)}"


def select(gains: pd.DataFrame, candidates: list[str], mode: str) -> str:
    part = gains[candidates]
    if mode == "feasible":
        feasible = [
            name for name in candidates
            if float(part[name].min()) >= 0.0 and float(part[name].mean()) > 0.0
        ]
        pool = feasible if feasible else []
        if not pool:
            return "scalar_r16"
        return max(pool, key=lambda name: float(part[name].mean()))
    return max(candidates, key=lambda name: float(part[name].mean()))


def main() -> None:
    events = pd.read_csv(OUT / "v46_boundary_events.csv")
    pivot = events.pivot(index="event", columns="controller", values="revenue")
    base = pivot["scalar_r16"]
    gains = pivot.sub(base, axis=0)
    slopes = [c for c in gains.columns if c.startswith("slope")]
    candidates = slopes
    ordered = sorted(gains.index, key=event_date)

    results = {}
    for mode in ("feasible", "mean"):
        expanding = []
        for k, event in enumerate(ordered):
            if k < 3:
                selected = "scalar_r16"
            else:
                selected = select(gains.loc[ordered[:k]], candidates, mode)
            expanding.append(
                dict(
                    event=event,
                    date=event_date(event),
                    n_train=k,
                    selected=selected,
                    gain=float(gains.loc[event, selected]),
                    scalar_gain=0.0,
                )
            )
        expanding_frame = pd.DataFrame(expanding)
        loeo = []
        for event in ordered:
            selected = select(gains.drop(index=event), candidates, mode)
            loeo.append(
                dict(
                    event=event,
                    date=event_date(event),
                    selected=selected,
                    gain=float(gains.loc[event, selected]),
                )
            )
        loeo_frame = pd.DataFrame(loeo)
        results[mode] = dict(
            expanding=expanding_frame.to_dict("records"),
            expanding_summary=dict(
                mean_gain=float(expanding_frame.gain.mean()),
                min_gain=float(expanding_frame.gain.min()),
                wins=int((expanding_frame.gain > 0).sum()),
                selected_counts={
                    str(k): int(v)
                    for k, v in expanding_frame.selected.value_counts().items()
                },
            ),
            loeo=loeo_frame.to_dict("records"),
            loeo_summary=dict(
                mean_gain=float(loeo_frame.gain.mean()),
                min_gain=float(loeo_frame.gain.min()),
                wins=int((loeo_frame.gain > 0).sum()),
                selected_counts={
                    str(k): int(v)
                    for k, v in loeo_frame.selected.value_counts().items()
                },
            ),
        )
        expanding_frame.to_csv(
            OUT / f"v46_causal_expanding_{mode}.csv", index=False
        )
        loeo_frame.to_csv(OUT / f"v46_causal_loeo_{mode}.csv", index=False)

    fixed = gains["slope-4.00"]
    payload = dict(
        method="within-family causal selection audit",
        event_order=ordered,
        candidates=candidates,
        rule=(
            "feasible: highest mean training gain among slopes with no "
            "training-event loss; mean: highest mean training gain"
        ),
        first_three_events_fallback="scalar_r16 (no history)",
        fixed_slope_minus4=dict(
            mean_gain=float(fixed.mean()),
            min_gain=float(fixed.min()),
            wins=int((fixed > 0).sum()),
        ),
        results=results,
        conclusion=(
            "A causal selector can only choose slope -4.0 if it appears before "
            "the events that make it look good. The audit reports the slopes "
            "actually selected and the realised gain; it does not retroactively "
            "certify the hand rule."
        ),
        caveats=(
            "The candidate family came from an exploratory sweep on five "
            "events, so within-family causal selection does not remove family "
            "selection. The panel is reused; this is not a fresh holdout."
        ),
    )
    (OUT / "v46_causal.json").write_text(json.dumps(payload, indent=2) + "\n")
    for mode, result in results.items():
        print(f"[{mode}] expanding {result['expanding_summary']}")
        print(f"[{mode}] loeo      {result['loeo_summary']}")
    print(f"fixed -4.0: mean={fixed.mean():.2f} min={fixed.min():.2f} "
          f"wins={int((fixed > 0).sum())}/14")


if __name__ == "__main__":
    main()
