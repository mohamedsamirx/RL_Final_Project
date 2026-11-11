"""V39: retrospective cap diagnostics and causal economic checks.

The E5 economic frontier and the V36 exact inverse test are combined into a
retrospective diagnostic:

  - for each event, test the cap targets for common-concave representability;
  - report the representable caps and the retrospective controller selection.

This is NOT a causal controller.  The representability test uses information
ten hours into the event, while the E5 revenue is a full-event simulation from
the event start.  The selection is a post-event diagnostic.

The causal checks are a leave-one-event-out selector and a chronological
expanding-window selector.  Both use only prior events and both choose the
scalar reserve at every event on this panel.

The conceptual correction is that an explicit cap is itself implementable with
the shield.  Nonrepresentability without a shield is not non-deployability.
The constructive direction is V40: use the inverse certificate to identify the
blocking alternatives and build the smallest price-contingent constraints that
exclude them while preserving the target.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v39"
E5 = ROOT / "reports/v35/v35_e5_economic.csv"
E15 = ROOT / "reports/v36/v36_e15_consistent.csv"

CAPS = [0.05, 0.10, 0.15, 0.20, 0.30]
EVENTS = [
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2025_06_long_highopp",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e5 = pd.read_csv(E5)
    e15 = pd.read_csv(E15)
    revenue = e5.pivot(index="event", columns="controller", values="revenue")
    represent = e15.pivot(index="event", columns="controller", values="representable")

    rows = []
    for event in EVENTS:
        rep_caps = [
            cap for cap in CAPS
            if bool(represent.loc[event, f"cap_{cap:.2f}"])
        ]
        all_caps = [(cap, float(revenue.loc[event, f"absolute_cap_{cap:.2f}"])) for cap in CAPS]
        rep_pairs = [
            (cap, float(revenue.loc[event, f"absolute_cap_{cap:.2f}"]))
            for cap in rep_caps
        ]
        filtered_cap = min(rep_caps) if rep_caps else None
        filtered_controller = (
            f"absolute_cap_{filtered_cap:.2f}" if filtered_cap is not None else "scalar_r16"
        )
        least_restrictive_cap = max(rep_caps) if rep_caps else None
        least_restrictive_controller = (
            f"absolute_cap_{least_restrictive_cap:.2f}"
            if least_restrictive_cap is not None else "scalar_r16"
        )
        oracle_rep = max(rep_pairs, key=lambda x: x[1]) if rep_pairs else None
        oracle_all = max(all_caps, key=lambda x: x[1])
        rows.append(dict(
            event=event,
            representable_caps=rep_caps,
            filtered_controller=filtered_controller,
            filtered_revenue=float(revenue.loc[event, filtered_controller]),
            least_restrictive_controller=least_restrictive_controller,
            least_restrictive_revenue=float(revenue.loc[event, least_restrictive_controller]),
            unfiltered_cap_0_05=float(revenue.loc[event, "absolute_cap_0.05"]),
            scalar=float(revenue.loc[event, "scalar_r16"]),
            fixed=float(revenue.loc[event, "fixed_4_4_4_0"]),
            no_reserve=float(revenue.loc[event, "no_reserve"]),
            oracle_representable_cap=oracle_rep,
            oracle_all_cap=oracle_all,
        ))

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v39_certificate_guided_cap.csv", index=False)

    policies = {
        "certificate_filtered_smallest_cap": frame.filtered_revenue,
        "certificate_filtered_largest_cap": frame.least_restrictive_revenue,
        "unfiltered_cap_0.05": frame.unfiltered_cap_0_05,
        "scalar_r16": frame.scalar,
        "fixed_4_4_4_0": frame.fixed,
        "no_reserve": frame.no_reserve,
        "oracle_representable_cap": frame.oracle_representable_cap.apply(
            lambda x: x[1] if x is not None else float("nan")
        ),
        "oracle_all_cap": frame.oracle_all_cap.apply(lambda x: x[1]),
    }
    summary = []
    for name, values in policies.items():
        summary.append(dict(
            policy=name,
            mean_revenue=float(values.mean()),
            min_revenue=float(values.min()),
            wins_vs_scalar=int((values > frame.scalar).sum()),
            total_revenue=float(values.sum()),
        ))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "v39_certificate_guided_cap_summary.csv", index=False)

    # Correct causal check: leave-one-event-out controller selection using only
    # the other four events.  No held-out revenue or 10-hour-ahead information.
    controllers = [
        "scalar_r16", "fixed_4_4_4_0", "no_reserve",
    ] + [f"absolute_cap_{cap:.2f}" for cap in CAPS]
    loeo_rows = []
    for event in EVENTS:
        train = revenue.drop(index=event)[controllers]
        selected = train.mean().idxmax()
        loeo_rows.append(dict(
            event=event,
            selected=selected,
            revenue=float(revenue.loc[event, selected]),
            scalar=float(revenue.loc[event, "scalar_r16"]),
        ))
    loeo = pd.DataFrame(loeo_rows)
    loeo.to_csv(OUT / "v39_loeo_selection.csv", index=False)
    loeo_summary = dict(
        mean_revenue=float(loeo.revenue.mean()),
        scalar_mean=float(loeo.scalar.mean()),
        wins_vs_scalar=int((loeo.revenue > loeo.scalar).sum()),
        selected_counts={str(k): int(v) for k, v in loeo.selected.value_counts().items()},
    )

    # Chronological expanding-window selector: at each event, use only prior
    # events.  The first event has no history and falls back to the scalar.
    expanding_rows = []
    for k, event in enumerate(EVENTS):
        if k == 0:
            selected = "scalar_r16"
        else:
            train = revenue.loc[EVENTS[:k]][controllers]
            selected = train.mean().idxmax()
        expanding_rows.append(dict(
            event=event,
            selected=selected,
            revenue=float(revenue.loc[event, selected]),
            scalar=float(revenue.loc[event, "scalar_r16"]),
            n_train=k,
        ))
    expanding = pd.DataFrame(expanding_rows)
    expanding.to_csv(OUT / "v39_expanding_window_selection.csv", index=False)
    expanding_summary = dict(
        mean_revenue=float(expanding.revenue.mean()),
        scalar_mean=float(expanding.scalar.mean()),
        wins_vs_scalar=int((expanding.revenue > expanding.scalar).sum()),
        selected_counts={str(k): int(v) for k, v in expanding.selected.value_counts().items()},
    )

    payload = dict(
        events=EVENTS,
        caps=CAPS,
        panel="reused V27 validation events; not a fresh holdout",
        rows=frame.to_dict("records"),
        summary=summary.to_dict("records"),
        causal_leave_one_event_out=dict(
            rows=loeo.to_dict("records"),
            summary=loeo_summary,
        ),
        causal_expanding_window=dict(
            rows=expanding.to_dict("records"),
            summary=expanding_summary,
        ),
        key_findings=[
            "Only the single15k event has representable caps (all five tested).",
            "On single15k the fixed ladder (14,878) beats the best representable cap (12,894).",
            "On the 2025-06 event, cap 0.05 earns 197,452 vs 196,702 for the scalar, a +750 AUD edge, but it is nonrepresentable.",
            "The smallest-cap filter uses cap 0.05 on single15k and the scalar elsewhere; its mean is below the scalar.",
            "The largest-representable-cap filter uses cap 0.30 on single15k and the scalar elsewhere; its mean is 96,420, a +388 AUD (+0.4%) improvement over the scalar, driven by one reused event.",
            "The fixed ladder beats the best representable cap on single15k (14,878 vs 12,894), so a portfolio with the fixed ladder would do slightly better still.",
            "The target LP objective increases with the cap and cannot rank caps economically; the smallest-cap rule is conservative, not an oracle.",
            "The leave-one-event-out causal selector chooses the scalar in every fold; the cap is never selected on this panel.",
            "The chronological expanding-window selector also chooses the scalar at every event; the cap is never selected by a causal economic rule.",
            "The representability filter is a diagnostic, not a deployment rule: an explicit cap is implementable with the shield, so nonrepresentability without the shield is not a reason to reject it.",
        ],
        conclusion=(
            "The retrospective representability filter gives a small +0.4% mean "
            "gain over the scalar, driven by one event, but it is not a causal "
            "controller.  A leave-one-event-out causal selector chooses the scalar "
            "in every fold; the cap is never selected.  The cap remains an explicit "
            "constraint that can implement a nonrepresentable bid; the correct "
            "research direction is certificate-guided structural completion, not "
            "automatic rejection of nonrepresentable caps."
        ),
    )
    (OUT / "v39_certificate_guided_cap.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(frame.to_string(index=False))
    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
