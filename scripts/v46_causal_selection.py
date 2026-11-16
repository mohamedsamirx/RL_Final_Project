"""V46 causal-selection audit, corrected after adversarial review.

The question is **identification**, not a blanket learnability claim:

    Does pre-cliff revenue identify slope -4.0?

The audit reads ``v46_boundary_events.csv`` (all slopes on all 14 V27
validation events) and applies two selectors:

``expanding``
    At event k, train on events 1..k-1 only; choose the slope with the highest
    mean training-event gain, either with the no-training-loss guard
    (``feasible``) or without it (``mean``).  Fall back to scalar R=16 during a
    declared burn-in.  This selector is causal: no future event enters a
    decision.

``loeo``
    For each event, train on the other 13 events.  This is **retrospective,
    not causal**: future events enter every fold.  The one fold that tests the
    cliff without the cliff in training selects the steepest slope and loses
    on the cliff.  It is reported as an in-sample fit, never as causal
    confirmation.

The audit reports both a three-event burn-in (the original convention) and the
natural ``min_train=1`` variant.  It also reports the family-sensitivity table
(the answer is the steepest available slope), a like-for-like decomposition
that separates the burn-in from the active-event comparison, day-level CVaR,
and the absolute cliff revenue.

The candidate family itself came from an exploratory sweep on five events.
This is a within-family identification audit, not a fresh holdout.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports/v46"
DATE = re.compile(r"(\d{4})_(\d{2})")
CLIFF = "v27_val_2025_06_long_highopp"
BOOTSTRAP_SEED = 20261111
BOOTSTRAP_DRAWS = 20000


def event_date(name: str) -> str:
    match = DATE.search(name)
    if not match:
        raise ValueError(f"no date in event name: {name}")
    return f"{match.group(1)}-{match.group(2)}"


def slope_value(label: str) -> float:
    return float(label.replace("slope", ""))


def select(gains: pd.DataFrame, candidates: list[str], mode: str) -> str:
    part = gains[candidates]
    if mode == "feasible":
        feasible = [
            name
            for name in candidates
            if float(part[name].min()) >= 0.0 and float(part[name].mean()) > 0.0
        ]
        if not feasible:
            return "scalar_r16"
        return max(feasible, key=lambda name: float(part[name].mean()))
    return max(candidates, key=lambda name: float(part[name].mean()))


def expanding_path(
    gains: pd.DataFrame,
    ordered: list[str],
    candidates: list[str],
    mode: str,
    min_train: int,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    for k, event in enumerate(ordered):
        if k < min_train:
            selected = "scalar_r16"
        else:
            selected = select(gains.loc[ordered[:k]], candidates, mode)
        rows.append(
            dict(
                event=event,
                date=event_date(event),
                n_train=k,
                selected=selected,
                gain=float(gains.loc[event, selected]),
                scalar_gain=0.0,
            )
        )
    frame = pd.DataFrame(rows)
    summary = dict(
        min_train=int(min_train),
        mean_gain=float(frame.gain.mean()),
        total_gain=float(frame.gain.sum()),
        min_gain=float(frame.gain.min()),
        wins=int((frame.gain > 0).sum()),
        selected_counts={
            str(k): int(v) for k, v in frame.selected.value_counts().items()
        },
        active_mean_gain=float(frame.loc[frame.n_train >= min_train, "gain"].mean()),
        active_wins=int(
            (frame.loc[frame.n_train >= min_train, "gain"] > 0).sum()
        ),
    )
    return frame, summary


def loeo_path(
    gains: pd.DataFrame,
    ordered: list[str],
    candidates: list[str],
    mode: str,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    for event in ordered:
        selected = select(gains.drop(index=event), candidates, mode)
        rows.append(
            dict(
                event=event,
                date=event_date(event),
                selected=selected,
                gain=float(gains.loc[event, selected]),
            )
        )
    frame = pd.DataFrame(rows)
    summary = dict(
        mean_gain=float(frame.gain.mean()),
        total_gain=float(frame.gain.sum()),
        min_gain=float(frame.gain.min()),
        wins=int((frame.gain > 0).sum()),
        selected_counts={
            str(k): int(v) for k, v in frame.selected.value_counts().items()
        },
        causal=False,
        note=(
            "retrospective leave-one-event-out fit; future events enter every "
            "fold, so this is not causal evidence"
        ),
    )
    return frame, summary


def family_sensitivity(
    gains: pd.DataFrame,
    ordered: list[str],
    families: dict[str, list[str]],
    mode: str = "mean",
) -> dict:
    out = {}
    for family, candidates in families.items():
        entry = dict(
            candidates=list(candidates),
            most_negative=min(slope_value(name) for name in candidates),
            expanding={},
            loeo={},
        )
        for min_train in (1, 3):
            _, summary = expanding_path(
                gains, ordered, candidates, mode, min_train
            )
            entry["expanding"][str(min_train)] = summary
        _, loeo_summary = loeo_path(gains, ordered, candidates, mode)
        entry["loeo"] = loeo_summary
        out[family] = entry
    return out


def bootstrap_mean_ci(values: np.ndarray, seed: int, draws: int) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = np.array(
        [rng.choice(values, size=n, replace=True).mean() for _ in range(draws)]
    )
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def main() -> None:
    events = pd.read_csv(OUT / "v46_boundary_events.csv")
    pivot = events.pivot(index="event", columns="controller", values="revenue")
    base = pivot["scalar_r16"]
    gains = pivot.sub(base, axis=0)
    slopes = [c for c in gains.columns if c.startswith("slope")]
    ordered = sorted(gains.index, key=event_date)

    results = {}
    for mode in ("feasible", "mean"):
        k3, k3_summary = expanding_path(gains, ordered, slopes, mode, 3)
        k1, k1_summary = expanding_path(gains, ordered, slopes, mode, 1)
        loeo, loeo_summary = loeo_path(gains, ordered, slopes, mode)
        results[mode] = dict(
            expanding=k3.to_dict("records"),
            expanding_summary=k3_summary,
            expanding_min_train_1=k1.to_dict("records"),
            expanding_min_train_1_summary=k1_summary,
            loeo=loeo.to_dict("records"),
            loeo_summary=loeo_summary,
        )
        k3.to_csv(OUT / f"v46_causal_expanding_{mode}.csv", index=False)
        k1.to_csv(OUT / f"v46_causal_expanding_{mode}_k1.csv", index=False)
        loeo.to_csv(OUT / f"v46_causal_loeo_{mode}.csv", index=False)

    identical = all(
        np.allclose(
            results["feasible"]["expanding"][i]["gain"],
            results["mean"]["expanding"][i]["gain"],
        )
        for i in range(len(ordered))
    )

    families = {
        "fine": slopes,
        "cem_box": [c for c in slopes if slope_value(c) >= -4.5],
        "coarse": [
            c for c in slopes if slope_value(c) in (-1.0, -2.0, -3.0, -4.0)
        ],
    }
    sensitivity = family_sensitivity(gains, ordered, families)

    fixed = gains["slope-4.00"]
    fixed_total = float(fixed.sum())
    causal_total = float(results["feasible"]["expanding_summary"]["total_gain"])
    burn_in_events = ordered[:3]
    burn_in_fixed = float(fixed.loc[burn_in_events].sum())
    active_events = ordered[3:]
    # Nine pre-cliff active events: exclude the cliff and the post-cliff event
    # (2025-10), so the comparison is not contaminated by either side.
    pre_cliff = [e for e in ordered[3:] if e not in (CLIFF, ordered[-1])]
    incl_cliff = [e for e in ordered[3:] if e != ordered[-1]]
    fixed_active = fixed.loc[active_events]
    fixed_pre_cliff = fixed.loc[pre_cliff]
    fixed_incl_cliff = fixed.loc[incl_cliff]
    causal_k3 = pd.DataFrame(results["feasible"]["expanding"]).set_index("event")
    decomposition = dict(
        fixed_total=fixed_total,
        causal_total=causal_total,
        total_gap=fixed_total - causal_total,
        burn_in_events=burn_in_events,
        burn_in_fixed_gain=burn_in_fixed,
        burn_in_share_of_gap=burn_in_fixed / (fixed_total - causal_total),
        active_events=active_events,
        fixed_active_mean=float(fixed_active.mean()),
        causal_active_mean=float(causal_k3.loc[active_events, "gain"].mean()),
        pre_cliff_events=pre_cliff,
        fixed_pre_cliff_mean=float(fixed_pre_cliff.mean()),
        causal_pre_cliff_mean=float(causal_k3.loc[pre_cliff, "gain"].mean()),
        incl_cliff_events=incl_cliff,
        fixed_incl_cliff_mean=float(fixed_incl_cliff.mean()),
        causal_incl_cliff_mean=float(
            causal_k3.loc[incl_cliff, "gain"].mean()
        ),
        note=(
            "The three-event burn-in gives the fixed rule 713.9446 AUD that "
            "the causal arm cannot earn; a like-for-like comparison restricts "
            "to active events and shows -5.0 is better before the cliff and "
            "worse on it."
        ),
    )

    cliff_revenue = {
        name: float(pivot.loc[CLIFF, name])
        for name in ("scalar_r16", "slope-4.00", "slope-5.00")
    }
    cliff = dict(
        event=CLIFF,
        revenue=cliff_revenue,
        gain_vs_scalar={
            name: float(gains.loc[CLIFF, name])
            for name in ("slope-4.00", "slope-5.00")
        },
        slope_minus4_vs_minus5=float(
            gains.loc[CLIFF, "slope-4.00"] - gains.loc[CLIFF, "slope-5.00"]
        ),
        slope_minus5_pct_of_scalar=float(
            100.0 * gains.loc[CLIFF, "slope-5.00"] / cliff_revenue["scalar_r16"]
        ),
        note=(
            "slope -5.0 underperforms the scalar baseline by 270.36 AUD, "
            "which is 0.137% of that event's revenue; it underperforms slope "
            "-4.0 by 424.66 AUD. It does not lose 270.36 AUD absolutely."
        ),
    )

    summary_boundary = pd.read_csv(OUT / "v46_boundary_summary.csv").set_index(
        "slope"
    )
    day_risk = {}
    for slope in (-4.0, -5.0):
        row = summary_boundary.loc[slope]
        day_risk[str(slope)] = dict(
            negative_days=int(round(float(row["share_days_negative"]) * 98)),
            share_days_negative=float(row["share_days_negative"]),
            mean_day_gain=float(row["mean_day_gain"]),
            min_day_gain=float(row["min_day_gain"]),
            cvar95_day_gain=float(row["cvar95_day_gain"]),
        )

    days = pd.read_csv(OUT / "v46_boundary_days.csv")
    day_pivot = days.pivot_table(
        index=["event", "date"], columns="controller", values="total_aud"
    )
    paired = day_pivot["slope-5.00"] - day_pivot["slope-4.00"]
    event_means = paired.groupby(level="event").mean()
    event_totals = paired.groupby(level="event").sum()
    paired_stats = dict(
        daily_mean=float(paired.mean()),
        daily_ci95=bootstrap_mean_ci(
            paired.to_numpy(dtype=float), BOOTSTRAP_SEED, BOOTSTRAP_DRAWS
        ),
        event_mean_of_daily_means=float(event_means.mean()),
        event_cluster_ci95=bootstrap_mean_ci(
            event_means.to_numpy(dtype=float), BOOTSTRAP_SEED, BOOTSTRAP_DRAWS
        ),
        event_total_mean=float(event_totals.mean()),
        event_total_ci95=bootstrap_mean_ci(
            event_totals.to_numpy(dtype=float), BOOTSTRAP_SEED, BOOTSTRAP_DRAWS
        ),
        event_wins=int((event_totals > 0).sum()),
        note=(
            "Paired slope -5.0 minus slope -4.0, day level. The event-cluster "
            "interval resamples the 14 event means; it is wide and includes "
            "zero, reflecting the single-event cliff."
        ),
    )

    payload = dict(
        method="within-family identification audit (not a causal-learnability test)",
        question="does pre-cliff revenue identify slope -4.0?",
        event_order=ordered,
        candidates=slopes,
        rule=(
            "feasible: highest mean training gain among slopes with no "
            "training-event loss; mean: highest mean training gain"
        ),
        burn_in=(
            "the original k<3 fallback is a convention, not 'no history': "
            "events 2 and 3 have n_train=1 and n_train=2. Both k<3 and k<1 "
            "variants are reported."
        ),
        feasibility_constraint_binding=not identical,
        feasible_and_mean_identical=bool(identical),
        fixed_slope_minus4=dict(
            mean_gain=float(fixed.mean()),
            min_gain=float(fixed.min()),
            wins=int((fixed > 0).sum()),
            informative_min_gain=float(fixed.drop(index=ordered[8]).min()),
            informative_wins=int(
                (fixed.drop(index=ordered[8]) > 0).sum()
            ),
            invariant_event=ordered[8],
        ),
        results=results,
        family_sensitivity=sensitivity,
        decomposition=decomposition,
        cliff=cliff,
        day_risk=day_risk,
        paired_minus5_minus4=paired_stats,
        conclusion=(
            "Pre-cliff revenue does not identify -4.0: a mean-based causal "
            "selector picks the steepest available slope, and with the "
            "three-event burn-in it picks -5.0 on events 4-13 and -4.0 only "
            "on event 14, after the cliff. The cliff event is a -270.36 AUD "
            "underperformance versus the scalar baseline (0.137% of that "
            "event's revenue), not an absolute loss. Leave-one-event-out is "
            "retrospective and anti-causal: 13/14 folds contain the cliff in "
            "training, and the one fold that excludes it picks -5.0 and loses "
            "on it. The hand rule rests on the structural zero-crossing bound "
            "R(20)=0 and on tail-risk judgment, not on pre-cliff revenue. "
            "After the cliff, event 14 selects -4.0 (+177.28 AUD)."
        ),
        caveats=(
            "The candidate family came from an exploratory sweep on five "
            "events, so within-family selection does not remove family "
            "selection; the fine grid includes -4.75 and -5.0 outside the "
            "declared CEM box [-4.5,-0.25]. The feasibility guard never binds. "
            "The panel is reused; this is not a fresh holdout. The strong "
            "claim 'not causally learnable' is not supported; the supported "
            "claim is 'not identified by pre-cliff revenue'."
        ),
    )
    (OUT / "v46_causal.json").write_text(json.dumps(payload, indent=2) + "\n")

    for mode, result in results.items():
        print(f"[{mode}] k3 expanding {result['expanding_summary']}")
        print(f"[{mode}] k1 expanding {result['expanding_min_train_1_summary']}")
        print(f"[{mode}] loeo      {result['loeo_summary']}")
    print("\nfamily sensitivity (expanding, k=1):")
    for family, entry in sensitivity.items():
        print(
            family,
            "most_negative",
            entry["most_negative"],
            "k1",
            entry["expanding"]["1"]["selected_counts"],
            round(entry["expanding"]["1"]["mean_gain"], 3),
            entry["expanding"]["1"]["wins"],
            "loeo",
            entry["loeo"]["selected_counts"],
            round(entry["loeo"]["mean_gain"], 3),
        )
    print("\ndecomposition", json.dumps(decomposition, indent=2))
    print("\ncliff", json.dumps(cliff, indent=2))
    print("\nday risk", json.dumps(day_risk, indent=2))
    print("\npaired", json.dumps(paired_stats, indent=2))


if __name__ == "__main__":
    main()
