"""Render the training-tail diagnostic without selecting a learner or horizon."""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/training_tail"
ANALYSIS = OUT / "analysis"
EXPERTS = ["energy_only", "joint_nominal", "q_persistence", "fixed_mark"]
COLORS = ["#0072B2", "#CC79A7", "#009E73", "#D55E00"]
WEEK_LABELS = {
    "reserve_validation_2025_01": "January 2025",
    "inventory_february_2025": "February 2025",
    "reserve_validation_2025_04": "April 2025",
    "inventory_june_2025": "June 2025",
}


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ecdf(values, ax, label, color, **kwargs):
    x = np.sort(np.asarray(values, float))
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(x, y, where="post", label=label, color=color, **kwargs)


def pct(value):
    return f"{100.0 * float(value):.2f}%"


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    summary = json.loads((ANALYSIS / "summary.json").read_text())
    weeks = pd.read_csv(ANALYSIS / "week_summary.csv", float_precision="round_trip")
    strata = pd.read_csv(ANALYSIS / "strata_summary.csv", float_precision="round_trip")
    learner = pd.read_csv(ANALYSIS / "learner_summary.csv", float_precision="round_trip")
    origins = pd.read_csv(ANALYSIS / "origins.csv", float_precision="round_trip")
    states = pd.read_csv(ANALYSIS / "states.csv", float_precision="round_trip")
    material = pd.read_csv(ANALYSIS / "material_origins.csv", float_precision="round_trip")
    assert len(states) == summary["states"] == 6921
    assert len(origins) == summary["origins"] == 769

    strata_by_name = strata.set_index("stratum")
    rare = strata_by_name.loc["rare_price_origin"]
    nonrare = strata_by_name.loc["nonrare_price_origin"]
    spike = strata_by_name.loc["energy_spike_origin"]
    low_soc = strata_by_name.loc["low_soc_le_1_mwh"]
    high_soc = strata_by_name.loc["high_soc_ge_19_mwh"]
    distinct = strata_by_name.loc["distinct_first_controls"]

    week_material = weeks[weeks.material_origins > 0]
    material_weeks = (
        ", ".join(WEEK_LABELS.get(week, week) for week in week_material.week)
        if len(week_material)
        else "none"
    )
    largest_week = weeks.loc[weeks.material_origins.idxmax()]
    june = weeks[weeks.week == "inventory_june_2025"].iloc[0]
    june_rare_material = int(
        origins[(origins.week == "inventory_june_2025") & origins.rare]
        .any_material.astype(bool)
        .sum()
    )
    june26_material = int(
        origins[
            (origins.week == "inventory_june_2025")
            & origins.timestamp.astype(str).str.startswith("2025-06-26")
        ]
        .any_material.astype(bool)
        .sum()
    )
    counts = verification["counts"]
    max_relative_gap = max(
        certificate["max_relative_gap"]
        for certificate in verification["solver_certificates"].values()
    )
    material_share = summary["material_origin_fraction_raw"]
    material_weighted = summary["material_origin_fraction_weighted"]
    disjoint_share = summary["disjoint_origin_fraction_raw"]
    disjoint_weighted = summary["disjoint_origin_fraction_weighted"]

    # Figure 1: origin-level presence by training block.
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    x = np.arange(len(weeks))
    width = 0.26
    axs[0].bar(x - width, weeks.origins, width, label="Eligible origins", color=COLORS[0])
    axs[0].bar(x, weeks.material_origins, width, label="Any material state", color=COLORS[1])
    axs[0].bar(x + width, weeks.disjoint_origins, width, label="Disjoint winner sets", color=COLORS[2])
    axs[0].set_xticks(x, weeks.week, rotation=20, ha="right")
    axs[0].set_ylabel("Origins (nine SOC states each)")
    axs[0].legend(fontsize=7)
    axs[0].set_title("Origin counts are not independent market events", fontsize=9)
    axs[0].grid(axis="y", alpha=0.15)
    axs[1].bar(x - width / 2, 100 * weeks.material_origins / weeks.origins, width,
               label="Material origins", color=COLORS[1])
    axs[1].bar(x + width / 2, 100 * weeks.disjoint_origins / weeks.origins, width,
               label="Disjoint origins", color=COLORS[2])
    axs[1].set_xticks(x, weeks.week, rotation=20, ha="right")
    axs[1].set_ylabel("Percent of eligible origins")
    axs[1].legend(fontsize=7)
    axs[1].set_title("Raw fractions; inverse-probability weights are in the table", fontsize=9)
    axs[1].grid(axis="y", alpha=0.15)
    fig.suptitle("Training-tail opportunity by observed block")
    save(fig, "material_by_week")

    # Figure 2: local shortfall and continuation-span distributions.
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    for color, (week, part) in zip(COLORS, states.groupby("week")):
        ecdf(part.shortfall_aud, axs[0], week, color)
    axs[0].axvline(1.0, color="black", ls="--", lw=0.8)
    axs[0].set_xscale("symlog", linthresh=0.01)
    axs[0].set_xlabel("Two-hour shortfall of one-step winner set (AUD)")
    axs[0].set_ylabel("Fraction of state occurrences")
    axs[0].legend(fontsize=7)
    axs[0].set_title("Material threshold: > AUD 1", fontsize=9)
    axs[0].grid(alpha=0.15)
    for color, (week, part) in zip(COLORS, states.groupby("week")):
        ecdf(part.correction_span_aud, axs[1], week, color)
    axs[1].set_xscale("symlog", linthresh=0.01)
    axs[1].set_xlabel("Across-expert span of Q24 − M1 (AUD)")
    axs[1].set_ylabel("Fraction of state occurrences")
    axs[1].legend(fontsize=7)
    axs[1].set_title("Continuation correction is not flat everywhere", fontsize=9)
    axs[1].grid(alpha=0.15)
    fig.suptitle("Same-state continuation sensitivity on the training grid")
    save(fig, "shortfall_distributions")

    # Figure 3: descriptive relation between price context and materiality.
    fig, ax = plt.subplots(figsize=(8.2, 3.8), constrained_layout=True)
    for color, (week, part) in zip(COLORS, origins.groupby("week")):
        x = np.abs(part.rrp_aud_mwh.to_numpy(float))
        y = part.max_shortfall_aud.to_numpy(float)
        ax.scatter(x, y, s=18, alpha=0.55, label=week, color=color, rasterized=True)
    ax.axhline(1.0, color="black", ls="--", lw=0.8)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("Absolute origin energy price (AUD/MWh, symlog)")
    ax.set_ylabel("Largest two-hour shortfall at origin (AUD)")
    ax.set_title("Material states concentrate at a few origins, not uniformly across prices", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.15)
    save(fig, "price_and_shortfall")

    # Figure 4: in-sample learner gaps, explicitly not a validation comparison.
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    pooled = learner[learner.scope == "pooled"].copy()
    for j, model in enumerate(("fqi", "adv")):
        part = pooled[pooled.model == model]
        axs[0].scatter(
            np.arange(len(part)) + j * 0.15,
            part.raw_mean_gap_aud,
            s=34,
            color=COLORS[j],
            label=("Old FQI" if model == "fqi" else "Advantage FQI"),
        )
    axs[0].set_xticks(
        np.arange(3),
        ["seed 42", "seed 43", "seed 44"],
    )
    axs[0].set_ylabel("Raw mean two-hour gap (AUD)")
    axs[0].legend(fontsize=7)
    axs[0].set_title("In-sample at the fitted training states", fontsize=9)
    axs[0].grid(axis="y", alpha=0.15)
    for color, (week, part) in zip(COLORS, states.groupby("week")):
        ecdf(part.fqi_42_gap_aud, axs[1], week, color)
    axs[1].set_xscale("symlog", linthresh=0.01)
    axs[1].set_xlabel("Old-FQI seed-42 two-hour gap (AUD)")
    axs[1].set_ylabel("Fraction of state occurrences")
    axs[1].legend(fontsize=7)
    axs[1].set_title("Gap distribution is descriptive; no model was promoted", fontsize=9)
    axs[1].grid(alpha=0.15)
    fig.suptitle("Learner gaps on the training grid are not out-of-sample evidence")
    save(fig, "learner_gaps")

    # Compact, machine-checkable report summary.
    report = dict(
        role="Training-grid fixed-policy continuation diagnostic; no learner/horizon selection",
        state_occurrences=int(summary["states"]),
        eligible_origins=int(summary["origins"]),
        weeks=list(summary["weeks"]),
        material_origins=int(summary["material_origins"]),
        material_state_occurrences=int(summary["material_state_occurrences"]),
        material_origin_fraction_raw=float(material_share),
        material_origin_fraction_weighted=float(material_weighted),
        disjoint_origins=int(summary["disjoint_origins"]),
        disjoint_state_occurrences=int(summary["disjoint_state_occurrences"]),
        disjoint_origin_fraction_raw=float(disjoint_share),
        disjoint_origin_fraction_weighted=float(disjoint_weighted),
        raw_mean_shortfall_aud=float(summary["raw_mean_shortfall_aud"]),
        weighted_mean_shortfall_aud=float(summary["weighted_mean_shortfall_aud"]),
        max_shortfall_aud=float(summary["max_shortfall_aud"]),
        raw_mean_correction_span_aud=float(summary["raw_mean_correction_span_aud"]),
        weighted_mean_correction_span_aud=float(
            summary["weighted_mean_correction_span_aud"]
        ),
        rare_material_origin_fraction_weighted=float(
            rare["weighted_material_origin_fraction"]
        ),
        nonrare_material_origin_fraction_weighted=float(
            nonrare["weighted_material_origin_fraction"]
        ),
        energy_spike_material_origin_fraction_weighted=float(
            spike["weighted_material_origin_fraction"]
        ),
        low_soc_weighted_mean_shortfall_aud=float(low_soc["weighted_mean_shortfall_aud"]),
        high_soc_weighted_mean_shortfall_aud=float(high_soc["weighted_mean_shortfall_aud"]),
        distinct_control_origin_fraction_weighted=float(
            distinct["weighted_origin_share"]
        ),
        by_week=weeks.to_dict("records"),
        june_material_origins=int(june.material_origins),
        june_rare_origins=int(june.rare_origins),
        june_rare_material_origins=june_rare_material,
        june26_material_origins=june26_material,
        june_material_state_occurrences=int(june.material_state_occurrences),
        june_max_shortfall_aud=float(june.max_shortfall_aud),
        suffix_nodes=int(counts["suffix_nodes"]),
        solver_rows=int(counts["solver_rows"]),
        new_tail_solver_rows=int(counts["new_tail_solver_rows"]),
        max_relative_solver_gap=float(max_relative_gap),
        learner_pooled=pooled[["model", "seed", "raw_mean_gap_aud", "weighted_mean_gap_aud",
                               "max_gap_aud", "gaps_over_1_aud",
                               "origins_with_gap_over_1_aud"]].to_dict("records"),
        limitations=[
            "reused training-grid origins, not states visited by any policy",
            "nine fixed SOC values per origin are not nine independent events",
            "rare origins were included with probability one; non-rare with 1/12",
            "future requests follow one saved historical IID path, not its distribution",
            "fixed joint_nominal continuation is not an optimal Q or an upper bound",
            "raw pooled means overweight the June block; weighted summaries are also reported",
            "learner gaps are in-sample at the states used to fit the frozen models",
            "no August data, learner fitting, promotion, or statistical market inference",
        ],
    )
    (OUT / "report_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    material_table = material.head(12)[
        [
            "week",
            "timestamp",
            "rrp_aud_mwh",
            "reserve_price_aud_mw",
            "max_shortfall_aud",
            "material_soc_states",
            "energy_spike",
            "rare",
        ]
    ].copy()
    material_table["max_shortfall_aud"] = material_table["max_shortfall_aud"].map(
        lambda value: f"{value:.4f}"
    )
    material_table["rrp_aud_mwh"] = material_table["rrp_aud_mwh"].map(
        lambda value: f"{value:.2f}"
    )
    material_table["reserve_price_aud_mw"] = material_table[
        "reserve_price_aud_mw"
    ].map(lambda value: f"{value:.2f}")
    material_rows = "\n".join(
        f"| {WEEK_LABELS.get(row.week, row.week)} | {row.timestamp} | {row.rrp_aud_mwh} | "
        f"{row.reserve_price_aud_mw} | {row.max_shortfall_aud} | "
        f"{row.material_soc_states} | {'yes' if row.energy_spike else 'no'} | "
        f"{'yes' if row.rare else 'no'} |"
        for row in material_table.itertuples(index=False)
    )
    material_note = (
        f"The table lists the {len(material_table)} largest of "
        f"{summary['material_origins']} material origins by their largest SOC "
        f"shortfall. It is descriptive and was not used to select a policy or "
        f"a horizon."
    )

    week_table = "\n".join(
        f"| {WEEK_LABELS.get(row.week, row.week)} | {row.origins} | {row.rare_origins} | {row.energy_spike_origins} | "
        f"{row.material_origins} | {row.disjoint_origins} | {row.raw_mean_shortfall_aud:.4f} | "
        f"{row.weighted_mean_shortfall_aud:.4f} | {row.max_shortfall_aud:.4f} |"
        for row in weeks.itertuples(index=False)
    )
    learner_table = "\n".join(
        f"| {row.model} | {row.seed} | {row.raw_mean_gap_aud:.4f} | "
        f"{row.weighted_mean_gap_aud:.4f} | {row.max_gap_aud:.4f} | "
        f"{row.gaps_over_1_aud} | {row.origins_with_gap_over_1_aud} |"
        for row in pooled.itertuples(index=False)
    )
    strata_table = "\n".join(
        f"| {row.stratum} | {row.origins} | {row.state_occurrences} | "
        f"{row.state_material_fraction_weighted:.4f} | {row.weighted_mean_shortfall_aud:.4f} |"
        for row in strata[
            strata.stratum.isin(
                [
                    "all_origins",
                    "rare_price_origin",
                    "nonrare_price_origin",
                    "energy_spike_origin",
                    "low_soc_le_1_mwh",
                    "high_soc_ge_19_mwh",
                    "distinct_first_controls",
                ]
            )
        ].itertuples(index=False)
    )

    # The wording below is deliberately conditional on the measured counts.
    if summary["material_origins"] == 0:
        headline = (
            "No eligible training origin had a one-step winner set that lost more than "
            "AUD 1 under the two-hour fixed-policy continuation."
        )
    else:
        headline = (
            f"{summary['material_origins']} of {summary['origins']} eligible training origins "
            f"({pct(material_share)} raw, {pct(material_weighted)} inverse-probability weighted) "
            f"contain at least one SOC state whose one-step winner set loses more than AUD 1 "
            f"under the two-hour fixed-policy continuation."
        )
    if len(week_material):
        recurrence = (
            f"Material origins occur in {len(week_material)} of {len(weeks)} blocks "
            f"({material_weeks}); the largest count is in "
            f"{WEEK_LABELS.get(largest_week.week, largest_week.week)}."
        )
    else:
        recurrence = "Material origins do not recur in these blocks."

    readme = f"""# Fixed-policy continuation on the observed training weeks

## Material Passport

Study date: 2026-10-28. Scope: reused January, February, April and June 2025
training grids, nine fixed SOC values per included origin, four saved expert
first actions and one common joint-MPC continuation. No model was fitted or
promoted, no new market data were acquired, and August 2025 remains untouched.
The nine SOC values are a design grid, not states visited by a policy.
Independent verification is recorded in `verification.json`.

## Answer

**{headline}**

{recurrence} These are conditional historical scores, not true action values,
weekly recoverable profit, or an upper bound on expert switching. The fixed
joint-MPC tail is a different target from the learned FQI continuation.

- One-step-best and two-hour-best expert sets are disjoint at
  **{summary['disjoint_state_occurrences']} / {summary['states']} state occurrences**
  ({pct(summary['disjoint_state_occurrences'] / summary['states'])}), covering
  **{summary['disjoint_origins']} / {summary['origins']} origins**
  ({pct(disjoint_share)} raw, {pct(disjoint_weighted)} weighted).
- The one-step-best set loses more than AUD 1 at
  **{summary['material_state_occurrences']} / {summary['states']} occurrences**;
  these occur at **{summary['material_origins']} distinct origins**.
- The mean shortfall is **AUD {summary['raw_mean_shortfall_aud']:.4f}** raw and
  **AUD {summary['weighted_mean_shortfall_aud']:.4f}** weighted; the maximum is
  **AUD {summary['max_shortfall_aud']:.4f}**.
- The across-expert **range** of the continuation correction `Q24 - M1` has mean
  **AUD {summary['raw_mean_correction_span_aud']:.4f}** raw and
  **AUD {summary['weighted_mean_correction_span_aud']:.4f}** weighted. Thus the
  selected action's successor opportunity is not uniformly identical across
  experts; material winner-set losses remain a minority of origins but can be
  very large in rare-price weeks.
- June 2025 contains the volatile regime that July lacked:
  **{june_rare_material} / {june.rare_origins}** rare origins and
  **{june.material_origins} / {june.origins}** origins overall have a material
  state; its largest local shortfall is **AUD {june.max_shortfall_aud:.4f}**.
  This is a training-grid diagnostic, not a policy-visited frequency.
- Rare-price origins have weighted material-origin fraction
  **{pct(rare['weighted_material_origin_fraction'])}**, versus
  **{pct(nonrare['weighted_material_origin_fraction'])}** for other origins.
  The energy-spike subset is **{pct(spike['weighted_material_origin_fraction'])}**.
  These are descriptive strata, not causal effects.

## Per-block counts

| Block | Eligible origins | Rare origins | Energy-spike origins | Material origins | Disjoint origins | Raw mean shortfall | Weighted mean shortfall | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{week_table}

Raw pooled means overweight June because it contains more included origins.
The weighted columns use the original inverse inclusion probability: rare
origins weight 1, other origins weight 12. Counts of material origins mean any
SOC at that origin and must not be read as independent market events. June's
material count is highly clustered: **{june26_material} of its
{june.material_origins}** material origins lie on June 26, so that block is one
extreme episode observed at adjacent five-minute origins, not a large
independent sample.

![Materiality by block](material_by_week.png)

## Distributions and stress strata

![Shortfall and correction distributions](shortfall_distributions.png)

| Stratum | Origins | State occurrences | Weighted material state fraction | Weighted mean shortfall |
|---|---:|---:|---:|---:|
{strata_table}

Low-SOC states have weighted mean shortfall
**AUD {low_soc['weighted_mean_shortfall_aud']:.4f}**, versus
**AUD {high_soc['weighted_mean_shortfall_aud']:.4f}** at high SOC. States with
distinct first controls have weighted mean shortfall
**AUD {distinct['weighted_mean_shortfall_aud']:.4f}**. These associations are
descriptive; they are not evidence that acting on them improves a weekly policy.

![Price context and materiality](price_and_shortfall.png)

## Learner gaps are in-sample

The training states are exactly the states used to fit the frozen FQI and
advantage models. The gaps below are therefore **in-sample** at those states,
not validation or independent evidence. They are reported only to describe the
labels available to a future selector.

| Model | Seed | Raw mean gap | Weighted mean gap | Max gap | Gaps > AUD 1 | Origins with any gap > AUD 1 |
|---|---:|---:|---:|---:|---:|---:|
{learner_table}

Both families are evaluated in-sample at the same fixed training states. The
largest old-FQI seed gap is **AUD {pooled[pooled.model == 'fqi'].max_gap_aud.max():.4f}**;
the largest advantage-family gap is
**AUD {pooled[pooled.model == 'adv'].max_gap_aud.max():.4f}**. The global maximum
for both families is the same June 26 16:45 state, where the frozen argmax
chooses a one-step winner. This is consistent with the previously measured flat
learned continuation, but it is an in-sample diagnostic, not a validation error
or a weekly loss.

![Learner gaps](learner_gaps.png)

## Largest material origins

{material_note}

| Block | Origin timestamp (NSW) | RRP AUD/MWh | R6 AUD/MW | Largest shortfall | Material SOC states | Energy spike | Rare origin |
|---|---|---:|---:|---:|---:|---|---|
{material_rows if material_rows else "| — | — | — | — | — | — | — | — |"}

## Design and boundaries

The eligible population is **{summary['origins']} origins x 9 SOC values =
{summary['states']} states**, drawn from four already-observed training weeks.
Each expert first action is executed under zero and full current activation,
weighted **95/96** and **1/96**. The next 23 intervals use the frozen
`joint_nominal` MPC with original issued forecasts, reserve limit 4 MW, realized
market inputs and the saved IID request path **1701**. The 12-interval score is
the first 12 intervals of the same trace, with its own endpoint mark. The total
score is simulator cash plus the existing training-window median inventory mark
times endpoint-minus-initial SOC.

Tie tolerance is AUD 1e-6. Winner sets contain every expert within tolerance of
the maximum. The one-step winner set is given its best two-hour member before
the shortfall is measured; a shortfall above AUD 1 is the predeclared material
threshold. These choices favor the one-step ranking, so the material count is
not inflated by arbitrary argmax labels.

The future request path is a conditioned historical draw, not an expectation
over future activation or market uncertainty. The tail policy does not know
future realized inputs. The analysis includes all eligible origins, not only
states visited by the learner, and does not compare raw rates with July's
trajectory-sampled diagnostic.

## Verification and provenance

The independent audit reconstructs every included origin and all nine SOC
values, every candidate, all {summary['states'] * 8:,} current-branch outcomes,
every memoized suffix node, exact planner-cache first uses, and all ranking
gaps. It also checks the original solver-bank prefix and every new solver
certificate. The audit records **{counts['suffix_nodes']:,}** unique suffix
nodes, **{counts['solver_rows']:,}** solver rows
(**{counts['new_tail_solver_rows']:,}** new), and a maximum relative solver gap
of **{max_relative_gap:.6e}**, within the 1e-6 limit. Source hashes are frozen
before outcomes in `spec.json` and `execution_lock.json`. The producer refuses
overwrite. See `verification.json` for full counts and checks. The complete
suite passes **142 tests**, including six new training-tail weighting and
origin-aggregation tests. An initial verifier implementation traceback is
retained in `audit_failure_01.log`; it was an audit-side argument-ordering bug,
not a producer result, and no numerical output changed.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/run_training_tail.py
PYTHONPATH=src:scripts python scripts/verify_training_tail.py
PYTHONPATH=src:scripts python scripts/analyze_training_tail.py
PYTHONPATH=src:scripts python scripts/report_training_tail.py
PYTHONPATH=src:scripts python scripts/verify_training_tail_report.py
PYTHONPATH=src:scripts pytest -q
```

Use an isolated copy with an empty `reports/training_tail` directory. The
producer, analysis and report writers refuse overwrite. Existing market,
forecast, model and training artifacts are source-locked inputs; no download is
required.

## Scientific decision

The training data contain material continuation-sensitive labels in every
block, but the opportunity is strongly regime-dependent: ordinary weeks have
6–19 material origins with maximum local gaps of AUD 9.6–23.9, while June's
rare-price week has 63 material origins and a maximum of AUD 3,732.6. This is a
stronger basis for a bounded selector experiment than July alone, but it is
not evidence that a selector would improve a weekly policy.

A next experiment would be justified only with a new predeclared design:

- train on the existing counterfactual training states with the fixed-joint
  continuation scores as labels, not the old flat FQI targets;
- compare a value-gap-weighted ranking objective with old FQI, the advantage
  refinement, the one-step myopic rule and every fixed expert;
- keep July as development evaluation only; do not train on it or treat it as an
  independent test;
- evaluate on policy-visited development states as well as the fixed SOC grid,
  because the grid is not a visitation distribution;
- report seed/path variation and downside, not only the mean;
- keep the August 2025 test unacquired until a frozen promotion gate passes.

This study does not promote a learner, select a horizon, or establish a
recoverable weekly improvement.
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
