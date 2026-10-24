"""Combined transparent report: initial weeks plus separately frozen full months."""

import hashlib
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from report_expanded import markdown_table

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "reports/full_months"


def main():
    assert (FULL / "COMPLETE.json").exists()
    audit = json.loads((FULL / "verification.json").read_text())
    first_audit = json.loads((ROOT / "reports/expanded/verification.json").read_text())
    first = pd.read_csv(ROOT / "reports/expanded/metrics.csv")
    full = pd.read_csv(FULL / "metrics.csv")
    first["test_days"] = 7
    metrics = pd.concat([first, full], ignore_index=True)
    metrics.to_csv(ROOT / "reports/study_metrics.csv", index=False)
    order = ["january", "february", "april", "july", "august"]
    methods = [
        "rule",
        "persistence",
        "persistence_lex",
        "seasonal",
        "ridge_default",
        "ridge_selected",
        "oracle",
    ]
    labels = {
        "rule": "Rule",
        "persistence": "Persistence",
        "persistence_lex": "Persistence + tie rule",
        "seasonal": "Previous day",
        "ridge_default": "Ridge 2 h",
        "ridge_selected": "Ridge 6 h (selected)",
        "oracle": "Hindsight",
    }
    total = metrics.groupby("method").net_value_aud.sum()
    rules = total["rule"]
    learned = total["ridge_selected"]
    lex = total["persistence_lex"]
    best_classical = total.loc[
        ["rule", "persistence", "persistence_lex", "seasonal"]
    ].idxmax()
    test_intervals = 0
    regimes = []
    attribution = []
    all_dates = []
    for name in order:
        frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        row = metrics[metrics.window == name].iloc[0]
        count = int(row.test_days) * 288
        test = frame.iloc[-count:]
        test_intervals += len(test)
        all_dates.extend(test.timestamp.tolist())
        regimes.append(
            {
                "Window": name,
                "Days": int(row.test_days),
                "Negative intervals": int((test.RRP < 0).sum()),
                "Spike intervals >1000": int((test.RRP > 1000).sum()),
                "Min AUD/MWh": float(test.RRP.min()),
                "Max AUD/MWh": float(test.RRP.max()),
            }
        )
        directory = (
            FULL if name in ["february", "august"] else ROOT / "reports/expanded"
        )
        events = {}
        for method in methods:
            tr = pd.read_csv(directory / name / (method + "_trajectory.csv"))
            spike = tr.price > 1000
            events[method] = {
                "spike": float(tr.loc[spike, "reward_aud"].sum()),
                "other": float(tr.loc[~spike, "reward_aud"].sum()),
            }
        sub = metrics[metrics.window == name].set_index("method")
        r = sub.loc["ridge_selected"]
        base = sub.loc["rule"]
        inventory = float(r.terminal_adjustment_aud - base.terminal_adjustment_aud)
        spike_diff = events["ridge_selected"]["spike"] - events["rule"]["spike"]
        other_diff = events["ridge_selected"]["other"] - events["rule"]["other"]
        delta = float(r.net_value_aud - base.net_value_aud)
        if abs(delta - spike_diff - other_diff - inventory) > 1e-5:
            raise AssertionError("Cash attribution mismatch")
        attribution.append(
            {
                "Window": name,
                "Ridge minus rule net AUD": delta,
                "Spike cash difference AUD": spike_diff,
                "Other cash difference AUD": other_diff,
                "Inventory difference AUD": inventory,
                "Ridge minus persistence tie AUD": float(
                    r.net_value_aud - sub.loc["persistence_lex", "net_value_aud"]
                ),
            }
        )
    if len(set(all_dates)) != len(all_dates):
        raise AssertionError("Held-out date overlap")
    regimes = pd.DataFrame(regimes)
    regimes.to_csv(ROOT / "reports/study_regimes.csv", index=False)
    attribution = pd.DataFrame(attribution)
    attribution.to_csv(ROOT / "reports/study_attribution.csv", index=False)
    full_regimes = regimes[regimes.Window.isin(["february", "august"])]
    pivot = metrics.pivot(
        index="method", columns="window", values="net_value_aud"
    ).reindex(methods)[order]
    pivot["Total 80 days"] = pivot.sum(axis=1)
    pivot = pivot.rename(index=labels).rename_axis("Controller").reset_index()
    wins = int((attribution["Ridge minus rule net AUD"] > 0).sum())
    (FULL / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, name in zip(axes, ["february", "august"]):
        sub = (
            metrics[metrics.window == name]
            .set_index("method")
            .loc[
                ["rule", "persistence_lex", "ridge_default", "ridge_selected", "oracle"]
            ]
        )
        ax.bar(
            range(5),
            sub.incremental_battery_value_aud,
            color=["#6b7280", "#0f766e", "#93c5fd", "#2563eb", "#a16207"],
        )
        ax.set_xticks(
            range(5),
            [
                "Rule",
                "Persistence\n+ tie rule",
                "Ridge\n2 h",
                "Ridge\n6 h",
                "Hindsight",
            ],
        )
        ax.set_title(name.capitalize() + " full month")
        ax.grid(axis="y", alpha=0.2)
        ax.axhline(0, color="black", lw=0.5)
    axes[0].set_ylabel("Increment over passive solar, including inventory (AUD)")
    fig.tight_layout()
    fig.savefig(FULL / "figures/comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(5)
    width = 0.36
    ax.bar(
        x - width / 2,
        attribution["Ridge minus rule net AUD"],
        width,
        label="Selected ridge minus rule",
    )
    ax.bar(
        x + width / 2,
        attribution["Ridge minus persistence tie AUD"],
        width,
        label="Selected ridge minus persistence + tie rule",
    )
    ax.set_xticks(x, [name.capitalize() for name in order])
    ax.set_ylabel("Paired difference in net value (AUD)")
    ax.axhline(0, color="black", lw=0.7)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/study_differences.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
    for ax, name in zip(axes, ["february", "august"]):
        for method in ["rule", "persistence_lex", "ridge_selected", "oracle"]:
            tr = pd.read_csv(FULL / name / (method + "_trajectory.csv"))
            ax.plot(
                pd.to_datetime(tr.timestamp),
                tr.reward_aud.cumsum(),
                label=labels[method],
                lw=0.9,
            )
        ax.set_title(name.capitalize())
        ax.set_ylabel("Cumulative cash (AUD)")
        ax.grid(alpha=0.2)
        ax.legend(ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FULL / "figures/cumulative_cash.png", dpi=160)
    plt.close(fig)
    unique_archives = set()
    for name in order:
        for entry in json.loads(
            (ROOT / "data/expanded" / name / "manifest.json").read_text()
        ):
            unique_archives.add(entry["file"])
    report = f"""# Study results: spike diagnosis and expanded control evaluation

Completed 2026-10-24. Read this alongside the exact model assumptions; these are
simulated economic values, not realized trading profits.

## Main finding

Across **80 non-overlapping held-out days in five chronological blocks**, selected
six-hour ridge MPC has total inventory-adjusted value **AUD {learned:,.2f}**,
versus **AUD {rules:,.2f}** for the rule (difference **AUD {learned - rules:+,.2f}**,
**{100 * (learned - rules) / rules:+.1f}%**). The tie-controlled persistence comparator has
**AUD {lex:,.2f}**; ridge differs from it by **AUD {learned - lex:+,.2f}**.

Selected ridge beats the rule in **{wins} of 5** blocks. The highest-total fixed
classical comparator in this sample is **{labels[best_classical]}**. This is a
retrospective comparison, not a policy chosen using test outcomes.

These totals sum five independently initialized replays; storage carries through
each block with no daily reset. Report all blocks rather than retaining only
favorable weeks. Differences in block duration mean that one month can dominate
the aggregate; paired block results are shown below.

## 1. Why the October pilot failed

The learned battery was empty before 10 of 12 spike intervals. It also charged
at expensive realized prices that were unavailable at decision time. The simple
rule entered the event with ample inventory and discharged at every spike.
Persistence had energy but deferred discharge under flat forecasts. A controlled
check confirms an immediate-discharge plan with exactly the same primary forecast
value as the postponed plan. The new lexicographic comparator prefers earlier
export among equal-value plans. It is included as an additional baseline, while
the original results remain preserved.

This tie rule alone does not cure the original October joint replay. Its net
value is AUD 16,338.87 versus AUD 16,211.28 originally. The main learned-policy
failure in that event therefore cannot be explained away as just a solver tie.
[Detailed diagnosis and issued forecasts](diagnostics/README.md).

## 2. What horizon and terminal treatment changed

The original October validation sweep does not support 'longer is always better'.
For the new evaluation, January validation alone selected a **six-hour horizon**
and **terminal multiplier 1.0**, from a 3x3 grid. The winner's margin over the
runner-up was only about AUD 5.15, so the choice is fragile. These settings were
frozen before all new test runs. Internal planning terminal values and the common
inventory valuation used for scoring are kept separate.

[Initial frozen protocol](../docs/expanded_protocol.md),
[January grid](expanded/selection_grid.csv),
[October validation sensitivity](diagnostics/validation_sensitivity.csv).

## 3. Results on untouched historical test periods

The initial three seasonal weeks contain no >AUD 1,000/MWh prices. Rather than
claiming spike robustness from them, a separately frozen calendar extension added
all of February and all of August. The extension was chosen after observing that
coverage gap, before reading the new months' test prices or profits. It did not
retune the horizon, terminal multiplier, trading thresholds or model design using
those test outcomes. Local forecast alpha still uses only pretest validation.

| Phase | Test blocks | Days | Status |
|---|---|---:|---|
| Initial seasonal study | January 22–28, April 22–28, July 22–28 | 21 | Predeclared in expanded.json |
| Coverage extension | Full February and August | 59 | Separately frozen in full_months.json |

All intervals use fixed AEST ending timestamps, including the final midnight
label. Each block has 14 preceding training days and 7 validation days. Pretest
history can overlap earlier studies' test observations, as in causal walk-forward
fitting; test dates themselves do not overlap. This is historical replay after an
explored October pilot, not a prospective or multi-year evaluation.

### Inventory-adjusted net value, AUD

{markdown_table(pivot)}

Full records include cash, endpoint inventory adjustment, throughput, projections,
solver times, incremental value over passive solar and hindsight regret. Per-step
times exclude batched forecast preparation and the oracle's initial full-window
solve; they are not end-to-end latency claims. All
controllers use the same battery, connection limit, solar replay and scoring
valuation within each block. No reserve earnings enter these five blocks.

### Price coverage

{markdown_table(regimes)}

Negative and spike periods are reported after acquisition, without removing days.
The comparison does not establish performance on all possible spike types.
The rule uses fixed 25th/75th pretest price quantiles; those quantile levels were
not validation-optimized. Its result is a predefined baseline, not the best
possible threshold policy. Validation-tuned rule thresholds are a useful next
baseline check before making stronger superiority claims.

### Where the rule-versus-ridge gap comes from

{markdown_table(attribution)}

Spike and other-interval cash differences plus final inventory difference equal
the net-value difference exactly. This is accounting attribution by realized price,
not proof of a causal effect of the price regime or a guarantee about future spikes.

## Verification

**35 controller/block replays**, **{test_intervals:,} unique held-out market intervals**,
**{audit["executed_intervals"] + first_audit["executed_intervals"]:,} executed controller intervals**,
and **{len(unique_archives)} unique raw archive hashes** were checked independently.
Every trajectory satisfies battery dynamics, operating modes, connection limits,
no hypothetical reserve earnings, cash accounting and continuous inventory. Daily
inventory-adjusted values telescope to their block totals. Hindsight upper bounds
and frozen source/selection fingerprints pass. The August offline hindsight solve
needed a separately recorded 120-second deadline after the original ten-second
limit was reached; its solver gap and supplemental source fingerprint are audited.
Online-controller settings were unchanged. Data validation rejects missing,
nonfinite and duplicate intervals; no price interpolation was used.

## Interpretation and next experiment

A learned mean forecast can help routine arbitrage and still fail badly around
rare events. A short study containing a favorable or unfavorable event is not
sufficient evidence for universal learning superiority. The strongest next
experiment is joint uncertainty/scenario forecasting with non-anticipative MPC,
compared with the rule, both persistence variants and both ridge variants. That
experiment must use new evaluation blocks and preserve the current benchmark.
A direct SAC policy can then use exactly the same simulator if required by the
course scope; changing physical and market assumptions simultaneously would
obscure the learning comparison.

Solar is scaled dispatched telemetry, not available unconstrained generation.
Reserve delivery/registration remains unvalidated and is excluded here. Degradation
is a simple throughput charge; costs such as capex and market fees are absent.
No emissions reduction, annual return, tail-risk guarantee or statistical-significance
claim is supported. Five test blocks from one year are still a limited sample.

## Review and reproduce

- [Full-month figures](full_months/figures/comparison.png)
- [Full-month cumulative cash](full_months/figures/cumulative_cash.png)
- [Paired block differences](figures/study_differences.png)
- [Initial three-week report](expanded/README.md)
- [Combined metrics](study_metrics.csv), [regimes](study_regimes.csv), [gap attribution](study_attribution.csv)
- [Initial independent audit](expanded/verification.json), [full-month audit](full_months/verification.json)
- [Project instructions](../README.md), [model contract](../docs/formulation.md)

Original pilot outputs and source are preserved under archive/pilot_v1.
"""
    (ROOT / "reports/study_results.md").write_text(report)
    full_report = f"""# Full-month extension

Frozen calendar extension: February (28 days) and August (31 days), each with
14 preceding training days and 7 validation days. Planner settings remain fixed
from January validation; no test-profit tuning. See the [combined study report](../study_results.md)
for results, adaptation disclosure and limitations.

{markdown_table(full.pivot(index="method", columns="window", values="net_value_aud").reindex(methods).rename(index=labels).rename_axis("Controller").reset_index())}

## Test price coverage

{markdown_table(full_regimes)}

Audit: {audit["controller_runs"]} controller runs, {audit["executed_intervals"]:,}
executed intervals, {audit["raw_archive_hashes"]} archive hash references passed.
Shared cached archives across study phases are deduplicated in the combined report.

- [Comparison figure](figures/comparison.png)
- [Cumulative cash](figures/cumulative_cash.png)
- [Metrics](metrics.csv), [daily values](daily_values.csv)
- [Frozen run specification](run_spec.json), [independent verification](verification.json)

Per-controller trajectories and completion checkpoints are in the monthly folders.
"""
    (FULL / "README.md").write_text(full_report)
    sources = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ["src", "scripts", "configs", "tests"]
        for p in (ROOT / directory).rglob("*")
        if p.is_file() and "__pycache__" not in str(p)
    }
    (FULL / "source_manifest.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(report[:1300])


if __name__ == "__main__":
    main()
