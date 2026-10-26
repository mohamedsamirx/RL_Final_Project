"""Report the complete audited clipping/coordinate intervention without reselection."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spo_intervention"
ARMS = [("physical", "exact_clip"), ("physical", "straight_through"),
        ("training_scaled", "exact_clip"), ("training_scaled", "straight_through")]
LABELS = ["Physical\nexact clip", "Physical\nstraight-through", "Training-scaled\nexact clip", "Training-scaled\nstraight-through"]
COLORS = ["#0072B2", "#56B4E9", "#009E73", "#E69F00"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |",
                       *["| " + " | ".join(str(v) for v in row) + " |" for row in rows]])


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    spec = json.loads((OUT / "run_spec.json").read_text())
    p = spec["protocol"]
    selection = json.loads((OUT / "selection.json").read_text())
    scores = pd.read_csv(OUT / "validation_results.csv")
    summary = pd.read_csv(OUT / "selection_summary.csv").set_index("candidate")
    effects = pd.read_csv(OUT / "factorial_effects.csv")
    forecasts = pd.read_csv(OUT / "forecast_diagnostics.csv")
    train = pd.read_csv(OUT / "training_summary.csv")
    baseline = selection["initialization_value_aud"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.grid":True, "grid.alpha":.15,
                         "axes.axisbelow":True, "pdf.fonttype":42, "ps.fonttype":42})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, layout="constrained")
    value_rows = []
    for ax, rate in zip(axes, p["learning_rates"]):
        for x, ((coordinate, rule), color) in enumerate(zip(ARMS, COLORS)):
            candidate = f"{coordinate}__{rule}__lr{rate:g}"
            group = scores[scores.candidate == candidate].sort_values("seed")
            for j, (value, marker) in enumerate(zip(group.mean_validation_value_aud, ['o', 's', '^'])):
                ax.scatter(x + (j-1)*.12, value, color=color, marker=marker, s=42,
                           label=f"Seed {p['seeds'][j]}" if x == 0 else None)
            ax.scatter(x, group.mean_validation_value_aud.median(), color="#222222", marker="_", s=280)
            row = summary.loc[candidate]
            value_rows.append([coordinate, "Exact clip" if rule == "exact_clip" else "STE heuristic", f"{rate:g}",
                               f"{row['median']:,.2f}", f"{row['min']:,.2f}", f"{row['max']:,.2f}", f"{row['median']-baseline:+,.2f}"])
        ax.axhline(baseline, color="#444444", linestyle="--", linewidth=1.2)
        ax.set_xticks(range(4), LABELS)
        ax.set_title(f"Learning rate {rate:g}")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].set_ylabel("Mean validation value across activation cases · AUD")
    axes[1].legend(loc="lower left", frameon=False, fontsize=8)
    fig.suptitle("All seeds, identical forward model · black marks: medians; dashed: shared init", fontsize=11)
    save(fig, "validation_by_seed")

    keys = ["straight_through_in_physical_aud", "coordinate_under_exact_clip_aud", "interaction_aud", "combined_minus_physical_exact_aud"]
    labels = ["STE in physical\ncoordinates", "Scaling under\nexact clip", "Interaction", "Combined\nminus control"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, layout="constrained")
    for ax, rate in zip(axes, p["learning_rates"]):
        data = effects[effects.rate == rate].sort_values("seed")
        for x, key in enumerate(keys):
            values = data[key].to_numpy()
            ax.vlines(x, values.min(), values.max(), color=COLORS[x], linewidth=2)
            ax.scatter(x+np.array([-.1,0,.1]), values, color=COLORS[x], s=30)
            ax.scatter(x, np.median(values), color="#222222", marker="_", s=240)
        ax.axhline(0, color="#444444", linewidth=1)
        ax.set_xticks(range(4), labels)
        ax.set_title(f"Learning rate {rate:g}")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:+,.0f}"))
    axes[0].set_ylabel("Paired seed validation-value difference · AUD")
    fig.suptitle("Factorial contrasts · seed ranges are not confidence intervals", fontsize=11)
    save(fig, "factorial_effects")

    fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
    merged = forecasts.merge(scores[["candidate", "seed", "mean_validation_value_aud"]], on=["candidate", "seed"])
    for color, (coordinate, rule), label in zip(COLORS, ARMS, [x.replace('\n', ' ') for x in LABELS]):
        points = merged[(merged.coordinate == coordinate) & (merged.rule == rule)]
        ax.scatter(points.reserve_lower_clipped_fraction*100, points.mean_validation_value_aud-baseline,
                   color=color, marker="o" if rule == "exact_clip" else "^", s=45, label=label)
    ax.axhline(0, color="#444444", linewidth=1)
    ax.set_xlim(-2, 102)
    ax.set_xlabel("Final reserve forecasts at/below zero on validation origins · %")
    ax.set_ylabel("Validation value minus common initialization · AUD")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:+,.0f}"))
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.set_title("Descriptive diagnostic · each point is a trained candidate/seed")
    save(fig, "clipping_vs_value")

    scale = np.load(OUT / "training_arrays.npz")["scale"]
    chosen = selection["selected_candidate"]
    best = selection["median_validation_value_aud"]
    delta = best-baseline
    text = f"""# Matched SPO+ coordinate and clipping-gradient intervention

## Material Passport

Executed on the previously observed training/validation split. This is an
**exploratory optimization intervention, not a new independent holdout**. No test
period, model family, old numerical source, course result or website was changed.
All 24 prescribed fits and 50 canonical validation trajectories completed.

**Selector outcome:** `{chosen}`, median seed validation value **AUD {best:,.2f}**,
versus common initialization **AUD {baseline:,.2f}** (difference **AUD {delta:+,.2f}**).
The criterion averages none/stress within each seed, then takes the median across
seeds 42/43/44. It never chooses the best seed. The winning value belongs to this
reused validation week; no independent generalization or repaired deployment follows.
The equal weighting of no-activation and synthetic-stress cases is a selector
design choice, not an estimate of a real contingency probability or expected
market profit.

The gain is **{100*delta/baseline:.3f}%** and should not be described as a strong
controller improvement. The physical/exact-clip control at rate .001 already
achieves AUD {summary.loc['physical__exact_clip__lr0.001','median']:,.2f}, gaining
AUD {summary.loc['physical__exact_clip__lr0.001','median']-baseline:,.2f} without
bypassing the mask. The selected STE candidate adds only
AUD {best-summary.loc['physical__exact_clip__lr0.001','median']:.2f} to that median.
At .001, paired STE effects range from AUD
{effects[effects.rate == .001].straight_through_in_physical_aud.min():+,.2f} to
{effects[effects.rate == .001].straight_through_in_physical_aud.max():+,.2f} across
seeds. Thus the masks do not emerge as a demonstrated primary explanation of
the old training failure. All training-scaled seed means are below initialization
in this tested grid; that is not a theorem that scaling is harmful or that a
different effective step-size grid cannot work.

## What is controlled

Cross physical/training-scaled output coordinates with exact clip/straight-through
gradient rules. Every candidate has the same physical linear forecast class,
initial coefficients, solar model and forward clipping. Only the coordinate and
backward estimator change. A straight-through estimator (STE) is a biased
heuristic, **not** an exact SPO+ subgradient through clipping.

All fits use 52 training origins, the same fixed 2/10/18 MWh curriculum, three
epochs and 156 adversary calls. A common 156-context teacher cache is precomputed
once. The paired seed order is identical across cells/rates. Learning rates
.001/.01 and final-epoch-only selection were fixed before new outcomes; no early
stopping or intermediate validation search occurred.

Training-only output scales are **{scale[0]:.8f}** for energy price and
**{scale[1]:.8f}** for reserve price. We use W=W0+s*delta, with delta initially zero.
The same physical anchor and norm clipping precede the coordinate chain rule.
Adam then acts in those coordinates. Physical update sizes can therefore change;
this is preconditioning, not an innocuous rescaling of the objective or prices.

For this implementation, coordinate Adam is equivalent in real arithmetic to
physical-coordinate Adam with channel rates learning_rate*s and epsilon/s. A
multi-step test checks that identity. Thus any scaling gain is an output-wise
step-size effect, not a new surrogate. The derivative intervention applies to
both price channels; the diagnostics show which actually hit bounds. A zero
direct cost derivative does not imply zero updates, since the anchor, Adam
history and shared features can still move a clipped output.

## All results, including unfavorable cells

Units: AUD inventory-adjusted operating value, averaged across the two synthetic
activation conditions for each seed. The min/max columns describe three training
orders on the same market week, not uncertainty over market conditions.

"""
    text += table(["Coordinates", "Derivative", "Rate", "Median", "Min seed", "Max seed", "Median − init"], value_rows)
    text += "\n\n![All validation outcomes](validation_by_seed.png)\n\n"
    effect_rows = []
    for rate in p["learning_rates"]:
        group = effects[effects.rate == rate]
        effect_rows.append([f"{rate:g}", *[f"{group[k].median():+,.2f}" for k in keys]])
    text += """## Paired intervention contrasts

Compute each contrast within the same rate and seed before summarizing. The
interaction is combined minus both single interventions plus the physical/exact
control. A median of sums need not equal the sum of medians; the raw per-seed
`factorial_effects.csv` retains the telescoping identity. The mask intervention
also induces later changes in norm clipping and Adam history; it is not an
isolated instantaneous effect of one suppressed coordinate.

"""
    text += table(["Rate", "STE in physical", "Scaling under exact clip", "Interaction", "Combined − control"], effect_rows)
    text += "\n\n![Factorial effects](factorial_effects.png)\n\n"
    text += """## Clipping, forecast scores and update geometry

"""
    init_diagnostics = json.loads((OUT / "initial_forecast_diagnostics.json").read_text())
    text += f"Common initialization: energy MSE {init_diagnostics['energy_mse']:,.2f}, reserve MSE {init_diagnostics['reserve_mse']:.4f}, reserve lower clipping {100*init_diagnostics['reserve_lower_clipped_fraction']:.2f}%.\n\n"
    diagnostics = []
    for rate in p["learning_rates"]:
        for coordinate, rule in ARMS:
            candidate = f"{coordinate}__{rule}__lr{rate:g}"
            f = forecasts[forecasts.candidate == candidate]
            t = train[train.candidate == candidate]
            diagnostics.append([coordinate, rule, f"{rate:g}", f"{100*f.energy_clipped_fraction.median():.2f}%", f"{100*f.reserve_lower_clipped_fraction.median():.2f}%",
                                f"{f.energy_mse.median():,.2f}", f"{f.reserve_mse.median():.4f}",
                                f"{t.mean_energy_physical_update_norm.median():.5f}", f"{t.mean_reserve_physical_update_norm.median():.5f}"])
    text += table(["Coordinates", "Rule", "Rate", "Energy clip", "Reserve lower clip", "Energy MSE", "Reserve MSE", "Energy update L2", "Reserve update L2"], diagnostics)
    text += """

MSE/clipping diagnostics use complete six-hour validation forecasts at hourly
origins. They are computed after training and are not the selector. Update norms
are mean physical coefficient changes per update, summarized across seeds; they
are not action changes or calibrated task importance. Exact per-update oracle
directions, masks, physical/coordinate gradients, Adam states and epoch coefficients
are retained. Scalar records allow the optimizer to be replayed independently.

![Clipping versus validation value](clipping_vs_value.png)

The scatter is descriptive, not proof that clipping causes the value differences.
Straight-through can retain saturated outputs even when it bypasses the zero
derivative; teacher/adversary agreement can still make oracle directions zero.

## Research contribution and what comes next

Clipping, normalization and STE are established ideas. The
[targeted review](../../docs/research/spo_intervention_review.md) distinguishes
recent portfolio forecast-scale controls, complete-cost normalization and this
matched physical-unit backward intervention. A small numerical example/test
demonstrates why scaling only prices while leaving wear/terminal costs fixed can
change an optimizer's decision. Our experiment does not make that change.

Any validation improvement remains a selected optimization result, not evidence
of broad market superiority. A method that fails here is retained rather than
rescued by unreported rates or epochs. A smooth bounded head would change the
predictor mapping and is a separate future experiment, not silently substituted.
Alternative directional/cost-sensitive losses, decision-relevant moment prediction
and explicit recourse remain research ideas, not implemented stronger methods.
Independent dates/regions must be locked before evaluating a selected method.

## Verification and reproduction

"""
    text += f"""The separate audit reconstructs all **3,744 optimizer updates**, checks
**{verification['oracle_direction_replay_probes']} original-oracle replay probes**, and audits
**100,800 validation intervals**. All **104,700 solver records** (teacher, adversary
and validation) meet the declared relative/absolute tolerances; high-relative-gap
records with absolute certificates: {verification['high_relative_gap_records_with_absolute_certificates']}.
The canonical initialization matches the preserved study's values. Initialization
is reused across seed labels rather than counted as three independent fits.
No test evaluations or best-seed selection occurred.

"""
    text += """“Independent” means a separate optimizer/accounting implementation in this
repository, not external replication. Saved oracle directions are checked at
three steps per fit; remaining update replays validate the optimizer against its
recorded oracle inputs rather than independently resolving every training oracle.
Physical feasibility, synthetic delivery, all cash components, wear, inventory
marking, daily aggregation and fractional daily CVaR are checked for all runs.

```bash
PYTHONPATH=src python scripts/run_spo_intervention.py
PYTHONPATH=src python scripts/verify_spo_intervention.py
PYTHONPATH=src python scripts/report_spo_intervention.py
PYTHONPATH=src pytest -q
```

Prerequisites: original cached `october_fcas_fresh/market.csv` and the preserved
ridge initialization in `reports/spo_optimization/seed_42/checkpoints.npz`.
Source/data/environment drift blocks resume. `run_spec.json`, `execution_lock.json`
and the [protocol](../../docs/spo_intervention_protocol.md) preserve the design.
Assumed reserve acceptance, synthetic activation and the original conditional
physical model remain unchanged. This study establishes neither commercial
profit, actual reserve compliance, calibrated episode-level risk nor emissions
reductions. Previous chronological tests remain preserved and unretuned.
"""
    (OUT / "README.md").write_text(text)
    print(OUT / "README.md")


if __name__ == "__main__":
    main()
