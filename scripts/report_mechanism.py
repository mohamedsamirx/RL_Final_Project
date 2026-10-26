"""Generate the V4 scientific report and vector/PNG evidence figures."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter, MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mechanism"
ORDER = ["A_point", "M_mean", "C_cross_moment", "E_solar_envelope", "S_risk_neutral", "B_scenario"]
NAMES = {k: v for k, v in zip(ORDER, ["A · Point", "M · Ensemble means", "M + cross-moment", "M + solar envelope", "S · Neutral scenarios", "B · Scenarios + CVaR"])}
WINDOWS = ["december_confirmatory", "march_confirmatory"]
COLORS = ["#0072B2", "#888888", "#56B4E9", "#009E73", "#CC79A7", "#E69F00"]


def save(fig, name, folder=OUT):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
                      *["| " + " | ".join(str(x) for x in row) + " |" for row in rows]])


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    cells = pd.read_csv(OUT / "all_cells.csv")
    contrasts = pd.read_csv(OUT / "contrasts.csv")
    reserve = pd.read_csv(OUT / "reserve_effects.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .16,
                         "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42})
    selected = cells[(cells.reserve_mode == "on") & (cells.activation_case == "synthetic_stress")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for ax, window, title in zip(axes, WINDOWS, ["December · 7 days", "March · 14 days"]):
        values = selected[selected.window == window].set_index("method").loc[ORDER].net_value_aud
        ax.barh(np.arange(len(ORDER)), values, color=COLORS)
        ax.set_yticks(np.arange(len(ORDER)), [NAMES[k] for k in ORDER])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.28)
        ax.set_title(title)
        ax.set_xlabel("Inventory-adjusted operating value · AUD")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for y, value in enumerate(values):
            ax.text(value + max(values) * .025, y, f"{value:,.0f}", va="center", fontsize=9)
    fig.suptitle("Identical-bank mechanism cells · enabled reserve / synthetic stress", fontsize=12)
    save(fig, "operating_value")

    terms = ["mean_replacement_aud", "cross_moment_aud", "solar_envelope_aud", "interaction_aud", "cvar_aud"]
    labels = ["Mean forecasts − A", "Cross-moment coefficient", "Solar envelope", "Coefficient × envelope", "CVaR objective"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for ax, window, title in zip(axes, WINDOWS, ["December · 7 days", "March · 14 days"]):
        row = contrasts[(contrasts.window == window) & (contrasts.reserve_mode == "on") & (contrasts.activation_case == "synthetic_stress")].iloc[0]
        values = row[terms].to_numpy(dtype=float)
        ax.barh(np.arange(5), values, color=COLORS[1:])
        ax.axvline(0, color="#222222", linewidth=.8)
        ax.set_yticks(np.arange(5), labels)
        ax.invert_yaxis()
        span = max(abs(values).max(), 1)
        ax.set_xlim(min(0, values.min()) - .3 * span, max(0, values.max()) + .3 * span)
        ax.set_title(f"{title}\nTotal B − A: AUD {row.B_minus_A_aud:,.2f}")
        ax.set_xlabel("Signed realized value difference · AUD")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for y, value in enumerate(values):
            ax.text(value + (.025 * span if value >= 0 else -.025 * span), y, f"{value:+,.0f}",
                    va="center", ha="left" if value >= 0 else "right", fontsize=9)
    fig.suptitle("Descriptive decomposition · observed blocks, not new holdouts", fontsize=12)
    save(fig, "mechanism_contrasts")

    gradients = pd.read_csv(ROOT / "reports/spo_conditioning/summary.csv")
    gradients = gradients[gradients.channel == "reserve_price"].set_index("checkpoint").loc[["init", "lr0.1_epoch1", "lr0.1_epoch12"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    x = np.arange(3)
    axes[0].bar(x, gradients.lower_clipped_fraction * 100, color="#E69F00")
    axes[0].set_ylabel("Raw reserve predictions ≤ 0 · %")
    axes[0].set_ylim(0, 100)
    axes[1].bar(x - .17, gradients.gradient_norm_before_mask, .34, color="#0072B2", label="Before mask")
    axes[1].bar(x + .17, gradients.gradient_norm_after_mask, .34, color="#009E73", label="After mask")
    axes[1].set_ylabel("Mean cost-gradient L2 norm")
    axes[1].set_ylim(0, 4.1)
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xticks(x, ["Init", "Epoch 1", "Epoch 12"])
    fig.suptitle("Training-only diagnostic · fixed origins / states / saved checkpoints", fontsize=11)
    save(fig, "clipping_diagnostic", ROOT / "reports/spo_conditioning")

    value_rows = []
    for method in ORDER:
        value_rows.append([NAMES[method], *[f"{selected[(selected.window == w) & (selected.method == method)].net_value_aud.iloc[0]:,.2f}" for w in WINDOWS]])
    contrast_rows = []
    for window in WINDOWS:
        row = contrasts[(contrasts.window == window) & (contrasts.reserve_mode == "on") & (contrasts.activation_case == "synthetic_stress")].iloc[0]
        contrast_rows.append([window.split("_")[0].title(), *[f"{row[t]:+,.2f}" for t in terms], f"{row.B_minus_A_aud:+,.2f}"])
    reserve_rows = []
    for method in ORDER:
        reserve_rows.append([NAMES[method], *[f"{reserve[(reserve.window == w) & (reserve.method == method) & (reserve.activation_case == 'synthetic_stress')].reserve_effect_aud.iloc[0]:+,.2f}" for w in WINDOWS]])
    text = """# V4 controlled mechanism study

## Material Passport

Mode: executed experiment + descriptive validation. Prepared 25 October 2026
(America/Toronto). The December/March outcomes were already observed when this
protocol was specified. **These are exploratory mechanism runs, not new holdouts.**
No prior scientific result, selected model or course presentation was overwritten.
No customer/product work, audience change or external submission was performed.

The study isolates forecast replacement, the price–solar cross-moment, the solar
connection envelope and CVaR. All new cells share one causal ECC bank per block.
All 24 specified new runs completed; no value-driven stopping or selection occurred.

## Complete controlled design

M uses the three ensemble means, product-of-means curtailment cost and mean-solar
connection bounds. `C_cross_moment` restores only the cross-moment; it is unrelated
to the older `C_joint_spo` controller. E restores only solar extrema. S restores
both and equals the original zero-risk scenario MILP. B is the preserved CVaR
reference on the identical generated paths; A is the preserved point reference.

The original planner uses a common open-loop schedule, not scenario-dependent
future recourse. At zero risk, expected linear coefficients and solar extrema
are sufficient; temporal scenario dependence matters only if it changes those
quantities, or through the positive-risk objective. See the
[derivation](../../docs/paper/method_decomposition.md).

A collapsed deterministic CVaR cell has the same argmax as M, so it reuses M's
canonical policy rather than inflating the number of independent runs. Actual
solver ties may differ; identical optimizer sets do not imply a unique action.

## Inventory-adjusted value, reserve enabled / synthetic stress

AUD gross operating cash less modeled wear, plus terminal inventory change at a
common training-median mark within each block. Neither annual profit nor realized
reserve acceptance is established. Period lengths differ; compare within blocks.

"""
    text += markdown_table(["Controller / cell", "December · 7 days", "March · 14 days"], value_rows)
    text += "\n\n![Operating value](operating_value.png)\n\n"
    text += """## Where B minus A comes from

The terms below telescope exactly to B−A. They compare distinct closed-loop
trajectories. The cross-moment and envelope are mathematical controller
interventions, not causal effects of real market information access. Forecast
replacement changes all three forecast signals and is not energy-price centering
alone. The interaction is reported rather than assigned to whichever term helps.

"""
    text += markdown_table(["Block", "Means − A", "Cross-moment", "Envelope", "Interaction", "CVaR", "B − A"], contrast_rows)
    text += "\n\n![Mechanism contrasts](mechanism_contrasts.png)\n\n"
    text += """**The ensemble-mean replacement accounts for most of the A/B value gap in
both enabled/stress blocks.** The cross-moment coefficient has a small signed
effect here; the solar envelope has a larger positive effect, especially in
March. CVaR lowers total value versus S in both blocks, but that does not settle
the risk tradeoff.

"""
    risk_table = pd.read_csv(OUT / "risk_tradeoff.csv")
    risk_rows = []
    for window in WINDOWS:
        row = risk_table[(risk_table.window == window) & (risk_table.reserve_mode == "on") & (risk_table.activation_case == "synthetic_stress")].iloc[0]
        risk_rows.append([window.split("_")[0].title(), f"{row.value_change_aud:+,.2f}",
                          f"{row.worst_daily_incremental_change_aud:+,.2f}", f"{row.daily_cvar_loss_change_aud:+,.2f}"])
    text += markdown_table(["B − S", "Total value", "Worst daily incremental value", "Daily CVaR loss"], risk_rows)
    text += """

Under enabled/stress, CVaR increases the observed worst daily incremental value
and reduces empirical daily CVaR loss in both blocks while giving up some total
value. Loss reductions are favorable, even when the loss is already negative.
These are only 7 and 14 daily observations and a different horizon from the
planning risk objective; they do not establish calibrated tail protection or
significance. A remains better on both total value and downside in December.

"""
    text += """The full `contrasts.csv` retains off/none and enabled/none conditions as well
as stress. No term's sign is assumed to generalize. Removing CVaR changes a
planning objective; a positive realized contribution would not establish risk
protection, and a negative contribution would not invalidate risk aversion.

## Matched reserve effects under synthetic stress

Enabled minus the same controller's disabled-reserve value, AUD. Capacity cash is
only one component of each realized result.

"""
    text += markdown_table(["Controller / cell", "December", "March"], reserve_rows)
    text += """

## Audit and reproducibility

"""
    text += f"""Independent checks pass **{verification['new_runs']} new runs / {verification['new_intervals']:,}
intervals**, with {verification['original_solver_records']:,} original solver records,
{verification['relative_gap_flags_with_absolute_certificates']} high-relative-gap records checked against absolute certificates,
and 6,048 reconstructed mature-residual trace rows. Twelve A/B reference cells are
reused explicitly, not counted as new executions. There are 48 actual-origin/SOC
comparisons against the original neutral solver; maximum objective-value
difference is AUD {verification['max_equivalence_difference_aud']:.9g}. Comparisons use the
declared solver tolerances and do not require equal actions at multiple optima.

"""
    text += """Every new trajectory is independently reconstructed for SOC, reserve delivery,
connection limits, cash, activation, wear, inventory marking and daily aggregation.
The source hashes, shared forecast-bank hashes and prior reference artifacts are
unchanged. The cached banks are generated under `data/mechanism/` (ignored); the
manifest records their bytes and array hashes. Raw archives remain governed by
the prior data audit.

An initial launch with BLAS limited to two threads failed the exact ridge-weight
check before any controller outcome was produced (maximum coefficient difference
about 2.6e-14). The original environment was restored without loosening that
equality test. `initial_thread_mismatch.log` retains the failure. No scientific
date, parameter or intervention was changed in response.

```bash
PYTHONPATH=src python scripts/run_mechanism.py
PYTHONPATH=src python scripts/verify_mechanism.py
PYTHONPATH=src python scripts/diagnose_spo_conditioning.py
PYTHONPATH=src python scripts/report_mechanism.py
PYTHONPATH=src pytest -q
```

The runner resumes complete cases only when its frozen source/data/environment
specification matches. Requires the original cached December/March market data;
use `scripts/download_confirmatory.py` if absent. The separate training diagnostic
uses the existing October-window checkpoints/input, not these test labels.

## What this does not establish

Synthetic activation and assumed enabled capacity remain conditional. These
ordinary-price blocks do not test new extreme spikes. Shared-plan scenario MPC
is not a two-stage recourse policy; rolling six-hour CVaR is not automatically
episode CVaR or nested conditional risk. Numerical representations and near-optimal
ties are bounded by solver audits, not assumed perfectly unique. No interval-wise
independence, significance, universal superiority or actual market profit is claimed.

The [SPO+ conditioning report](../spo_conditioning/README.md) identifies masking
at saved checkpoints without claiming a causal repair. The
[targeted primary-source review](../../docs/research/v4_mechanism_review.md),
[paper outline](../../docs/paper/outline.md), [methods note](../../docs/paper/method_decomposition.md)
and [defense notes](../../docs/defense_notes.md) connect the experiments to a
bounded paper contribution. A decision-relevant-moment learning method is proposed,
not claimed implemented or better. Confirmation requires independent dates and
a stronger explicitly specified information/recourse baseline.
"""
    (OUT / "README.md").write_text(text)
    print(OUT / "README.md")


if __name__ == "__main__":
    main()
