"""Render the V18 validation report and figures from saved result CSVs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v18_validation"

METHOD_LABELS = {
    "bellman_only": "A: Bellman only",
    "decision_only": "B: Decision only",
    "combined": "C: Combined",
}
COLORS = {
    "A: Bellman only": "#0072B2",
    "B: Decision only": "#D55E00",
    "C: Combined": "#009E73",
    "Initial critic (matched)": "#999999",
    "V18 factorial D1_C1_B0": "#CC79A7",
    "V18 factorial D1_C0_B0": "#E69F00",
}


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.15,
            "grid.linestyle": ":",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "figure.dpi": 120,
        }
    )


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_initialization():
    path = OUT / "initialization/training_deltas.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    combined = (
        frame.groupby(["method", "seed"])["delta_incremental_aud"].sum().reset_index()
    )
    combined["label"] = combined.method.map(METHOD_LABELS)
    fig, ax = plt.subplots(figsize=(6.2, 3.2), constrained_layout=True)
    labels = [METHOD_LABELS[m] for m in ["bellman_only", "decision_only", "combined"]]
    for i, label in enumerate(labels):
        values = combined[combined.label == label].delta_incremental_aud.to_numpy()
        ax.bar(i, values.mean(), color=COLORS[label], alpha=0.85, width=0.6)
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(
            np.full(len(values), i) + jitter,
            values,
            color="#222222",
            s=18,
            zorder=3,
        )
        ax.errorbar(
            i,
            values.mean(),
            yerr=values.std(ddof=1),
            color="#222222",
            capsize=3,
            linewidth=1,
        )
    ax.axhline(0, color="#444444", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Training delta, Dec+Jul incremental (AUD)")
    ax.set_title("Improvement over identical initialization (5 seeds)", fontsize=9)
    save(fig, "fig_initialization_deltas")


def fig_factorial():
    cells_path = OUT / "factorial/factorial_cell_means.csv"
    summary_path = OUT / "factorial/factorial_summary.json"
    if not cells_path.exists() or not summary_path.exists():
        return
    cells = pd.read_csv(cells_path)
    summary = json.loads(summary_path.read_text())
    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    order = cells.sort_values("mean_combined_incremental_aud")
    ax.barh(
        order.cell,
        order.mean_combined_incremental_aud - 40000,
        xerr=order.std_combined_incremental_aud,
        color="#4C72B0",
        alpha=0.85,
        capsize=3,
    )
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_xlabel("Combined incremental value above 40,000 AUD")
    ax.set_title("2x2x2 factorial cell means (Dec+Jul, 5 seeds)", fontsize=9)
    save(fig, "fig_factorial_cells")

    effects = summary["effects"]
    rows = [
        ("Decision gradient", effects["decision_main"]),
        ("Co-state cap (D=1)", effects["cap_main_at_D1"]),
        ("Detached backbone (D=1)", effects["backbone_main_at_D1"]),
        ("Detached backbone (D=0)", effects["backbone_at_D0"]),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), constrained_layout=True)
    for i, (label, effect) in enumerate(rows):
        mean = effect["mean"]
        low, high = effect["ci95_low"], effect["ci95_high"]
        ax.errorbar(
            mean,
            i,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            color="#0072B2",
            capsize=4,
            markersize=5,
        )
    ax.axvline(0, color="#444444", linewidth=0.9, linestyle="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Paired effect on combined incremental value (AUD)")
    ax.set_title("Factorial main effects with 95% paired-seed intervals", fontsize=9)
    save(fig, "fig_factorial_effects")


def fig_factorial_grad_norms():
    path = OUT / "factorial/factorial_training_curves.csv"
    if not path.exists():
        return
    curves = pd.read_csv(path)
    pivot = curves.groupby(["cell", "epoch"]).grad_norm.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    for cell in pivot.columns:
        ax.plot(pivot.index, pivot[cell], label=cell, linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean gradient norm (log scale)")
    ax.set_title("Factorial training gradient norms", fontsize=9)
    ax.legend(frameon=False, ncol=2, fontsize=6)
    save(fig, "fig_factorial_grad_norms")


def fig_gradients():
    summary_path = OUT / "gradient_diagnostics/gradient_diagnostics_summary.json"
    samples_path = OUT / "gradient_diagnostics/gradient_diagnostics.csv"
    if not summary_path.exists() or not samples_path.exists():
        return
    summary = json.loads(summary_path.read_text())
    samples = pd.read_csv(samples_path)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), constrained_layout=True)
    ax = axes[0]
    names = ["Legacy\nactive cuts", "dq/da\nnonzero", "dq/db\nnonzero", "Realized\nbid VJP", "z VJP"]
    values = [
        summary["legacy_active_cut_fraction"]["mean"] * 100,
        summary["dq_da"]["samples_with_any_nonzero"] * 100,
        summary["dq_db"]["samples_with_any_nonzero"] * 100,
        (1.0 - summary["layer_vjp"]["qd"]["zero_fraction"]) * 100,
        (1.0 - summary["layer_vjp"]["z"]["zero_fraction"]) * 100,
    ]
    colors = ["#999999", "#0072B2", "#56B4E9", "#D55E00", "#009E73"]
    ax.bar(names, values, color=colors, alpha=0.85)
    ax.set_ylabel("Percent of sampled states")
    ax.set_title("(a) Active cuts vs actual gradient coupling", fontsize=9)
    ax.tick_params(axis="x", labelsize=7)

    ax = axes[1]
    ax.hist(samples.rank_deficiency, bins=range(0, int(samples.rank_deficiency.max()) + 3), color="#CC79A7", alpha=0.85)
    ax.set_xlabel("Active-set rank deficiency")
    ax.set_ylabel("Samples")
    ax.set_title("(b) KKT degeneracy across training states", fontsize=9)
    save(fig, "fig_gradient_diagnostics")


def fig_six_regime():
    path = OUT / "six_regime/v17_six_regime.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    methods = [
        "bellman_only",
        "decision_only",
        "combined",
        "V18 factorial D1_C1_B0",
        "V18 factorial D1_C0_B0",
    ]
    labels = ["V17 A", "V17 B", "V17 C", "V18 cap on", "V18 cap off"]
    regimes = ["dec_2025", "jul_2025", "oct_2026", "aug_2026", "mar_2026", "nov_2025"]
    regime_labels = ["Dec\n2025", "Jul\n2025", "Oct\n2026", "Aug\n2026", "Mar\n2026", "Nov\n2025"]
    fig, ax = plt.subplots(figsize=(8.8, 3.2), constrained_layout=True)
    width = 0.16
    x = np.arange(len(regimes))
    for j, (method, label) in enumerate(zip(methods, labels)):
        sub = frame[frame.method == method]
        means = [sub[sub.regime == r].incremental_battery_aud.mean() for r in regimes]
        stds = [sub[sub.regime == r].incremental_battery_aud.std(ddof=1) for r in regimes]
        ax.bar(x + (j - 2) * width, means, width, yerr=stds, capsize=2, label=label, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(regime_labels)
    ax.set_ylabel("Incremental battery value (AUD)")
    ax.legend(frameon=False, ncol=2, fontsize=7)
    ax.set_title("Six-regime robustness (mean ± std over 5 seeds)", fontsize=9)
    save(fig, "fig_six_regime")


def fig_fresh():
    path = OUT / "fresh_holdout/fresh_holdout.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    order = [
        "Initial critic (matched)",
        "V17 Method A: Bellman Regression Only",
        "V17 Method B: Decision Loss Only",
        "V17 Method C: Combined Grounded Loss",
        "V18 factorial D1_C1_B0",
        "V18 factorial D1_C0_B0",
        "Calibrated SOC Heuristic",
    ]
    labels = ["Initial", "V17 A", "V17 B", "V17 C", "V18 cap on", "V18 cap off", "Heuristic"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2), constrained_layout=True)
    means = []
    stds = []
    for method in order:
        sub = frame[frame.method == method].incremental_battery_aud
        means.append(sub.mean())
        stds.append(sub.std(ddof=1) if len(sub) > 1 else 0.0)
    ax.bar(labels, means, yerr=stds, capsize=3, color=["#999999", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"], alpha=0.85)
    ax.set_ylabel("Incremental battery value (AUD)")
    ax.set_title("Untouched November 2026 window (Nov 2-6, 1,440 intervals)", fontsize=9)
    ax.tick_params(axis="x", rotation=15)
    save(fig, "fig_fresh_holdout")


def write_readme():
    init = json.loads((OUT / "initialization/initialization_summary.json").read_text())
    factorial = json.loads((OUT / "factorial/factorial_summary.json").read_text())
    grad = json.loads((OUT / "gradient_diagnostics/gradient_diagnostics_summary.json").read_text())
    six = (
        json.loads((OUT / "six_regime/v17_six_regime_summary.json").read_text())
        if (OUT / "six_regime/v17_six_regime_summary.json").exists()
        else None
    )
    fresh = (
        json.loads((OUT / "fresh_holdout/fresh_holdout_summary.json").read_text())
        if (OUT / "fresh_holdout/fresh_holdout_summary.json").exists()
        else None
    )
    spec = json.loads((OUT / "fresh_window_spec.json").read_text())
    reproduction = json.loads((OUT / "v17_reproduction.json").read_text())

    def fmt(value):
        return f"{value:,.2f}"

    init_rows = "\n".join(
        f"| {METHOD_LABELS[mode]} | {fmt(entry['mean_delta_incremental_aud'])} | "
        f"{fmt(entry['std_delta_incremental_aud'])} | {entry['positive_seeds']}/5 |"
        for mode, entry in init["methods"].items()
    )
    fact_rows = "\n".join(
        f"| {cell['cell']} | {fmt(cell['mean_combined_incremental_aud'])} | "
        f"{fmt(cell['std_combined_incremental_aud'])} |"
        for cell in sorted(
            factorial["cell_means"], key=lambda x: -x["mean_combined_incremental_aud"]
        )
    )
    effects = factorial["effects"]
    effect_rows = "\n".join(
        f"| {label} | {fmt(e['mean'])} | [{fmt(e['ci95_low'])}, {fmt(e['ci95_high'])}] | {e['positive_seeds']}/5 |"
        for label, e in [
            ("Decision gradient", effects["decision_main"]),
            ("Co-state cap (D=1)", effects["cap_main_at_D1"]),
            ("Detached backbone (D=1)", effects["backbone_main_at_D1"]),
            ("Detached backbone (D=0)", effects["backbone_at_D0"]),
        ]
    )
    six_section = ""
    if six is not None:
        totals_path = OUT / "six_regime/v17_six_regime_totals.csv"
        totals = pd.read_csv(totals_path)
        six_labels = {
            "bellman_only": "V17 A: Bellman only",
            "decision_only": "V17 B: Decision only",
            "combined": "V17 C: Combined",
            "V18 factorial D1_C1_B0": "V18 cap on (D1_C1_B0)",
            "V18 factorial D1_C0_B0": "V18 cap off (D1_C0_B0)",
        }
        lines = []
        grouped = sorted(
            totals.groupby("method"),
            key=lambda item: -item[1].six_regime_incremental_aud.mean(),
        )
        for method, group in grouped:
            lines.append(
                f"| {six_labels.get(method, method)} | {fmt(group.six_regime_incremental_aud.mean())} | "
                f"{fmt(group.six_regime_incremental_aud.std(ddof=1))} | {fmt(group.six_regime_cycles.mean())} |"
            )
        contrast_labels = {
            "combined_minus_bellman_only": "V17 C - A",
            "combined_minus_decision_only": "V17 C - B",
            "decision_only_minus_bellman_only": "V17 B - A",
            "V18 factorial D1_C1_B0_minus_V18 factorial D1_C0_B0": "V18 cap on - cap off",
        }
        contrasts = "\n".join(
            f"| {contrast_labels.get(name, name)} | {fmt(value['mean'])} | [{fmt(value['ci95_low'])}, {fmt(value['ci95_high'])}] | {value['positive_seeds']}/5 |"
            for name, value in six["paired_contrasts"].items()
        )
        six_section = f"""
## Six-regime robustness

| Method | Six-regime incremental (AUD) | Std | Cycles |
|---|---:|---:|---:|
{chr(10).join(lines)}

Paired seed contrasts:

| Contrast | Mean (AUD) | 95% CI | Positive seeds |
|---|---:|---:|---:|
{contrasts}

The six regimes are the V14 development set. They are useful for robustness but
are not untouched holdouts. The C$-$A advantage is **not robust** once the four
additional regimes are included: +1,411 AUD (4/5 seeds) with a 95% interval
that spans zero. The December and July weeks carry most of the two-week
advantage. The cap contrast remains positive (+728 AUD, 4/5 seeds) but is also
not statistically significant.
"""

    fresh_section = ""
    if fresh is not None:
        lines = []
        for method, entry in fresh["methods"].items():
            lines.append(
                f"| {method} | {fmt(entry['mean_incremental_aud'])} | "
                f"{fmt(entry['std_incremental_aud'])} | {fmt(entry['mean_cycles'])} |"
            )
        fresh_labels = {
            "factorial_cap_minus_nocap": "V18 cap on - cap off",
            "V17_C_minus_A": "V17 C - A",
            "V17_C_minus_B": "V17 C - B",
            "V17_C_minus_initial": "V17 C - initial",
        }
        contrasts = "\n".join(
            f"| {fresh_labels.get(name, name)} | {fmt(value['mean'])} | [{fmt(value['ci95_low'])}, {fmt(value['ci95_high'])}] | {value['positive_seeds']}/5 |"
            for name, value in fresh["contrasts"].items()
        )
        fresh_section = f"""
## Untouched November 2026 window

The window and protocol were frozen in `fresh_window_spec.json` before any V18
model was evaluated. November 1 is warm-up/terminal-mark data; November 2-6 is
scored. SHA256: `{spec['market_sha256']}`.

The fresh window is **calm**, not a spike stress test: mean RRP 92.60 AUD/MWh,
maximum 206.79, minimum -23.50, and 3.0% negative intervals. This matters for
interpretation because the V17 development advantage was concentrated in the
December 2025 extreme-spike week.

| Method | Incremental (AUD) | Std | Cycles |
|---|---:|---:|---:|
{chr(10).join(lines)}

Paired seed contrasts:

| Contrast | Mean (AUD) | 95% CI | Positive seeds |
|---|---:|---:|---:|
{contrasts}

All three V17 methods improve over their identical initialization on 5/5 fresh
seeds: A +679.95 AUD, B +731.50 AUD, C +690.00 AUD. The method ranking does not
transfer: C$-$A is +10.05 AUD (2/5) and C$-$B is -41.51 AUD (2/5). The cap
contrast is +151.05 AUD (4/5) with an interval spanning zero. The deterministic
SOC heuristic is competitive (2,629.50 AUD) in this calm window. The honest
conclusion is that **training adds value, but the December/July advantage of
Method C does not replicate on the fresh calm window.** This is exactly the
evaluation-reuse risk the V18 audit raised.
"""

    readme = f"""# V18 numerical correctness, causal isolation, and fresh evaluation

**Predecessor:** V17 at commit `644faa4`. No V17 checkpoint, benchmark CSV, or
reported number is overwritten.

## What V18 changed

1. **Removed the LP-as-gradient path.** The forward layer now solves one
   regularized QP with Clarabel by default. The SciPy path uses an LP only as a
   warm start. A point is accepted only after full primal, dual, stationarity
   and complementarity KKT certification to $10^{{-6}}$. If certification
   fails, the layer raises `QPKKTCertificationError` or explicitly records a
   zero-gradient sample; it never silently substitutes an LP solution.
2. **Expanded independent validation from 2 to 38 cases.** The matrix covers
   interior discharge, binding power, binding energy, negative-price charging,
   binding charge capacity, bidirectional flow, slice limits, many scenarios,
   and a degenerate case. Primal solutions agree with independent
   CVXPY/Clarabel solves to $2\\times10^{{-5}}$; implicit gradients agree with
   central finite differences to $2\\times10^{{-4}}$. The draft's earlier
   $10^{{-7}}$ claim is withdrawn.
3. **Separated activation from gradient coupling.** The legacy 20% active-cut
   fraction is $1/K$ by construction. V18 measures
   $\\|\\partial q^*/\\partial(a,b)\\|$ directly.
4. **Matched initialization.** The exact initial critic for each training seed
   is saved and evaluated on the same regimes as the trained checkpoint.
5. **Controlled 2x2x2 factorial.** Decision gradient, co-state cap, and detached
   backbone are toggled independently with a fixed TD target.
6. **Fresh holdout.** A genuinely untouched November 2026 window was acquired
   and frozen before any V18 model result.

## V17 reproduction and corrected-layer retrain

| Run | Max weight delta vs V17 checkpoint | Solver | KKT failures | Elapsed |
|---|---:|---|---:|---:|
| Frozen V17 layer (pre-V18) | {reproduction['historical_frozen_layer']['max_abs_weight_delta_vs_v17_checkpoint']:.1e} | SLSQP status 0 (480/480) | 0 | {reproduction['historical_frozen_layer']['elapsed_s']:.1f}s |
| Corrected V18 layer | {reproduction['corrected_v18_layer']['max_abs_weight_delta_vs_v17_checkpoint']:.4f} | Clarabel | {reproduction['corrected_v18_layer']['kkt_failures']} | {reproduction['corrected_v18_layer']['elapsed_s']:.1f}s |

The frozen V17 training path is deterministic and bit-exact reproducible. The
certified layer changes the 30-epoch trajectory only slightly and trains about
three times faster.

## Initialization-matched training deltas (Dec + Jul incremental)

| Method | Mean delta (AUD) | Std | Positive seeds |
|---|---:|---:|---:|
{init_rows}

The matched initial critics average
{fmt(-init['initialization_noise']['mean_matched_minus_random_aud'])} AUD less
than the old mismatched random critics over six regimes. The old random
baseline was therefore slightly optimistic; using it understates the training
gain.

![Initialization deltas](fig_initialization_deltas.png)

## Gradient diagnostics

| Quantity | Result |
|---|---:|
| Legacy active-cut fraction | {grad['legacy_active_cut_fraction']['mean']*100:.1f}% (1/K) |
| States with any nonzero $\\partial q^*/\\partial a$ | {grad['dq_da']['samples_with_any_nonzero']*100:.1f}% |
| States with any nonzero realized-bid VJP | {(1-grad['layer_vjp']['qd']['zero_fraction'])*100:.1f}% |
| States with nonzero continuation-value $z$ VJP | {(1-grad['layer_vjp']['z']['zero_fraction'])*100:.1f}% |
| Rank-deficient active sets | {grad['kkt_degeneracy']['fraction_rank_deficient']*100:.1f}% |
| Mean rank deficiency | {grad['kkt_degeneracy']['mean_rank_deficiency']:.1f} |

The active-cut fraction is exactly $1/K$ and is not evidence about the bids.
The realized-bid VJP is zero on the sampled states while the continuation-value
VJP is not, so sparse decision gradients arise from bid insensitivity and
market clearing, not from a general absence of crease crossings. At
rank-deficient states the backward returns the minimum-norm generalized VJP;
the forward KKT residuals are certified but the derivative is not unique.

![Gradient diagnostics](fig_gradient_diagnostics.png)

## 2x2x2 factorial

| Cell | Mean combined incremental (AUD) | Std |
|---|---:|---:|
{fact_rows}

| Main effect | Mean (AUD) | 95% CI | Positive seeds |
|---|---:|---:|---:|
{effect_rows}

No single mechanism is statistically distinguishable on the two development
weeks with five seeds. The co-state cap has the most consistent positive point
estimate (5/5 seeds), but its interval includes zero. The detached backbone is
negative under the decision gradient (0/5 seeds), contrary to the V17
three-way attribution. The D=off cap-on and cap-off cells are bit-identical,
confirming that the cap only affects the decision gradient.

![Factorial cells](fig_factorial_cells.png)

![Factorial effects](fig_factorial_effects.png)

![Factorial gradient norms](fig_factorial_grad_norms.png)

The factorial is an internally controlled experiment: its absolute revenue
levels are lower than V17 because the scalar TD target is fixed to the full
target-critic continuation in every cell. The causal effects are the
between-cell differences, not the absolute levels.
{six_section}
{fresh_section}
## What is supported

- The forward QP is certified and the LP-as-gradient path is gone.
- The implicit gradient matches an independent solver on a diverse
  nondegenerate matrix.
- All three V17 methods improve over identical initialization on 5/5 seeds on
  the two development weeks and on 5/5 seeds on the fresh window.
- The 20% active-cut figure is an artifact; the crease-crossing explanation is
  not general.
- The training-state KKT system is frequently degenerate; the VJP is a
  minimum-norm generalized derivative.
- The co-state cap is a custom surrogate, not an exact Bellman gradient.

## What is not established

- That the cap improves generalization: its fresh point estimate is +151 AUD
  (4/5 seeds) but the interval includes zero.
- That Method C reliably beats Method B.
- That the minimum-norm VJP is the unique derivative of the degenerate QP.
- That any method generalizes to all unseen market regimes.

## Conclusion

V18 separates three questions that V17 had conflated. **Numerically**, the
forward QP is now certified and the LP-as-gradient path is gone; the implicit
gradient matches an independent solver on a diverse nondegenerate matrix, but
degenerate training states make the VJP a minimum-norm generalized derivative
rather than a unique one. **Causally**, no single mechanism is statistically
significant on two development weeks with five seeds: the cap is the most
consistent positive factor (5/5 at B=1, 4/5 at B=0), while the detached
backbone is negative under the decision gradient. **Empirically**, training
improves over identical initialization on every seed and every tested window,
but the Method C advantage over Method A does not survive the four additional
regimes or the fresh calm window. The defensible claim is therefore narrower
than V17's: the learned critic is useful, the cap is a plausible but unproven
surrogate, and the extreme-spike development advantage is not a general
superiority result.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/download_v18_fresh.py
PYTHONPATH=src:scripts python scripts/v18_diagnose_v17_pipeline.py
PYTHONPATH=src:scripts python scripts/v18_initialization_baselines.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_gradient_diagnostics.py --samples 48
PYTHONPATH=src:scripts python scripts/v18_factorial_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_six_regime.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_fresh_holdout.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v18.py
PYTHONPATH=src:scripts python -m pytest -q
```
"""
    (OUT / "README.md").write_text(readme)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    fig_initialization()
    fig_factorial()
    fig_factorial_grad_norms()
    fig_gradients()
    fig_six_regime()
    fig_fresh()
    write_readme()
    print(json.dumps(dict(report=str(OUT / "README.md")), indent=2))


if __name__ == "__main__":
    main()
