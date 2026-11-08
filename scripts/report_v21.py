"""Render the V21 guarantee, attribution, and fair-selector report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ATTR = ROOT / "reports/v21_attribution"
SEL = ROOT / "reports/v21_selector"

CONTROLLERS = [
    "fixed_threshold_R0",
    "fixed_threshold_R6",
    "heuristic_value_R0",
    "heuristic_value_R6",
    "learned_critic_R0",
    "learned_critic_R6",
]
LABELS = {
    "fixed_threshold_R0": "Fixed threshold, R=0",
    "fixed_threshold_R6": "Fixed threshold, R=6",
    "heuristic_value_R0": "Hand value + LP, R=0",
    "heuristic_value_R6": "Hand value + LP, R=6",
    "learned_critic_R0": "Learned critic, R=0",
    "learned_critic_R6": "Learned critic, R=6",
}
COLORS = {
    "fixed_threshold_R0": "#999999",
    "fixed_threshold_R6": "#D55E00",
    "heuristic_value_R0": "#56B4E9",
    "heuristic_value_R6": "#0072B2",
    "learned_critic_R0": "#CC79A7",
    "learned_critic_R6": "#009E73",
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
    fig.savefig(ATTR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(ATTR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt(x):
    return f"{x:,.1f}"


def fmt_labels(counts):
    return ", ".join(
        f"R={int(float(level))}: {count:,}"
        for level, count in sorted(counts.items(), key=lambda item: float(item[0]))
    )


def fig_attribution(summary):
    sub = summary.set_index("controller").loc[CONTROLLERS]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), constrained_layout=True)
    x = np.arange(len(sub))
    axes[0].bar(x, sub.stress_gain_oct_jun, color=[COLORS[c] for c in sub.index], alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([LABELS[c] for c in sub.index], rotation=30, fontsize=7)
    axes[0].set_ylabel("Stress total, Oct+Jun (AUD)")
    axes[0].set_title("(a) Stress revenue", fontsize=9)
    axes[1].bar(x - 0.2, sub.calm_total_dec_jul_nov, 0.4, label="Calm total (Dec+Jul+Nov)", color="#0072B2")
    axes[1].bar(x + 0.2, sub.five_window_mean, 0.4, label="Five-window mean", color="#D55E00")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([LABELS[c] for c in sub.index], rotation=30, fontsize=7)
    axes[1].set_ylabel("AUD")
    axes[1].set_title("(b) Calm and aggregate", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "fig_v21_attribution")


def fig_risk_return(summary):
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for row in summary.itertuples(index=False):
        ax.scatter(
            row.calm_total_dec_jul_nov,
            row.stress_gain_oct_jun,
            color=COLORS.get(row.controller, "#333333"),
            s=55,
            zorder=3,
        )
        ax.annotate(
            LABELS.get(row.controller, row.controller),
            (row.calm_total_dec_jul_nov, row.stress_gain_oct_jun),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("Calm revenue, Dec+Jul+Nov (AUD)")
    ax.set_ylabel("Stress total, Oct+Jun (AUD)")
    ax.set_title("Learning vs optimization: stress and calm trade-off", fontsize=9)
    save(fig, "fig_v21_risk_return")


def fig_selector_labels():
    v20 = json.loads((ROOT / "reports/v20_adaptive_reserve/selector_training.json").read_text())
    v21 = json.loads((SEL / "selector_onestep_training.json").read_text())
    levels = ["0.0", "2.0", "4.0", "6.0", "8.0"]
    fig, ax = plt.subplots(figsize=(6.8, 3.2), constrained_layout=True)
    x = np.arange(len(levels))
    ax.bar(x - 0.2, [v20["label_counts"].get(k, 0) for k in levels], 0.4, label="V20 36-step differentiable QP labels", color="#CC79A7")
    ax.bar(x + 0.2, [v21["label_counts"].get(k, 0) for k in levels], 0.4, label="V21 one-step scenario-LP labels", color="#0072B2")
    ax.set_xticks(x)
    ax.set_xticklabels([f"R={k.split('.')[0]}" for k in levels])
    ax.set_ylabel("Training labels")
    ax.set_title("Reserve-label distribution: the credit-assignment problem", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v21_selector_labels")


def main():
    style()
    summary = pd.read_csv(ATTR / "v21_summary.csv")
    contrasts = pd.read_csv(ATTR / "v21_contrasts.csv")
    v20_selector = json.loads((ROOT / "reports/v20_adaptive_reserve/selector_training.json").read_text())
    v21_selector = json.loads((SEL / "selector_onestep_training.json").read_text())
    v21_mlp = json.loads((SEL / "v21_mlp_onestep_summary.json").read_text())
    v21_windows = {item["window"]: item for item in v21_mlp["per_window"]}

    fig_attribution(summary)
    fig_risk_return(summary)
    fig_selector_labels()

    rows = []
    for controller in CONTROLLERS:
        entry = summary[summary.controller == controller].iloc[0]
        rows.append(
            f"| {LABELS[controller]} | {fmt(entry.oct_incremental)} | {entry.oct_battery_capture*100:.1f}% | "
            f"{fmt(entry.jun_incremental)} | {entry.jun_battery_capture*100:.1f}% | "
            f"{fmt(entry.stress_gain_oct_jun)} | {fmt(entry.calm_total_dec_jul_nov)} | "
            f"{fmt(entry.five_window_mean)} | {fmt(entry.worst_window)} |"
        )
    contrast_rows = []
    for item in contrasts.itertuples(index=False):
        if item.metric != "incremental_battery_aud":
            continue
        contrast_rows.append(
            f"| {LABELS.get(item.controller_a, item.controller_a)} - {LABELS.get(item.controller_b, item.controller_b)} | "
            f"{item.window} | {fmt(item.mean)} | [{fmt(item.ci95_low)}, {fmt(item.ci95_high)}] | {item.positive_seeds}/5 |"
        )
    sweep_path = ROOT / "reports/v21_reserve_sweep/v21_learning_premium.csv"
    tuned_note = ""
    tuned_path = ROOT / "reports/v22_pcis/hand_value_tuning_summary.json"
    if tuned_path.exists():
        tuned_note = (
            "**Tuned non-neural baseline.** V22 later tuned the hand value on "
            "March/August/November 2025, outside these five windows. The tuned "
            "hand value at R=6 earns 154,011 stress / 37,619 calm / 38,326 mean / "
            "1,558 worst, versus 151,325 / 37,911 / 37,847 / 1,701 for the learned "
            "critic. The learned-critic premium over the default 35/85 hand cuts is "
            "therefore **not robust to tuning the non-neural baseline**; the V21 "
            "+3,695 stress / +758 mean comparison is relative to the default hand "
            "value. See `reports/v22_pcis/README.md`."
        )
    sweep_note = ""
    if sweep_path.exists():
        sweep = pd.read_csv(sweep_path)
        sweep0 = sweep[sweep.reserve_mwh == 0.0].iloc[0]
        sweep8 = sweep[sweep.reserve_mwh == 8.0].iloc[0]
        sweep_note = (
            "**Reserve-level robustness.** Repeating the hand-versus-learned "
            "comparison at R=2, R=4 and R=8 shows the stress premium falling "
            f"monotonically from +{sweep0.premium_stress:,.0f} AUD at R=0 to "
            f"+{sweep8.premium_stress:,.0f} AUD at R=8. The calm premium rises "
            f"from {sweep0.premium_calm:,.0f} to +{sweep8.premium_calm:,.0f} AUD "
            f"(5/5 seeds; 95% CI {sweep8.ci_low_calm:,.0f} to "
            f"{sweep8.ci_high_calm:,.0f}). This is consistent with the reserve "
            "substituting for learned inventory protection. Full sweep: "
            "`reports/v21_reserve_sweep/README.md`."
        )
    learned_hand = contrasts[
        (contrasts.controller_a == "learned_critic_R6")
        & (contrasts.controller_b == "heuristic_value_R6")
    ].set_index("window")
    lh_oct = learned_hand.loc["oct_stress_2026"]
    lh_jun = learned_hand.loc["jun_stress_2025"]
    lh_dec = learned_hand.loc["dec_2025"]
    paired_note = (
        "Paired by seed, learned R=6 beats hand-value R=6 by "
        f"{fmt(lh_oct['mean'])} AUD in October "
        f"(95% CI {fmt(lh_oct['ci95_low'])} to {fmt(lh_oct['ci95_high'])}; "
        f"{int(lh_oct['positive_seeds'])}/5 seeds) and "
        f"{fmt(lh_jun['mean'])} AUD in June "
        f"(95% CI {fmt(lh_jun['ci95_low'])} to {fmt(lh_jun['ci95_high'])}; "
        f"{int(lh_jun['positive_seeds'])}/5 seeds), but loses "
        f"{fmt(abs(lh_dec['mean']))} AUD in December "
        f"(95% CI {fmt(lh_dec['ci95_low'])} to {fmt(lh_dec['ci95_high'])}; "
        f"{int(lh_dec['positive_seeds'])}/5 seeds). The learned value is a "
        "real but regime-dependent improvement, not a uniform gain."
    )
    readme = f"""# V21: conditional reserve guarantee and learning-versus-optimization attribution

**Predecessors:** V20 at commit `3c9623c`; V19 at `dcfe897`.

## 1. Correctness corrections

### Conditional inventory guarantee

The reserve constraint is now deterministic over every possible ordinary-band
clearing outcome:

\[
\\frac{{\\Delta t}}{{\\eta_d}}
\\sum_{{b:\,p_b<5000}} q_{{d,b}}
\\le
\\max(0,E_t-R).
\]

**Theorem.** If \(E_t\\ge R\), every clearing ordinary band is covered by this
constraint, no spike band clears, and charging is nonnegative, then
\(E_{{t+1}}\\ge R\). If \(E_t<R\), ordinary discharge is zero and
\(E_{{t+1}}\\ge E_t\).

The guarantee protects **inventory**, not spike revenue. It does not require
any high-price band quantity and does not create energy. The full proof and
scope are in `docs/v21_reserve_guarantee.md`.

### Joint hybrid oracle

The hybrid benchmark is now a true joint battery + solar + connection
perfect-foresight LP, not a battery-only schedule replayed through the hybrid
model. The joint optimum is at least as high as the replay schedule on both
stress windows and chooses no simultaneous charge/discharge.

### 6 MWh wording

The 6 MWh policy earns **151,325 AUD total** across October + June. Its
**uplift over R=0 is 112,867 AUD**, not 151,000. The same distinction is in
the V20 report and the manuscript.

## 2. Learning-versus-optimization attribution

Same battery, six-band action space, dates and 6 MWh reserve where applicable.

| Controller | Oct inc | Oct capture | June inc | June capture | Stress total | Calm total | Five-window mean | Worst window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Attribution](fig_v21_attribution.png)

![Risk-return](fig_v21_risk_return.png)

### What the attribution says

- **The reserve is the dominant mechanism.** At the fixed threshold, R=6 adds
  56,532 AUD of stress total over R=0. At the hand-designed value, it adds
  121,902 AUD. At the learned critic, it adds 112,867 AUD.
- **The learned critic adds a modest amount over the default hand-designed
  value under the same reserve.** Learned R=6 minus default hand-value R=6 is
  +3,695 AUD stress, +95 AUD calm, +758 AUD five-window mean. V22 later shows
  this is not robust to tuning the hand value on non-evaluation periods.
- **Among the six R=0/R=6 controllers, the simple fixed threshold + R=6 has
  the highest stress total and five-window mean** (171,537 and 39,723 AUD),
  but the lowest calm revenue
  (27,076 AUD) and the worst worst-window value (646 AUD). It is a
  high-stress, low-calm policy.
- **The learned critic + R=6 is the more balanced policy** (151,325 stress,
  37,911 calm, 37,847 mean, 1,701 worst window). The hand-designed value is
  close (147,630 stress, 37,816 calm, 37,089 mean).
- On these stress-heavy selected windows, the **fixed threshold + reserve
  wins the mean**, but the learned critic preserves ordinary-period revenue
  and a better worst case. The choice is a risk-return decision, not a
  universal ranking.

{paired_note}

{tuned_note}

{sweep_note}

## 3. Fair adaptive selector

V20's MLP used 36-step differentiable-QP labels; V21's fairer selector uses
one-step labels from the same scenario LP and physical execution as evaluation.

| Selector | Validation accuracy | Label distribution | October capture | June capture | Stress total | Five-window mean |
|---|---:|---|---:|---:|---:|---:|
| V20 36-step | {v20_selector['validation_accuracy']*100:.1f}% | {fmt_labels(v20_selector['label_counts'])} | 42.9% | 5.9% | 51,663 | 19,048 |
| V21 one-step | {v21_selector['validation_accuracy']*100:.1f}% | {fmt_labels(v21_selector['label_counts'])} | {v21_windows['oct_stress_2026']['mean_battery_capture']*100:.1f}% | {v21_windows['jun_stress_2025']['mean_battery_capture']*100:.1f}% | {fmt(v21_mlp['stress_gain_oct_jun'])} | {fmt(v21_mlp['five_window_mean'])} |

![Selector labels](fig_v21_selector_labels.png)

The one-step selector has high validation accuracy but **1,747 of 1,800 labels
are R=0**: the immediate reward plus terminal energy value is myopic and does
not pay for holding energy through a future spike. The 36-step labels are more
balanced but mismatch the deployment frequency and use a different QP. Both
selectors land between R=0 and R=2 and are far below fixed R=4/6/8.

The adaptive-reserve failure is therefore a **credit-assignment problem**, not
a shortage of MLP capacity. A credible adaptive reserve needs a value-aware
long-horizon label or a learned option value, not a one-step reward or a
mismatched rollout.

## 4. What V21 supports

- The conditional reserve guarantee is mathematically established.
- The joint hybrid oracle is a true joint perfect-foresight benchmark.
- The reserve dominates: fixed, hand-designed and learned policies all gain
  most of their stress performance from the reserve.
- The learned critic adds a modest value over the **default** hand-designed
  inventory value under the same reserve, mainly in calm periods and
  worst-case behavior; the premium is not robust to tuning the hand value.
- A reserve-level sweep shows the stress premium falling from +12,730 AUD at
  R=0 to +2,006 AUD at R=8, while the calm premium turns positive. The reserve
  substitutes for learned inventory protection; see
  `reports/v21_reserve_sweep/README.md`.
- A course-aligned dynamics lab makes the state/action/transition/reward model
  explicit and adds phase-portrait, value-slice and Bellman-contraction
  diagnostics; see `reports/v21_dynamics/README.md`.
- The fixed threshold + reserve is the stress-specialized rule: it has the
  highest stress total and five-window mean on these selected windows, but a
  much worse calm/worst-window profile. The reserve-level sweep shows the same
  pattern at R=8.
- Neither tested adaptive selector is competitive with fixed R=4/6/8; the
  one-step label collapse explains why.

## 5. What V21 does not claim

- That the fixed threshold is universally best; it is best on the selected
  stress-heavy windows and has a poor worst window.
- That the learned critic is the source of the reserve gain.
- That adaptive reserves are impossible; the tested label schemes failed.
- That the five-window mean is an annual expected return.

## 6. Data provenance

`reports/v20_data_provenance.json` and `scripts/verify_v20_data.py` cover the
October 2026, June 2025 and November 2026 windows. The verifier passes.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v21_attribution_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v21_train_selector_onestep.py
PYTHONPATH=src:scripts python scripts/v20_eval_mlp.py --checkpoint reports/v21_selector/selector_mlp_onestep.pt --prefix v21_mlp_onestep
PYTHONPATH=src:scripts python scripts/report_v21.py
```
"""
    (ATTR / "README.md").write_text(readme)
    print(json.dumps(dict(report=str(ATTR / "README.md")), indent=2))


if __name__ == "__main__":
    main()
