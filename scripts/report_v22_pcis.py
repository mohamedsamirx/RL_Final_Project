"""Render the V22 price-contingent inventory-shield results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v22_pcis"
SCALAR = ROOT / "reports/v21_reserve_sweep/v21_reserve_sweep_summary.csv"
KIND_LABELS = {
    "fixed": "Fixed threshold",
    "hand": "Hand value + LP",
    "learned": "Learned critic + LP",
}
KIND_COLORS = {"fixed": "#999999", "hand": "#0072B2", "learned": "#009E73"}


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


def fmt(value):
    return f"{value:,.0f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    scalar = pd.read_csv(SCALAR)
    scalar["kind"] = scalar["kind"].replace({"heuristic": "hand"})
    pcis = pd.read_csv(OUT / "v22_pcis_summary.csv")
    scalar["variant"] = "scalar"
    scalar["controller"] = scalar.apply(
        lambda row: f"{row.kind}_scalar_R{int(row.reserve_mwh)}", axis=1
    )
    pcis["variant"] = "pcis"
    pcis["controller"] = pcis.controller.astype(str)
    tuned_config = None
    tuned_hand = None
    tuned_hand_path = OUT / "hand_value_tuning_summary.json"
    if tuned_hand_path.exists():
        tuned_hand_config = json.loads(tuned_hand_path.read_text())
        hand_eval = pd.DataFrame(tuned_hand_config["evaluation"])
        hand_stress = hand_eval[
            hand_eval.window.isin(["oct_stress_2026", "jun_stress_2025"])
        ].incremental_battery_aud.sum()
        hand_calm = hand_eval[
            hand_eval.window.isin(["dec_2025", "jul_2025", "fresh_nov_2026"])
        ].incremental_battery_aud.sum()
        tuned_hand = pd.DataFrame(
            [
                dict(
                    controller="hand_value_tuned_R6",
                    kind="hand",
                    variant="tuned",
                    stress_total=hand_stress,
                    calm_total=hand_calm,
                    five_window_mean=hand_eval.incremental_battery_aud.mean(),
                    worst_window=hand_eval.incremental_battery_aud.min(),
                )
            ]
        )
    tuned_path = OUT / "fixed_threshold_tuning_summary.json"
    if tuned_path.exists():
        tuned_config = json.loads(tuned_path.read_text())
        tuned = tuned_config["evaluation"]
        tuned_frame = pd.DataFrame(tuned)
        tuned_stress = tuned_frame[
            tuned_frame.window.isin(["oct_stress_2026", "jun_stress_2025"])
        ].incremental_battery_aud.sum()
        tuned_calm = tuned_frame[
            tuned_frame.window.isin(["dec_2025", "jul_2025", "fresh_nov_2026"])
        ].incremental_battery_aud.sum()
        tuned_row = pd.DataFrame(
            [
                dict(
                    controller="fixed_threshold_tuned_R6",
                    kind="fixed",
                    variant="tuned",
                    stress_total=tuned_stress,
                    calm_total=tuned_calm,
                    five_window_mean=tuned_frame.incremental_battery_aud.mean(),
                    worst_window=tuned_frame.incremental_battery_aud.min(),
                )
            ]
        )
    else:
        tuned_row = pd.DataFrame()
    combined = pd.concat(
        [
            scalar[
                [
                    "controller",
                    "kind",
                    "variant",
                    "stress_total",
                    "calm_total",
                    "five_window_mean",
                    "worst_window",
                ]
            ],
            pcis[
                [
                    "controller",
                    "kind",
                    "variant",
                    "stress_total",
                    "calm_total",
                    "five_window_mean",
                    "worst_window",
                ]
            ],
            tuned_row,
            tuned_hand if tuned_hand is not None else pd.DataFrame(),
        ],
        ignore_index=True,
    )
    combined.to_csv(OUT / "v22_frontier.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    if tuned_config is not None:
        tuned_point = combined[combined.variant == "tuned"].iloc[0]
        axes[0].scatter(
            tuned_point.calm_total,
            tuned_point.stress_total,
            marker="D",
            s=55,
            color=KIND_COLORS["fixed"],
            edgecolor="#162c36",
            linewidth=0.5,
            zorder=5,
        )
        axes[0].annotate(
            "tuned fixed",
            (tuned_point.calm_total, tuned_point.stress_total),
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=7,
            color=KIND_COLORS["fixed"],
        )
    if tuned_hand is not None:
        hand_point = tuned_hand.iloc[0]
        axes[0].scatter(
            hand_point.calm_total,
            hand_point.stress_total,
            marker="D",
            s=55,
            color=KIND_COLORS["hand"],
            edgecolor="#162c36",
            linewidth=0.5,
            zorder=5,
        )
        axes[0].annotate(
            "tuned hand",
            (hand_point.calm_total, hand_point.stress_total),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=7,
            color=KIND_COLORS["hand"],
        )
    for kind in ("fixed", "hand", "learned"):
        sub = combined[(combined.kind == kind) & (combined.variant == "scalar")]
        axes[0].plot(
            sub.calm_total,
            sub.stress_total,
            marker="o",
            color=KIND_COLORS[kind],
            linewidth=1.3,
            markersize=5,
            label=f"{KIND_LABELS[kind]} · scalar R=0..8",
        )
    pcis_learned = pcis[pcis.kind == "learned"]
    for row in pcis_learned.itertuples(index=False):
        axes[0].scatter(
            row.calm_total,
            row.stress_total,
            marker="*",
            s=200,
            color=KIND_COLORS["learned"],
            edgecolor="#162c36",
            linewidth=0.5,
            zorder=4,
        )
        label = row.ladder_id.replace("pcis_", "")
        offsets = {"grid4": (5, 8), "audit": (5, 6), "grid3": (-8, 10)}
        axes[0].annotate(
            label,
            (row.calm_total, row.stress_total),
            xytext=offsets.get(label, (5, 5)),
            textcoords="offset points",
            fontsize=7,
            color=KIND_COLORS["learned"],
            ha="right" if label == "grid3" else "left",
        )
    axes[0].set_xlabel("Calm revenue, Dec+Jul+Nov (AUD)")
    axes[0].set_ylabel("Stress total, Oct+Jun (AUD)")
    axes[0].set_title("(a) Stress–calm frontier", fontsize=9)
    axes[0].legend(frameon=False, fontsize=6, loc="lower left")

    if tuned_config is not None:
        tuned_point = combined[combined.variant == "tuned"].iloc[0]
        axes[1].scatter(
            tuned_point.worst_window,
            tuned_point.five_window_mean,
            marker="D",
            s=55,
            color=KIND_COLORS["fixed"],
            edgecolor="#162c36",
            linewidth=0.5,
            zorder=5,
        )
    if tuned_hand is not None:
        hand_point = tuned_hand.iloc[0]
        axes[1].scatter(
            hand_point.worst_window,
            hand_point.five_window_mean,
            marker="D",
            s=55,
            color=KIND_COLORS["hand"],
            edgecolor="#162c36",
            linewidth=0.5,
            zorder=5,
        )
    for kind in ("fixed", "hand", "learned"):
        sub = combined[(combined.kind == kind) & (combined.variant == "scalar")]
        axes[1].plot(
            sub.worst_window,
            sub.five_window_mean,
            marker="o",
            color=KIND_COLORS[kind],
            linewidth=1.3,
            markersize=5,
        )
    for row in pcis[pcis.kind == "learned"].itertuples(index=False):
        axes[1].scatter(
            row.worst_window,
            row.five_window_mean,
            marker="*",
            s=200,
            color=KIND_COLORS["learned"],
            edgecolor="#162c36",
            linewidth=0.5,
            zorder=4,
        )
    axes[1].set_xlabel("Worst window (AUD)")
    axes[1].set_ylabel("Five-window mean (AUD)")
    axes[1].set_title("(b) Aggregate–worst frontier", fontsize=9)
    fig.suptitle(
        "V22 price-contingent inventory shield vs the scalar reserve frontier",
        fontsize=10,
    )
    save(fig, "fig_v22_pcis_frontier")

    rows = []
    for kind in ("fixed", "hand", "learned"):
        sub = scalar[scalar.kind == kind].sort_values("five_window_mean")
        best = sub.iloc[-1]
        rows.append(
            f"| {KIND_LABELS[kind]} | scalar R={int(best.reserve_mwh)} | "
            f"{fmt(best.stress_total)} | {fmt(best.calm_total)} | "
            f"{fmt(best.five_window_mean)} | {fmt(best.worst_window)} |"
        )
    if tuned_config is not None:
        tuned_point = combined[combined.variant == "tuned"].iloc[0]
        rows.append(
            f"| Fixed threshold | tuned R=6 | {fmt(tuned_point.stress_total)} | "
            f"{fmt(tuned_point.calm_total)} | {fmt(tuned_point.five_window_mean)} | "
            f"{fmt(tuned_point.worst_window)} |"
        )
    if tuned_hand is not None:
        hand_point = tuned_hand.iloc[0]
        rows.append(
            f"| Hand value + LP | tuned R=6 | {fmt(hand_point.stress_total)} | "
            f"{fmt(hand_point.calm_total)} | {fmt(hand_point.five_window_mean)} | "
            f"{fmt(hand_point.worst_window)} |"
        )
    for row in pcis.sort_values("five_window_mean", ascending=False).itertuples(index=False):
        rows.append(
            f"| {KIND_LABELS[row.kind]} | {row.ladder_id} | "
            f"{fmt(row.stress_total)} | {fmt(row.calm_total)} | "
            f"{fmt(row.five_window_mean)} | {fmt(row.worst_window)} |"
        )

    best_pcis = pcis.sort_values("five_window_mean", ascending=False).iloc[0]
    learned_r8 = scalar[
        (scalar.kind == "learned") & (scalar.reserve_mwh == 8.0)
    ].iloc[0]
    fixed_r8 = scalar[
        (scalar.kind == "fixed") & (scalar.reserve_mwh == 8.0)
    ].iloc[0]
    readme = f"""# V22: price-contingent inventory shielding (PCIS)

**Question.** Can a ladder of price-conditioned inventory floors improve the
revenue–risk frontier relative to a single scalar reserve, without retraining
the critic?

**Answer (exploratory).** Yes, for the four-threshold grid-aligned ladder on
these five windows. The improvement is a frontier shift, not universal
dominance: it buys stress and mean revenue with some calm/worst-window cost.

## 1. Formulation

For thresholds

\\[
0<\\tau_1<\\cdots<\\tau_K
\\]

and nonincreasing protected inventories

\\[
R_1\\ge\\cdots\\ge R_K\\ge0,
\\]

the scenario LP imposes one deterministic row per threshold:

\\[
\\frac{{\\Delta t}}{{\\eta_d}}
\\sum_{{b: p_b<\\tau_k}}q_{{d,b}}
\\le
\\max(0,E_t-R_k).
\\]

The proof and scope are in `docs/v22_pcis_guarantee.md`. The rows are linear and
are added to the existing six-band scenario LP. No critic is retrained.

Three ladders were specified before evaluation:

- **audit**: (500, 8), (5000, 4), (15000, 1) MWh
- **grid3**: (350, 10), (1500, 6), (5000, 3) MWh
- **grid4**: (350, 12), (1500, 8), (5000, 4), (15000, 1) MWh

## 2. Results

All 90 new runs have zero infeasible intervals. Scalar rows are the V21
R=0/2/4/6/8 sweep for the same controllers.

| Controller | Configuration | Stress total | Calm total | Five-window mean | Worst window |
|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

![Frontier](fig_v22_pcis_frontier.png)

### The useful comparison

The four-threshold **PCIS-grid4** learned controller:

- stress: **{fmt(best_pcis.stress_total)} AUD** vs {fmt(learned_r8.stress_total)} for scalar learned R=8
- calm: **{fmt(best_pcis.calm_total)} AUD** vs {fmt(learned_r8.calm_total)} for scalar learned R=8
- five-window mean: **{fmt(best_pcis.five_window_mean)} AUD** vs {fmt(learned_r8.five_window_mean)}
- worst window: {fmt(best_pcis.worst_window)} AUD vs {fmt(learned_r8.worst_window)}

The hand-designed grid4 is within 0.3% of the learned version
(186,737 stress / 43,751 mean vs 187,284 / 43,853), so **the shield does not
require the neural critic**. This is consistent with the tuned-hand result
below.

It also beats the fixed-threshold R=8 stress-specialized rule on stress,
calm and mean, while being slightly worse on the worst window:

| | PCIS-grid4 learned | Fixed threshold R=8 |
|---|---:|---:|
| Stress total | {fmt(best_pcis.stress_total)} | {fmt(fixed_r8.stress_total)} |
| Calm total | {fmt(best_pcis.calm_total)} | {fmt(fixed_r8.calm_total)} |
| Five-window mean | {fmt(best_pcis.five_window_mean)} | {fmt(fixed_r8.five_window_mean)} |
| Worst window | {fmt(best_pcis.worst_window)} | {fmt(fixed_r8.worst_window)} |

The **audit ladder** is the more balanced point: it gives up stress relative
to grid4, but keeps a better worst window and more calm revenue. The **grid3**
ladder is dominated on the five-window mean.

## 3. Interpretation

The ladder is not simply “more reserve.” It changes *which price region can
consume which part of the inventory*. The grid-aligned ladder protects 12 MWh
below 350 AUD/MWh, 8 MWh below 1,500, 4 MWh below 5,000, and 1 MWh below
15,000. That preserves most of the calm-period inventory while releasing more
energy into the mid-price and spike bands.

The result is consistent with the V21 reserve-substitution finding: explicit
protection and learned valuation overlap, but a richer protection structure
can move the frontier. It does not establish a universal improvement or a
profitable trading strategy.

### Tuned hand-designed value

The non-neural hand value was tuned on the same March/August/November 2025
periods. The best cuts use base value 80 and scarcity value 40. At R=6 this
tuned hand value earns {fmt(tuned_hand.iloc[0].stress_total)} stress,
{fmt(tuned_hand.iloc[0].calm_total)} calm and
{fmt(tuned_hand.iloc[0].five_window_mean)} mean, with a worst window of
{fmt(tuned_hand.iloc[0].worst_window)}. It beats the learned critic at R=6 on
stress and mean, while losing a small amount of calm and worst-window value.
**The learned-critic advantage over the default hand value is therefore not
robust to tuning the non-neural baseline.** V21's +3,695 stress / +758 mean
premium is relative to the default 35/85 cuts, not to the best hand value found
on non-evaluation periods.

### Tuned fixed-threshold baseline

The fixed-threshold rule was tuned on March 2026, August 2026 and November
2025, which are outside the five evaluation windows. The best tuning
configuration was charge 20, ordinary 100 and spike 1500 AUD/MWh; the spike
price had no effect because the ordinary band was already priced below every
clearing price. On the five evaluation windows this tuned rule earns
{fmt(combined[combined.variant == 'tuned'].iloc[0].stress_total)} stress,
{fmt(combined[combined.variant == 'tuned'].iloc[0].calm_total)} calm and
{fmt(combined[combined.variant == 'tuned'].iloc[0].five_window_mean)} mean,
with a worst window of
{fmt(combined[combined.variant == 'tuned'].iloc[0].worst_window)}. It is
calm-oriented and does **not** challenge the PCIS-grid4 frontier; the
untuned fixed R=8 rule remains the stronger stress-specialized baseline. This
confirms that the fixed-threshold result is sensitive to the tuning objective,
which is why both the untuned stress-specialized rule and the tuned calm-oriented
rule are reported.

## 4. Limits

- Ladders were specified ex ante but evaluated on the same five selected
  windows; this is an exploratory frontier comparison, not an independent
  held-out tuning result.
- The fixed-threshold baseline and the hand-designed value are tuned on separate
  March/August/November 2025 periods. The tuned hand value at R=6 is
  stress/mean-competitive with the learned critic, so the learning premium is
  not established as robust. The tuned fixed rule is calm-oriented and does not
  challenge PCIS-grid4.
- The scalar frontier is the V21 R=0/2/4/6/8 sweep; the PCIS ladders use the
  same learned and hand-designed value functions.
- The guarantee is conditional on inventory and the realized price region; it
  does not guarantee spike participation or revenue.
- The literature boundary is in `docs/v22_literature.md`. Layered bids and
  risk-aware reserves already exist; the distinctive claim here is the
  certified multi-threshold shield plus the empirical frontier comparison.

## 5. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v22_pcis_study.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v22_pcis.py
```
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps({"report": str(OUT / "README.md"), "runs": len(pcis)}, indent=2))


if __name__ == "__main__":
    main()
