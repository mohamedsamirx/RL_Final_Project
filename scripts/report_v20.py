"""Render the V20 accounting-correction and adaptive-reserve report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ACC = ROOT / "reports/v20_accounting"
STUDY = ROOT / "reports/v20_adaptive_reserve"

MODEL_ORDER = ["V17 C", "V18 C1_B0", "stress_base", "qp_grid6", "qp_reserve4", "qp_reserve6"]
MODEL_LABELS = {
    "V17 C": "V17 C",
    "V18 C1_B0": "V18 C1_B0",
    "stress_base": "Stress base",
    "qp_grid6": "6-band, R=0",
    "qp_reserve4": "6-band, R=4",
    "qp_reserve6": "6-band, R=6",
}
POLICY_ORDER = [
    "fixed0",
    "fixed2",
    "fixed4",
    "fixed6",
    "fixed8",
    "soc_scaled",
    "volatility",
    "evening",
    "risk_score",
    "spike_guard",
]
POLICY_LABELS = {
    "fixed0": "Fixed 0",
    "fixed2": "Fixed 2",
    "fixed4": "Fixed 4",
    "fixed6": "Fixed 6",
    "fixed8": "Fixed 8",
    "soc_scaled": "SOC-scaled",
    "volatility": "Volatility",
    "evening": "Evening",
    "risk_score": "Risk score",
    "spike_guard": "Spike Guard",
    "mlp": "MLP selector",
}
COLORS = {
    "fixed0": "#999999",
    "fixed2": "#56B4E9",
    "fixed4": "#CC79A7",
    "fixed6": "#D55E00",
    "fixed8": "#8B4513",
    "soc_scaled": "#0072B2",
    "volatility": "#009E73",
    "evening": "#E69F00",
    "risk_score": "#7B3294",
    "spike_guard": "#F0E442",
    "mlp": "#000000",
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
    fig.savefig(STUDY / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(STUDY / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def old_capture():
    old = {}
    path = ROOT / "reports/v19_stress_dfl/v19_benchmark.csv"
    if path.exists():
        frame = pd.read_csv(path)
        sub = frame[frame.regime == "oct_stress_2026"]
        old["oct_stress_2026"] = sub.groupby("model").spike_capture_ratio.mean().to_dict()
    path = ROOT / "reports/v19_stress_dfl/holdout/v19_stress_holdout.csv"
    if path.exists():
        frame = pd.read_csv(path)
        sub = frame[frame.window == "jun_stress_2025"]
        old["jun_stress_2025"] = sub.groupby("model").spike_capture_ratio.mean().to_dict()
    return old


def fig_corrected(accounting, old):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), constrained_layout=True)
    for ax, window, title in [
        (axes[0], "oct_stress_2026", "(a) October 2026"),
        (axes[1], "jun_stress_2025", "(b) June 2025"),
    ]:
        old_vals = [old.get(window, {}).get(m, np.nan) * 100 for m in MODEL_ORDER]
        new_vals = [accounting[window][m]["mean_battery_capture"] * 100 for m in MODEL_ORDER]
        x = np.arange(len(MODEL_ORDER))
        ax.bar(x - 0.2, old_vals, 0.4, label="V19 hybrid ratio", color="#BBBBBB")
        ax.bar(x + 0.2, new_vals, 0.4, label="Corrected battery capture", color="#0072B2")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=25, fontsize=7)
        ax.set_ylabel("Capture (%)")
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v20_corrected_capture")


def fig_fixed_grid(summary):
    fixed = summary[summary.policy.isin(["fixed0", "fixed2", "fixed4", "fixed6", "fixed8"])].copy()
    fixed["R"] = fixed.policy.str.replace("fixed", "").astype(float)
    fixed = fixed.sort_values("R")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.1), constrained_layout=True)
    ax = axes[0]
    ax.plot(fixed.R, fixed.oct_incremental, marker="o", label="October", color="#D55E00")
    ax.plot(fixed.R, fixed.jun_incremental, marker="s", label="June", color="#0072B2")
    ax.set_xlabel("Reserve R (MWh)")
    ax.set_ylabel("Incremental value (AUD)")
    ax.set_title("(a) Stress gain versus reserve", fontsize=9)
    ax.legend(frameon=False)
    ax = axes[1]
    ax.plot(fixed.R, fixed.calm_total_dec_jul_nov, marker="o", label="Calm revenue (Dec+Jul+Nov)", color="#009E73")
    ax.plot(fixed.R, fixed.five_window_mean, marker="s", label="Five-window mean", color="#7B3294")
    ax.plot(fixed.R, fixed.worst_window, marker="^", label="Worst window", color="#999999")
    ax.set_xlabel("Reserve R (MWh)")
    ax.set_ylabel("AUD")
    ax.set_title("(b) Calm cost and aggregate", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v20_fixed_grid")


def fig_adaptive_scatter(summary):
    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    for row in summary.itertuples(index=False):
        color = COLORS.get(row.policy, "#333333")
        marker = "o" if row.policy.startswith("fixed") else "s"
        ax.scatter(
            row.calm_cost_vs_fixed0,
            row.stress_gain_oct_jun,
            color=color,
            marker=marker,
            s=45,
            zorder=3,
        )
        label = POLICY_LABELS.get(row.policy, row.policy)
        if row.policy == "soc_scaled":
            label = "SOC-scaled (= Fixed 6)"
            offset = (6, -12)
        elif row.policy == "spike_guard":
            label = "Spike Guard (≈ Fixed 0)"
            offset = (6, 8)
        elif row.policy == "fixed4":
            offset = (-6, -12)
        elif row.policy == "risk_score":
            offset = (6, 5)
        else:
            offset = (4, 3)
        ax.annotate(
            label,
            (row.calm_cost_vs_fixed0, row.stress_gain_oct_jun),
            fontsize=7,
            xytext=offset,
            textcoords="offset points",
        )
    ax.set_xlabel("Calm cost versus R=0: sacrificed Dec+Jul+Nov revenue (AUD)")
    ax.set_ylabel("Stress gain: October + June incremental (AUD)")
    ax.set_title("Reserve policy trade-off (five seeds)", fontsize=9)
    save(fig, "fig_v20_adaptive_scatter")


def fig_policy_means(summary):
    order = [p for p in POLICY_ORDER if p in set(summary.policy)]
    if "mlp" in set(summary.policy):
        order.append("mlp")
    sub = summary.set_index("policy").loc[order]
    x = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(9.0, 3.2), constrained_layout=True)
    ax.bar(x - 0.2, sub.five_window_mean, 0.4, label="Five-window mean", color="#0072B2")
    ax.bar(x + 0.2, sub.worst_window, 0.4, label="Worst window", color="#D55E00")
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABELS.get(p, p) for p in sub.index], rotation=25, fontsize=7)
    ax.set_ylabel("Incremental value (AUD)")
    ax.set_title("Adaptive versus fixed reserve: mean and worst window", fontsize=9)
    ax.legend(frameon=False)
    save(fig, "fig_v20_policy_means")


def fmt(x):
    return f"{x:,.1f}"


def main():
    style()
    accounting = json.loads((ACC / "v20_accounting_summary.json").read_text())
    old = old_capture()
    policy_summary = pd.read_csv(STUDY / "v20_policy_summary.csv")
    per_window = pd.read_csv(STUDY / "v20_per_policy_window.csv")
    mlp_summary_path = STUDY / "v20_mlp_summary.json"
    if mlp_summary_path.exists():
        mlp = json.loads(mlp_summary_path.read_text())
        row = dict(
            policy="mlp",
            stress_gain_oct_jun=mlp["stress_gain_oct_jun"],
            calm_cost_dec_jul_nov=mlp["calm_cost_dec_jul_nov"],
            five_window_mean=mlp["five_window_mean"],
            worst_window=mlp["worst_window"],
        )
        for item in mlp["per_window"]:
            window = item["window"]
            row[f"{window}_incremental"] = item["mean_incremental_aud"]
            if window == "oct_stress_2026":
                row["oct_battery_capture"] = item["mean_battery_capture"]
            if window == "jun_stress_2025":
                row["jun_battery_capture"] = item["mean_battery_capture"]
        policy_summary = pd.concat([policy_summary, pd.DataFrame([row])], ignore_index=True)
        for item in mlp["per_window"]:
            per_window = pd.concat(
                [
                    per_window,
                    pd.DataFrame(
                        [
                            dict(
                                policy="mlp",
                                window=item["window"],
                                mean_incremental_aud=item["mean_incremental_aud"],
                                mean_battery_capture=item["mean_battery_capture"],
                                mean_hybrid_capture=item["mean_hybrid_capture"],
                                mean_soc_before_spike=item["mean_soc_before_spike"],
                                mean_missed_spikes=item["mean_missed_spikes"],
                                mean_cycles=item["mean_cycles"],
                                total_infeasible_intervals=item["total_infeasible"],
                            )
                        ]
                    ),
                ],
                ignore_index=True,
            )
    policy_summary["calm_total_dec_jul_nov"] = policy_summary["calm_cost_dec_jul_nov"]
    fixed0_calm = policy_summary.loc[
        policy_summary.policy == "fixed0", "calm_total_dec_jul_nov"
    ].iloc[0]
    policy_summary["calm_cost_vs_fixed0"] = (
        fixed0_calm - policy_summary["calm_total_dec_jul_nov"]
    )
    fixed0_stress = policy_summary.loc[
        policy_summary.policy == "fixed0", "stress_gain_oct_jun"
    ].iloc[0]
    policy_summary["stress_uplift_vs_fixed0"] = (
        policy_summary["stress_gain_oct_jun"] - fixed0_stress
    )
    fig_corrected(accounting, old)
    fig_fixed_grid(policy_summary)
    fig_adaptive_scatter(policy_summary)
    fig_policy_means(policy_summary)

    acc_rows = []
    for model in MODEL_ORDER:
        oct_entry = accounting["oct_stress_2026"][model]
        jun_entry = accounting["jun_stress_2025"][model]
        acc_rows.append(
            f"| {MODEL_LABELS[model]} | {oct_entry['mean_battery_capture']*100:.1f}% | "
            f"{oct_entry['mean_hybrid_capture']*100:.1f}% | {jun_entry['mean_battery_capture']*100:.1f}% | "
            f"{jun_entry['mean_hybrid_capture']*100:.1f}% | "
            f"{oct_entry['total_infeasible_intervals'] + jun_entry['total_infeasible_intervals']} |"
        )
    old_rows = []
    for model in MODEL_ORDER:
        for window, label in [("oct_stress_2026", "October"), ("jun_stress_2025", "June")]:
            old_raw = old.get(window, {}).get(model, np.nan)
            old_str = "n/a" if not np.isfinite(old_raw) else f"{old_raw*100:.1f}%"
            new_val = accounting[window][model]["mean_battery_capture"] * 100
            old_rows.append(f"| {label} | {MODEL_LABELS[model]} | {old_str} | {new_val:.1f}% |")
    fixed_rows = []
    fixed = policy_summary[policy_summary.policy.str.startswith("fixed")]
    for row in fixed.sort_values("policy").itertuples(index=False):
        per = per_window[per_window.policy == row.policy]
        def val(window):
            sub = per[per.window == window]
            return sub.mean_incremental_aud.iloc[0] if len(sub) else float("nan")
        fixed_rows.append(
            f"| {POLICY_LABELS[row.policy]} | {fmt(val('oct_stress_2026'))} | "
            f"{row.oct_battery_capture*100:.1f}% | {fmt(val('jun_stress_2025'))} | "
            f"{row.jun_battery_capture*100:.1f}% | {fmt(val('dec_2025'))} | "
            f"{fmt(val('jul_2025'))} | {fmt(val('fresh_nov_2026'))} | "
            f"{fmt(row.stress_gain_oct_jun)} | {fmt(row.stress_uplift_vs_fixed0)} | "
            f"{fmt(row.calm_total_dec_jul_nov)} | {fmt(row.calm_cost_vs_fixed0)} | "
            f"{fmt(row.five_window_mean)} | {fmt(row.worst_window)} |"
        )
    adaptive_rows = []
    adaptive = policy_summary[
        ~policy_summary.policy.str.startswith("fixed")
    ].sort_values("stress_gain_oct_jun", ascending=False)
    for row in adaptive.itertuples(index=False):
        per = per_window[per_window.policy == row.policy]
        def val(window):
            sub = per[per.window == window]
            return sub.mean_incremental_aud.iloc[0] if len(sub) else float("nan")
        fixed_x = policy_summary[policy_summary.policy == "fixed4"].iloc[0]
        adaptive_rows.append(
            f"| {POLICY_LABELS.get(row.policy, row.policy)} | {fmt(val('oct_stress_2026'))} | "
            f"{row.oct_battery_capture*100:.1f}% | {fmt(val('jun_stress_2025'))} | "
            f"{row.jun_battery_capture*100:.1f}% | {fmt(row.stress_gain_oct_jun)} | "
            f"{fmt(row.stress_uplift_vs_fixed0)} | {fmt(row.calm_total_dec_jul_nov)} | "
            f"{fmt(row.calm_cost_vs_fixed0)} | "
            f"{fmt(row.five_window_mean)} | {fmt(row.worst_window)} | "
            f"{fmt(row.stress_gain_oct_jun - fixed_x.stress_gain_oct_jun)} |"
        )
    contrast_rows = []
    contrast_path = STUDY / "v20_contrasts.csv"
    if contrast_path.exists():
        contrasts = pd.read_csv(contrast_path)
        keep = contrasts[
            (contrasts.metric == "incremental_battery_aud")
            & (contrasts.window.isin(["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]))
            & (contrasts.policy_b.isin(["fixed0", "fixed4", "fixed6"]))
        ]
        for row in keep.itertuples(index=False):
            contrast_rows.append(
                f"| {POLICY_LABELS.get(row.policy_a, row.policy_a)} - {POLICY_LABELS.get(row.policy_b, row.policy_b)} | "
                f"{row.window} | {fmt(row.mean)} | [{fmt(row.ci95_low)}, {fmt(row.ci95_high)}] | {row.positive_seeds}/5 |"
            )
    infeas_total = int(per_window.total_infeasible_intervals.sum())
    readme = f"""# V20: corrected stress accounting and adaptive reserve

> **V21 update:** the adaptive-reserve subsection is superseded by the fair
> one-step selector and the learning-versus-optimization attribution in
> `reports/v21_attribution/README.md`. The V20 corrected accounting, fixed
> reserve grid and fixed-vs-adaptive negative result remain valid.

**Predecessor:** V19 at commit `dcfe897`.

## 1. P0 accounting correction

V19 divided hybrid plant revenue (solar + battery) by a battery-only oracle.
V20 reports two separate quantities:

- **battery discharge capture** against the battery-only oracle;
- **hybrid incremental spike revenue** against the passive-solar baseline.
  V21 replaces the earlier battery-schedule replay oracle with a true joint
  battery + solar + connection perfect-foresight LP; the V20
  spike-incremental values are unchanged.

| Model | Oct battery capture | Oct hybrid capture | June battery capture | June hybrid capture | Infeasible intervals |
|---|---:|---:|---:|---:|---:|
{chr(10).join(acc_rows)}

Old V19 hybrid-ratio versus corrected battery capture:

| Window | Model | V19 reported | Corrected battery |
|---|---|---:|---:|
{chr(10).join(old_rows)}

![Corrected capture](fig_v20_corrected_capture.png)

**Infeasibility audit:** {infeas_total} infeasible policy intervals across the
ten reserve policies plus the MLP selector, five seeds and five windows. No rejected execution was silently
converted into a zero-reward interval. The hybrid oracle also had no
infeasible intervals.

## 2. Fixed-reserve trade-off

All rows use the frozen six-band `qp_grid6` critic. Only the reserve changes.

| Policy | Oct inc | Oct capture | June inc | June capture | Dec | Jul | Nov fresh | Stress total | Uplift vs R=0 | Calm revenue | Calm cost vs R=0 | Five-window mean | Worst window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(fixed_rows)}

![Fixed reserve grid](fig_v20_fixed_grid.png)

The fixed grid traces an efficient frontier: stress total rises monotonically
with the reserve, from 38,458 AUD at R=0 to 167,246 AUD at R=8, while the calm
revenue sacrificed rises from 0 to 8,109 AUD. R=6 earns **151,325 AUD total
across the two stress windows**, an **uplift of 112,867 AUD over R=0**, for a
5,507 AUD calm cost. R=8 has the highest five-window mean (40,511 AUD) and the
highest stress total (167,246 AUD), with a 128,788 AUD uplift over R=0.

## 3. Causal adaptive reserve

| Policy | Oct inc | Oct capture | June inc | June capture | Stress total | Uplift vs R=0 | Calm revenue | Calm cost vs R=0 | Five-window mean | Worst window | Stress uplift vs fixed 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(adaptive_rows)}

![Adaptive trade-off](fig_v20_adaptive_scatter.png)

![Policy means](fig_v20_policy_means.png)

**The adaptive-reserve hypothesis is not supported.** No causal adaptive rule
beats the fixed 6-8 MWh frontier. The best adaptive rule, `risk_score`, reaches
132,260 AUD stress gain at 3,516 AUD calm cost, which is close to fixed R=4
(129,885 AUD at 3,115 AUD) but far below fixed R=6 (151,325 AUD at 5,507 AUD)
and R=8 (167,246 AUD at 8,109 AUD). `soc_scaled` collapses to fixed R=6.
`volatility`, `evening` and the battery-matched Spike Guard are dominated by
the fixed frontier. The MLP selector improves over no reserve (51,663 AUD
stress gain, 19,048 AUD five-window mean) but under-reserves and is far below
fixed R=4/6/8; its validation accuracy was only 27%. The spike-guard rule
triggers after a recent high price, which is usually too late for the first
spike. The evidence favors a **robust fixed reserve**, not the tested adaptive
rules.

## 4. Paired contrasts

| Contrast | Window | Mean (AUD) | 95% CI | Positive seeds |
|---|---|---:|---:|---:|
{chr(10).join(contrast_rows)}

## 5. Data provenance

The expanded market CSVs are intentionally gitignored. The committed
`reports/v20_data_provenance.json` records SHA256, row counts, timestamps,
source manifests and acquisition instructions for the October 2026, June 2025
and November 2026 windows. `scripts/verify_v20_data.py` passes.

## 6. What V20 supports

- The corrected battery capture is lower than the V19 hybrid ratio for the
  baseline policies, but the reserve effect remains large and consistent.
- The fixed-reserve grid exposes the stress-gain versus calm-cost trade-off.
- The causal adaptive rules are compared against the fixed reserve without
  future information. The tested adaptive rules do **not** beat the fixed
  6-8 MWh frontier; the fixed reserve remains the robust baseline.
- The MLP selector improves over no reserve but under-reserves and is not
  competitive with fixed R=4/6/8.
- The battery-matched Spike Guard isolates the earlier mechanism; the full SPI
  meta-selector uses a different battery and remains a separate reference.
- No hidden execution infeasibilities remain in the reported benchmark.

## 7. What V20 does not claim

- The five-window mean is not an annual expected return.
- October is a development stress event; June and synthetic seeds are the
  stress holdouts.
- The adaptive rules are hand-designed baselines, not a learned policy.
- Laya/FCAS are not started.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v20_accounting_audit.py --workers 3
PYTHONPATH=src:scripts python scripts/v20_reserve_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v20_train_reserve_selector.py
PYTHONPATH=src:scripts python scripts/v20_eval_mlp.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v20.py
```
"""
    (STUDY / "README.md").write_text(readme)
    print(json.dumps(dict(report=str(STUDY / "README.md"), infeasible=infeas_total), indent=2))


if __name__ == "__main__":
    main()
