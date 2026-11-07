"""Render the V19 stress study report and figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v19_stress_dfl"

MODEL_ORDER = [
    "V17 C",
    "V18 C1_B0",
    "stress_base",
    "qp_grid6",
    "qp_reserve4",
    "qp_reserve6",
]
LABELS = {
    "V17 C": "V17 C",
    "V18 C1_B0": "V18 C1_B0",
    "stress_base": "Stress base (5-band)",
    "qp_grid6": "6-band, no reserve",
    "qp_reserve4": "6-band, 4 MWh reserve",
    "qp_reserve6": "6-band, 6 MWh reserve",
}
COLORS = {
    "V17 C": "#0072B2",
    "V18 C1_B0": "#009E73",
    "stress_base": "#999999",
    "qp_grid6": "#56B4E9",
    "qp_reserve4": "#CC79A7",
    "qp_reserve6": "#D55E00",
}
WINDOWS = {
    "dec_2025": "Dec 2025",
    "jul_2025": "Jul 2025",
    "fresh_nov_2026": "Nov 2026 fresh",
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


def fig_oct(frame):
    stress = frame[frame.regime == "oct_stress_2026"]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2), constrained_layout=True)
    means = [stress[stress.model == m].incremental_battery_aud.mean() for m in MODEL_ORDER]
    stds = [stress[stress.model == m].incremental_battery_aud.std(ddof=1) for m in MODEL_ORDER]
    axes[0].bar(
        [LABELS[m] for m in MODEL_ORDER],
        means,
        yerr=stds,
        capsize=3,
        color=[COLORS[m] for m in MODEL_ORDER],
        alpha=0.9,
    )
    axes[0].set_ylabel("Incremental value (AUD)")
    axes[0].set_title("(a) October 2026 stress", fontsize=9)
    axes[0].tick_params(axis="x", rotation=25, labelsize=7)

    capture = [stress[stress.model == m].spike_capture_ratio.mean() * 100 for m in MODEL_ORDER]
    soc = [stress[stress.model == m].soc_before_first_spike_mwh.mean() for m in MODEL_ORDER]
    axes[1].bar(
        [LABELS[m] for m in MODEL_ORDER],
        capture,
        color=[COLORS[m] for m in MODEL_ORDER],
        alpha=0.9,
    )
    axes[1].set_ylabel("Spike capture (%)")
    axes[1].set_title("(b) Capture of perfect-foresight spike revenue", fontsize=9)
    axes[1].tick_params(axis="x", rotation=25, labelsize=7)

    axes[2].bar(
        [LABELS[m] for m in MODEL_ORDER],
        soc,
        color=[COLORS[m] for m in MODEL_ORDER],
        alpha=0.9,
    )
    axes[2].set_ylabel("SOC before first spike (MWh)")
    axes[2].set_title("(c) Pre-spike state of charge", fontsize=9)
    axes[2].tick_params(axis="x", rotation=25, labelsize=7)
    save(fig, "fig_v19_oct_stress")


def fig_calm(frame):
    windows = ["dec_2025", "jul_2025", "fresh_nov_2026"]
    fig, ax = plt.subplots(figsize=(8.0, 3.2), constrained_layout=True)
    width = 0.13
    x = np.arange(len(windows))
    for j, model in enumerate(MODEL_ORDER):
        means = [frame[(frame.model == model) & (frame.regime == w)].incremental_battery_aud.mean() for w in windows]
        stds = [frame[(frame.model == model) & (frame.regime == w)].incremental_battery_aud.std(ddof=1) for w in windows]
        ax.bar(x + (j - 2.5) * width, means, width, yerr=stds, capsize=2, label=LABELS[model], color=COLORS[model], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([WINDOWS[w] for w in windows])
    ax.set_ylabel("Incremental value (AUD)")
    ax.set_title("Calm-period cost of the spike reserve", fontsize=9)
    ax.legend(frameon=False, ncol=2, fontsize=7)
    save(fig, "fig_v19_calm_cost")


def fig_aggregate(totals):
    fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
    for i, model in enumerate(MODEL_ORDER):
        values = totals[totals.model == model].four_window_incremental_aud.to_numpy()
        ax.bar(i, values.mean(), color=COLORS[model], alpha=0.9)
        ax.scatter(np.full(len(values), i) + np.linspace(-0.1, 0.1, len(values)), values, color="#222222", s=14, zorder=3)
        ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), color="#222222", capsize=3, linewidth=1)
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([LABELS[m] for m in MODEL_ORDER], rotation=25, fontsize=7)
    ax.set_ylabel("Four-window incremental (AUD)")
    ax.set_title("October stress + Dec + Jul + November fresh", fontsize=9)
    save(fig, "fig_v19_four_window")


def fig_holdout(holdout):
    if holdout is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0), constrained_layout=True)
    for ax, window, title in [
        (axes[0], "jun_stress_2025", "(a) June 2025 real stress holdout"),
        (axes[1], "synthetic", "(b) Held-out synthetic stress (3 scenarios × 5 seeds)"),
    ]:
        if window == "synthetic":
            sub = holdout[holdout.window.str.startswith("synthetic_")]
            values = [sub[sub.model == m].incremental_battery_aud.mean() for m in MODEL_ORDER]
            ax.set_ylabel("Incremental value (AUD)")
        else:
            sub = holdout[holdout.window == window]
            values = [sub[sub.model == m].spike_capture_ratio.mean() * 100 for m in MODEL_ORDER]
            ax.set_ylabel("Spike capture (%)")
        ax.bar([LABELS[m] for m in MODEL_ORDER], values, color=[COLORS[m] for m in MODEL_ORDER], alpha=0.9)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=7)
    save(fig, "fig_v19_holdout")


def fmt(x):
    return f"{x:,.1f}"


def main():
    style()
    frame = pd.read_csv(OUT / "v19_benchmark.csv")
    totals = pd.read_csv(OUT / "v19_four_window_totals.csv")
    summary = json.loads((OUT / "v19_summary.json").read_text())
    holdout_path = OUT / "holdout/v19_stress_holdout.csv"
    holdout = pd.read_csv(holdout_path) if holdout_path.exists() else None

    fig_oct(frame)
    fig_calm(frame)
    fig_aggregate(totals)
    fig_holdout(holdout)

    # Tables.
    oct_rows = []
    for model in MODEL_ORDER:
        sub = frame[(frame.model == model) & (frame.regime == "oct_stress_2026")]
        oct_rows.append(
            f"| {LABELS[model]} | {fmt(sub.incremental_battery_aud.mean())} | "
            f"{fmt(sub.spike_revenue_aud.mean())} | {sub.spike_capture_ratio.mean()*100:.1f}% | "
            f"{sub.soc_before_first_spike_mwh.mean():.1f} | {sub.missed_spike_intervals.mean():.1f} | {sub.cycles_efc.mean():.2f} |"
        )
    calm_rows = []
    for model in MODEL_ORDER:
        vals = []
        for window in ["dec_2025", "jul_2025", "fresh_nov_2026"]:
            sub = frame[(frame.model == model) & (frame.regime == window)]
            vals.append(fmt(sub.incremental_battery_aud.mean()))
        total = totals[totals.model == model].four_window_incremental_aud
        calm_rows.append(
            f"| {LABELS[model]} | {vals[0]} | {vals[1]} | {vals[2]} | {fmt(total.mean())} |"
        )
    contrast_rows = []
    for item in summary["contrasts"]:
        if item["metric"] not in {"incremental_battery_aud", "spike_revenue_aud"}:
            continue
        if item["window"] not in {"oct_stress_2026", "dec_2025", "jul_2025", "fresh_nov_2026"}:
            continue
        contrast_rows.append(
            f"| {item['model_a']} - {item['model_b']} | {item['window']} | {item['metric']} | "
            f"{fmt(item['mean'])} | [{fmt(item['ci95_low'])}, {fmt(item['ci95_high'])}] | {item['positive_seeds']}/5 |"
        )
    holdout_rows = []
    if holdout is not None:
        for window in ["jun_stress_2025"]:
            for model in MODEL_ORDER:
                sub = holdout[(holdout.window == window) & (holdout.model == model)]
                if len(sub):
                    holdout_rows.append(
                        f"| June 2025 | {LABELS[model]} | {fmt(sub.incremental_battery_aud.mean())} | "
                        f"{sub.spike_capture_ratio.mean()*100:.1f}% | {sub.soc_before_first_spike_mwh.mean():.1f} | {sub.missed_spike_intervals.mean():.1f} |"
                    )
        synthetic = holdout[holdout.window.str.startswith("synthetic_")]
        for model in MODEL_ORDER:
            sub = synthetic[synthetic.model == model]
            if len(sub):
                holdout_rows.append(
                    f"| Synthetic | {LABELS[model]} | {fmt(sub.incremental_battery_aud.mean())} | "
                    f"{sub.spike_capture_ratio.mean()*100:.1f}% | {sub.soc_before_first_spike_mwh.mean():.1f} | {sub.missed_spike_intervals.mean():.1f} |"
                )

    readme = f"""# V19 stress-aware bidding: spike-reserve carve-out and stress holdouts

> **V20 accounting correction:** the "capture" column in this V19 report
> divided hybrid plant revenue (solar + battery) by a battery-only oracle.
> V20 supersedes it with battery-only discharge capture and hybrid incremental
> spike revenue; see `reports/v20_adaptive_reserve/README.md`. The V19 revenue
> gains and the reserve conclusion are unchanged; the capture percentages are
> superseded.

**Predecessor:** V18 at commit `7fa9a4d`. No V17/V18 artifact is overwritten.

## Question

V18 found that the V17 Method C advantage did not replicate on a fresh calm
window. What happens when the market enters a rare spike regime? The real
October 2026 NEM event answers the diagnostic question: the frozen policies
entered the first spike with an empty battery and captured only a fraction of
the spike value.

V19 tests a simple operational innovation: **carve out a fraction of stored
energy as a spike reserve, offer it only in a high-price band, and train the
critic with that constraint.**

## Real stress event

`data/expanded/october_recent/market.csv`, 7-day window from 8 October 2026.
The window contains the 10 October AU$23,200/MWh interval and the 12 October
AU$23,107/MWh event (12 intervals above AU$5,000/MWh). This window was used to
develop the reserve size; it is a development stress event, not a holdout.

| Model | Incremental (AUD) | Spike revenue (AUD) | Capture | SOC before spike (MWh) | Missed spikes | Cycles |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(oct_rows)}

![October stress](fig_v19_oct_stress.png)

### Interpretation

The reserve is the dominant mechanism. Without it, the policies enter the
first spike empty. With a 4 MWh (20% SOC) reserve, the battery holds charge and
captures most of the perfect-foresight spike value; 6 MWh (30% SOC) captures
essentially all of it. The reserve also reduces cycling, because energy is
held for the spike rather than sold in ordinary arbitrage.

## Calm-period cost and four-window aggregate

| Model | Dec 2025 | Jul 2025 | Nov 2026 fresh | Four-window total |
|---|---:|---:|---:|---:|
{chr(10).join(calm_rows)}

![Calm cost](fig_v19_calm_cost.png)

![Four-window aggregate](fig_v19_four_window.png)

The reserve is a hedge, not a free lunch. It gives up some calm-period
arbitrage, but the October stress gain is much larger than the calm cost in
the four-window aggregate. The June 2025 and synthetic holdouts below show
the boundary condition: the hedge wins when the baseline would be empty, and
only costs opportunity when the battery already has charge.

## Paired contrasts

| Contrast | Window | Metric | Mean | 95% CI | Positive seeds |
|---|---|---|---:|---:|---:|
{chr(10).join(contrast_rows)}

## Stress holdouts

The October event was used for development. The June 2025 NEM event and the
held-out synthetic scenarios (seeds 999-1001, disjoint from the training
simulator seed) were not used to choose the reserve.

| Stress set | Model | Incremental (AUD) | Capture | SOC before spike (MWh) | Missed spikes |
|---|---|---:|---:|---:|---:|
{chr(10).join(holdout_rows)}

![Stress holdouts](fig_v19_holdout.png)

The real June 2025 holdout is a strong confirmation: the 4 MWh reserve adds
+59,552 AUD over V18 C1_B0 (5/5 seeds; 95% CI 54,771 to 64,334) and the 6 MWh
reserve adds +78,766 AUD (5/5; 95% CI 74,344 to 83,187). The reserve raises
pre-spike SOC to 4.3-6.1 MWh and capture from 0.7-0.9% to 33.6-43.8%.

The severe synthetic holdout is the opposite boundary: the synthetic events
already leave the baseline with 3-16 MWh of pre-spike charge, and the baseline
captures 67-100% of the spike revenue. The reserve then only pays its
opportunity cost. Summed over the three held-out scenarios and paired by seed,
the 4 MWh reserve is -37,307 AUD relative to V18 C1_B0 (0/5 seeds) and the
6 MWh reserve is -47,118 AUD (0/5); the table above reports the per-scenario
mean. The reserve is insurance for low-SOC severe events, not a universal
improvement.

## Stress-data validation

The simulator is a block bootstrap of historical days with generalized-Pareto
tail injection. It is a stress-test tool, not a calibrated forecast. The
historical/synthetic distributional summary is in
`stress_data_summary.json`; the simulator is `src/solar_bidding/stress.py`.

## What V19 supports

- A spike-reserve carve-out is a simple, effective stress hedge on the real
  October 2026 NEM event.
- The reserve generalizes strongly to the June 2025 real stress event.
- The synthetic holdout identifies the boundary condition: when the baseline
  already has charge, the reserve only costs opportunity. It is a stress
  hedge, not a universal improvement.
- The extra AU$5,000 band alone is not sufficient; the reserve is the main
  mechanism.
- The 4 MWh reserve captures 94% of October and 34% of June; the 6 MWh reserve
  captures 100% of October and 44% of June. The June event is longer and
  depletes the one-time reserve.
- The training-only tail-weight/soft-reserve penalties tested in the V19
  screen did not fix the empty-battery behavior; the hard QP carve-out did.
- A causal spike-probability head can detect a spike at the last minute but
  does not anticipate a sudden 12 October jump; holding charge is more robust
  than forecasting the exact event.

## What V19 does not claim

- The reserve is not a learned Bellman object; it is an operational risk
  choice.
- The synthetic stress distribution is not a probabilistic forecast.
- One real stress event per period is not a complete stress universe.
- No FCAS or Laya/Jev extension is started.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v19_stress_dfl.py --seed 42 --epochs 30
PYTHONPATH=src:scripts python scripts/v19_benchmark.py --workers 3
PYTHONPATH=src:scripts python scripts/v19_stress_holdout.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v19.py
PYTHONPATH=src:scripts python -m pytest -q
```
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps(dict(report=str(OUT / "README.md")), indent=2))


if __name__ == "__main__":
    main()
