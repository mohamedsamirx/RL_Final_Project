"""Render the V23 counterfactual reserve-opportunity study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v23_reserve_opportunity"
H24 = ROOT / "reports/v23_reserve_opportunity_h24"
WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
WINDOW_LABELS = {
    "oct_stress_2026": "Oct 2026",
    "jun_stress_2025": "Jun 2025",
    "dec_2025": "Dec 2025",
    "jul_2025": "Jul 2025",
    "fresh_nov_2026": "Nov 2026",
}
COLORS = {
    "oct_stress_2026": "#ae4937",
    "jun_stress_2025": "#b96a19",
    "dec_2025": "#226b91",
    "jul_2025": "#687b80",
    "fresh_nov_2026": "#267a62",
}
RESERVES = [0.0, 2.0, 4.0, 6.0, 8.0]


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


def save(fig, name, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt(value):
    return f"{value:,.0f}"


def load_fold(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    values = pd.read_csv(out / "v23_counterfactual_values.csv")
    fold = pd.read_csv(out / "v23_fold_summary.csv")
    summary = json.loads((out / "v23_summary.json").read_text())
    rows = []
    for row in fold.itertuples(index=False):
        group = values[values.window == row.test_window]
        means = {
            reserve: float(group[f"value_R{int(reserve)}"].mean())
            for reserve in RESERVES
        }
        best_test_reserve = max(RESERVES, key=lambda reserve: means[reserve])
        best_test_value = means[best_test_reserve]
        state_switching = float(group.hindsight_value.mean()) - best_test_value
        rows.append(
            dict(
                test_window=row.test_window,
                fixed_reserve=row.fixed_reserve,
                fixed_value=row.fixed_value,
                hindsight_value=row.hindsight_value,
                opportunity=row.opportunity,
                best_test_reserve=best_test_reserve,
                best_test_value=best_test_value,
                window_gap=best_test_value - row.fixed_value,
                state_switching=state_switching,
                causal_value=row.causal_value,
                causal_capture=row.causal_capture,
                causal_gain=row.causal_value - row.fixed_value,
            )
        )
    return values, pd.DataFrame(rows), summary


def fig_decomposition(fold: pd.DataFrame):
    labels = [WINDOW_LABELS[w] for w in WINDOWS]
    x = np.arange(len(WINDOWS))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.2, 3.6), constrained_layout=True)
    series = [
        ("opportunity", "Total hindsight opportunity", "#162c36"),
        ("window_gap", "Better fixed reserve for the window", "#226b91"),
        ("state_switching", "Per-state switching", "#267a62"),
        ("causal_gain", "Causal selector gain", "#ae4937"),
    ]
    for index, (column, label, color) in enumerate(series):
        ax.bar(
            x + (index - 1.5) * width,
            fold.set_index("test_window").loc[WINDOWS, column],
            width,
            color=color,
            label=label,
        )
    ax.axhline(0.0, color="#53666c", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("AUD per 12 h state")
    ax.set_title("Where does the reserve-switching opportunity come from?", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v23_decomposition")


def fig_best_reserve(values: pd.DataFrame):
    counts = [int((values.best_reserve == reserve).sum()) for reserve in RESERVES]
    fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
    bars = ax.bar([f"R={int(r)}" for r in RESERVES], counts, color="#226b91")
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 2, str(count), ha="center", fontsize=8)
    ax.set_ylabel("States")
    ax.set_title("Hindsight-best reserve frequency", fontsize=9)
    ax.set_ylim(0, max(counts) * 1.18)
    save(fig, "fig_v23_best_reserve")


def fig_state_switching(values: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.4, 4.0), constrained_layout=True)
    for window in WINDOWS:
        group = values[values.window == window]
        switching = group.hindsight_value.to_numpy() - group.value_R8.to_numpy()
        ax.scatter(
            group.E0,
            switching,
            s=24,
            alpha=0.72,
            color=COLORS[window],
            label=WINDOW_LABELS[window],
        )
    ax.axhline(0.0, color="#53666c", linewidth=0.8)
    ax.set_yscale("symlog", linthresh=10)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.set_xlabel("Initial stored energy E0 (MWh)")
    ax.set_ylabel("Hindsight − R=8 (AUD, symlog)")
    ax.set_title("Switching value is concentrated in a small tail", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v23_state_switching")


def write_readme(fold: pd.DataFrame, values: pd.DataFrame, summary: dict):
    mean_opportunity = fold.opportunity.mean()
    mean_window_gap = fold.window_gap.mean()
    mean_state = fold.state_switching.mean()
    mean_capture = fold.causal_capture.mean()
    best_counts = {
        int(reserve): int((values.best_reserve == reserve).sum())
        for reserve in RESERVES
    }
    rows = []
    for row in fold.set_index("test_window").loc[WINDOWS].itertuples():
        rows.append(
            f"| {WINDOW_LABELS[row.Index]} | R={int(row.fixed_reserve)} | "
            f"{fmt(row.fixed_value)} | {fmt(row.hindsight_value)} | "
            f"{fmt(row.opportunity)} | {fmt(row.best_test_value)} | "
            f"{fmt(row.window_gap)} | {fmt(row.state_switching)} | "
            f"{fmt(row.causal_value)} | {row.causal_capture:+.2f} |"
        )
    h24_text = ""
    if (H24 / "v23_fold_summary.csv").exists():
        _, fold24, summary24 = load_fold(H24)
        h24_text = f"""

### 24-hour robustness check

The same paired-future exercise at 24 h uses {summary24['states']} states and
{summary24['horizon_hours']:.0f} h:

| Test window | Fixed R | Fixed | Hindsight | Opportunity | Best test fixed | Window gap | State switching | Causal | Capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(
    f"| {WINDOW_LABELS[row.Index]} | R={int(row.fixed_reserve)} | "
    f"{fmt(row.fixed_value)} | {fmt(row.hindsight_value)} | {fmt(row.opportunity)} | "
    f"{fmt(row.best_test_value)} | {fmt(row.window_gap)} | {fmt(row.state_switching)} | "
    f"{fmt(row.causal_value)} | {row.causal_capture:+.2f} |"
    for row in fold24.set_index('test_window').loc[WINDOWS].itertuples()
)}

Mean total opportunity: **{fmt(fold24.opportunity.mean())} AUD**;
mean window-level gap: **{fmt(fold24.window_gap.mean())} AUD**;
mean per-state switching: **{fmt(fold24.state_switching.mean())} AUD**;
mean causal capture: **{fold24.causal_capture.mean():+.2f}**.

At 24 h the best reserve is still R=0 in
{int((pd.read_csv(H24 / "v23_counterfactual_values.csv").best_reserve == 0).sum())}
of {summary24['states']} states. The absolute opportunity grows, but the
decomposition is unchanged: window-level fixed selection explains almost all of
it, and per-state switching remains small.
"""
    readme = f"""# V23: does per-state adaptive reserve have value?

**Question.** For a collection of states, does the best reserve vary enough
across states to justify learning a causal per-state selector, or does a single
reserve explain most of the value?

**Answer (12 h).** In this scalar reserve class, most of the hindsight
opportunity is explained by choosing a better fixed reserve **for the window**,
not by switching reserve **within the window**. The causal selector does not
capture the residual opportunity.

## 1. Design

- **States:** {summary['states']} sampled states from the five windows, using
  the SOC from a frozen R=6 trajectory.
- **Candidates:** R = 0, 2, 4, 6, 8 MWh.
- **Rollout:** {summary['horizon_hours']:.0f} h ({summary['horizon_steps']} five-minute
  intervals). The reserve is held fixed for the rollout; the bid is replanned
  every interval with the learned critic and the existing scenario LP.
- **Identical future:** every candidate sees the same actual future
  prices/solar/reserve activation, so differences are paired by state.
- **Terminal value:** leftover energy is marked at the window's causal terminal
  mark.
- **Evaluation:** leave-one-window-out. The fixed reserve is selected on the
  four training windows; the reported value is on the held-out window.
- **Causal selector:** RandomForest regressors for each reserve, using only
  causal features (lagged prices/solar, time encodings, trailing statistics,
  and initial SOC).

The future path is used only for evaluation. The policy and selector do not see
future prices.

## 2. Window-level results

| Test window | Train-selected R | Fixed | Hindsight | Total opportunity | Best fixed on test | Window-level gap | Per-state switching | Causal | Capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Mean total opportunity: **{fmt(mean_opportunity)} AUD**.
Mean window-level gap: **{fmt(mean_window_gap)} AUD**.
Mean per-state switching: **{fmt(mean_state)} AUD**.
Mean causal capture: **{mean_capture:+.2f}**.

![Decomposition](fig_v23_decomposition.png)

![Best reserve](fig_v23_best_reserve.png)

![State switching](fig_v23_state_switching.png)

## 3. What this means

Hindsight-best reserve frequency:

| Reserve | States |
|---|---:|
| R=0 | {best_counts[0]} |
| R=2 | {best_counts[2]} |
| R=4 | {best_counts[4]} |
| R=6 | {best_counts[6]} |
| R=8 | {best_counts[8]} |

The best reserve is usually R=0 because most 12 h states do not contain a
valuable spike, and holding reserve costs ordinary revenue. The high-reserve
states are a minority, but they dominate the stress-window mean.

The decomposition is the key result:

- **Window-level selection:** choosing a better fixed reserve for the held-out
  window accounts for about **{fmt(mean_window_gap)} AUD** of the
  **{fmt(mean_opportunity)} AUD** total opportunity.
- **Per-state switching:** after allowing the best fixed reserve for the
  window, only about **{fmt(mean_state)} AUD** remains. Most of that is
  concentrated in a few June/October states.
- **Causal selector:** the RandomForest selector does not capture the residual.
  It is positive on Oct/Dec/Jul, but strongly negative on June and November.
  On June it never selects R=8 and chooses R=0 or R=2 on 20 of 28 states; it
  under-reserves most of the window. The deeper issue is that lagged prices and
  SOC do not reveal whether a future spike will arrive, so a one-step-like
  feature set cannot separate the few high-value R=0 states from the many
  ordinary ones.

This is a **negative result for per-state adaptive reserve learning in this
scalar class and horizon**. It does not prove adaptive reserves are impossible.
It says that, within this state set, a regime-level fixed reserve or a richer
structural shield is the higher-value direction. That is consistent with the
V22 PCIS result: changing *which price region can access inventory* is more
promising than re-choosing one scalar reserve every interval.

## 4. Decision on V24

The audit's decision rule was explicit: if the hindsight-best reserve barely
improves on the best fixed reserve, further adaptive-reserve learning has little
potential. The 12 h and 24 h results both point that way. The residual
per-state switching is small and the causal selector does not capture it
reliably. **We therefore do not invest in a larger CRIC/Laya model yet.** The
next useful test is a richer action class (the V22 PCIS shield or a continuous
reserve), not another scalar-reserve classifier.

## 5. Limits

- The rollout uses the actual future path for evaluation; only the policy and
  selector are causal.
- The reserve is held fixed for 12 h; a shorter commitment or a different
  continuation policy could change the switching value.
- Only one learned-critic seed and 147 states are used.
- The candidate class is scalar reserves 0–8 MWh; PCIS or a continuous reserve
  could have a larger opportunity.
- The five windows are selected, not an annual sample.
- The RandomForest is a small baseline, not a tuned long-horizon RL method.

## 5. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v23_reserve_opportunity.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v23.py
```

The 24-hour variant uses:

```bash
V23_HORIZON=288 V23_STATES=20 V23_OUT=reports/v23_reserve_opportunity_h24 \\
  PYTHONPATH=src:scripts python scripts/v23_reserve_opportunity.py --workers 3
```
{h24_text}
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps({"report": str(OUT / "README.md")}, indent=2))


def main():
    style()
    values, fold, summary = load_fold(OUT)
    fold.to_csv(OUT / "v23_fold_decomposition.csv", index=False)
    fig_decomposition(fold)
    fig_best_reserve(values)
    fig_state_switching(values)
    write_readme(fold, values, summary)


if __name__ == "__main__":
    main()
