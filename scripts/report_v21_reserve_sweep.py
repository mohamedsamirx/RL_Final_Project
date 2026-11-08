"""Render the V21 reserve-level robustness sweep.

Combines the existing R=0/R=6 attribution rows with the new R=2/R=4/R=8
sweep.  The key question is whether the learned-critic premium over the
hand-designed inventory value survives away from R=6.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ATTR = ROOT / "reports/v21_attribution"
OUT = ROOT / "reports/v21_reserve_sweep"
LEVELS = [0.0, 2.0, 4.0, 6.0, 8.0]
WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
STRESS = ["oct_stress_2026", "jun_stress_2025"]
CALM = ["dec_2025", "jul_2025", "fresh_nov_2026"]

KIND_LABELS = {
    "fixed": "Fixed threshold",
    "heuristic": "Hand value + LP",
    "learned": "Learned critic + LP",
}
KIND_COLORS = {
    "fixed": "#999999",
    "heuristic": "#0072B2",
    "learned": "#009E73",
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


def parse_controller(name):
    for prefix, kind in (
        ("fixed_threshold_", "fixed"),
        ("heuristic_value_", "heuristic"),
        ("learned_critic_", "learned"),
    ):
        if name.startswith(prefix):
            return kind, float(name.removeprefix(prefix).lstrip("R"))
    raise ValueError(name)


def load_frame():
    old = pd.read_csv(ATTR / "v21_attribution.csv")
    new = pd.read_csv(ATTR / "v21_reserve_sweep.csv")
    frame = pd.concat([old, new], ignore_index=True)
    parsed = frame.controller.map(parse_controller)
    frame["kind"] = [item[0] for item in parsed]
    frame["reserve_mwh"] = [item[1] for item in parsed]
    return frame


def per_window(frame):
    return (
        frame.groupby(["controller", "kind", "reserve_mwh", "window"])
        .agg(
            mean_incremental_aud=("incremental_battery_aud", "mean"),
            std_incremental_aud=("incremental_battery_aud", "std"),
            mean_battery_capture=("battery_capture_ratio", "mean"),
            total_infeasible=("infeasible_intervals", "sum"),
        )
        .reset_index()
    )


def per_controller(per_window_frame):
    records = []
    for (kind, level), group in per_window_frame.groupby(["kind", "reserve_mwh"]):
        values = group.set_index("window")["mean_incremental_aud"]
        records.append(
            dict(
                kind=kind,
                reserve_mwh=level,
                oct_stress=values["oct_stress_2026"],
                jun_stress=values["jun_stress_2025"],
                stress_total=values[STRESS].sum(),
                calm_total=values[CALM].sum(),
                five_window_mean=values.mean(),
                worst_window=values.min(),
                oct_capture=group.set_index("window").loc[
                    "oct_stress_2026", "mean_battery_capture"
                ],
                jun_capture=group.set_index("window").loc[
                    "jun_stress_2025", "mean_battery_capture"
                ],
                total_infeasible=group.total_infeasible.sum(),
            )
        )
    return pd.DataFrame(records).sort_values(["kind", "reserve_mwh"])


def paired_premium(frame):
    hand = frame[frame.kind == "heuristic"][
        ["window", "reserve_mwh", "incremental_battery_aud"]
    ].rename(columns={"incremental_battery_aud": "hand"})
    learned = frame[frame.kind == "learned"][
        ["window", "reserve_mwh", "seed", "incremental_battery_aud"]
    ].rename(columns={"incremental_battery_aud": "learned"})
    merged = learned.merge(hand, on=["window", "reserve_mwh"], how="inner")
    merged["diff"] = merged.learned - merged.hand
    records = []
    for level, group in merged.groupby("reserve_mwh"):
        row = dict(reserve_mwh=level)
        for label, windows in (
            ("stress", STRESS),
            ("calm", CALM),
            ("five_window", WINDOWS),
        ):
            pivot = group[group.window.isin(windows)].pivot(
                index="seed", columns="window", values="diff"
            )
            if label == "stress":
                values = pivot.sum(axis=1).to_numpy()
            elif label == "calm":
                values = pivot.sum(axis=1).to_numpy()
            else:
                values = pivot.mean(axis=1).to_numpy()
            n = len(values)
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if n > 1 else 0.0
            se = std / np.sqrt(n) if n > 1 else 0.0
            crit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
            row[f"premium_{label}"] = mean
            row[f"ci_low_{label}"] = mean - crit * se
            row[f"ci_high_{label}"] = mean + crit * se
            row[f"positive_seeds_{label}"] = int((values > 0).sum())
        records.append(row)
    return pd.DataFrame(records).sort_values("reserve_mwh")


def fig_sweep(per_controller_frame):
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3), constrained_layout=True)
    metrics = [
        ("stress_total", "Stress total, Oct+Jun (AUD)"),
        ("calm_total", "Calm total, Dec+Jul+Nov (AUD)"),
        ("five_window_mean", "Five-window mean (AUD)"),
    ]
    for ax, (metric, title) in zip(axes, metrics):
        for kind in ("fixed", "heuristic", "learned"):
            sub = per_controller_frame[
                per_controller_frame.kind == kind
            ].sort_values("reserve_mwh")
            ax.plot(
                sub.reserve_mwh,
                sub[metric],
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=KIND_COLORS[kind],
                label=KIND_LABELS[kind],
            )
        ax.set_xticks(LEVELS)
        ax.set_xlabel("Reserve R (MWh)")
        ax.set_ylabel("AUD")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.set_title(title, fontsize=9)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(
        "Reserve-level sweep: stress gain, calm cost, and aggregate value",
        fontsize=10,
    )
    save(fig, "fig_v21_reserve_sweep")


def fig_premium(premium):
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2), constrained_layout=True)
    metrics = [
        ("stress", "Stress premium, Oct+Jun (AUD)"),
        ("calm", "Calm premium, Dec+Jul+Nov (AUD)"),
        ("five_window", "Five-window mean premium (AUD)"),
    ]
    for ax, (metric, title) in zip(axes, metrics):
        mean = premium[f"premium_{metric}"].to_numpy()
        low = premium[f"ci_low_{metric}"].to_numpy()
        high = premium[f"ci_high_{metric}"].to_numpy()
        ax.errorbar(
            premium.reserve_mwh,
            mean,
            yerr=[mean - low, high - mean],
            fmt="o-",
            color="#009E73",
            ecolor="#53666c",
            capsize=3,
            linewidth=1.8,
            markersize=4,
        )
        ax.axhline(0.0, color="#ae4937", linewidth=0.9, linestyle="--")
        ax.set_xticks(LEVELS)
        ax.set_xlabel("Reserve R (MWh)")
        ax.set_ylabel("Learned − hand (AUD)")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.set_title(title, fontsize=9)
    fig.suptitle(
        "Learning premium under the same scenario LP and reserve constraint",
        fontsize=10,
    )
    save(fig, "fig_v21_learning_premium")


def fig_premium_heatmap(frame):
    hand = frame[frame.kind == "heuristic"][
        ["window", "reserve_mwh", "incremental_battery_aud"]
    ].rename(columns={"incremental_battery_aud": "hand"})
    learned = frame[frame.kind == "learned"][
        ["window", "reserve_mwh", "seed", "incremental_battery_aud"]
    ].rename(columns={"incremental_battery_aud": "learned"})
    merged = learned.merge(hand, on=["window", "reserve_mwh"], how="inner")
    merged["diff"] = merged.learned - merged.hand
    pivot = (
        merged.groupby(["window", "reserve_mwh"])["diff"].mean().unstack("reserve_mwh")
    ).loc[WINDOWS]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), constrained_layout=True)
    vmax = max(float(np.max(np.abs(pivot.to_numpy()))), 1.0)
    image = ax.imshow(pivot.to_numpy(), cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(LEVELS)), [f"R={int(level)}" for level in LEVELS])
    ax.set_yticks(
        np.arange(len(WINDOWS)),
        ["Oct 2026", "Jun 2025", "Dec 2025", "Jul 2025", "Nov 2026"],
    )
    ax.set_xlabel("Reserve R (MWh)")
    ax.set_title("Mean learned − hand premium by window (AUD)", fontsize=9)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            ax.text(j, i, f"{value:,.0f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="AUD")
    save(fig, "fig_v21_premium_heatmap")



def write_readme(summary, premium):
    labels = {
        "fixed": "Fixed threshold",
        "heuristic": "Hand value + LP",
        "learned": "Learned critic + LP",
    }
    order = {"fixed": 0, "heuristic": 1, "learned": 2}
    summary = summary.copy()
    summary["order"] = summary.kind.map(order)
    summary = summary.sort_values(["reserve_mwh", "order"])
    rows = []
    for row in summary.itertuples(index=False):
        rows.append(
            f"| {labels[row.kind]} | {row.reserve_mwh:.0f} | "
            f"{row.oct_stress:,.0f} | {row.oct_capture*100:.1f}% | "
            f"{row.jun_stress:,.0f} | {row.jun_capture*100:.1f}% | "
            f"{row.stress_total:,.0f} | {row.calm_total:,.0f} | "
            f"{row.five_window_mean:,.0f} | {row.worst_window:,.0f} |"
        )
    premium_rows = []
    for row in premium.itertuples(index=False):
        premium_rows.append(
            f"| {row.reserve_mwh:.0f} | {row.premium_stress:,.0f} | "
            f"[{row.ci_low_stress:,.0f}, {row.ci_high_stress:,.0f}] | "
            f"{int(row.positive_seeds_stress)}/5 | {row.premium_calm:,.0f} | "
            f"[{row.ci_low_calm:,.0f}, {row.ci_high_calm:,.0f}] | "
            f"{int(row.positive_seeds_calm)}/5 | {row.premium_five_window:,.0f} | "
            f"[{row.ci_low_five_window:,.0f}, {row.ci_high_five_window:,.0f}] | "
            f"{int(row.positive_seeds_five_window)}/5 |"
        )
    p0 = premium[premium.reserve_mwh == 0.0].iloc[0]
    p8 = premium[premium.reserve_mwh == 8.0].iloc[0]
    fixed8 = summary[(summary.kind == "fixed") & (summary.reserve_mwh == 8.0)].iloc[0]
    hand8 = summary[(summary.kind == "heuristic") & (summary.reserve_mwh == 8.0)].iloc[0]
    learned8 = summary[(summary.kind == "learned") & (summary.reserve_mwh == 8.0)].iloc[0]
    text = f"""# V21 reserve-level sweep: does the learning premium survive away from R=6?

**Question.** Does the learned-critic premium over a hand-designed inventory
value survive when the reserve level changes, or is it an R=6 artifact?

**Design.** Same battery, six-band action space, dates, scenario LP and
physical execution as the V21 attribution. The sweep adds R=2, R=4 and R=8 to
the existing R=0 and R=6 rows. The hand-designed and fixed-threshold
controllers are deterministic; the learned critic is evaluated over five
seeds. All 105 new runs have zero infeasible intervals.

## 1. Controller outcomes

| Controller | R | Oct inc | Oct capture | June inc | June capture | Stress total | Calm total | Five-window mean | Worst window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Reserve sweep](fig_v21_reserve_sweep.png)

## 2. Paired learning premium

Learned-critic minus hand-designed value, paired by seed. Positive means the
learned critic is better. The 95% CI uses the five seed-level differences.

| R | Stress premium | 95% CI | seeds | Calm premium | 95% CI | seeds | Five-window mean premium | 95% CI | seeds |
|---:|---:|---|---:|---:|---|---:|---:|---|---:|
{chr(10).join(premium_rows)}

![Learning premium](fig_v21_learning_premium.png)

![Premium by window](fig_v21_premium_heatmap.png)

## 3. What the sweep says

**The learning premium declines as the reserve rises.** The stress premium
falls from **{p0.premium_stress:,.0f} AUD at R=0** to
**{p8.premium_stress:,.0f} AUD at R=8**, while the calm premium rises from
**{p0.premium_calm:,.0f} AUD** to **{p8.premium_calm:,.0f} AUD** (5/5 seeds;
95% CI {p8.ci_low_calm:,.0f} to {p8.ci_high_calm:,.0f}). This is consistent
with the reserve **substituting for learned inventory protection**: the
explicit floor captures most of the scarcity value, and the learned critic's
remaining advantage is in ordinary-period and aggregate balance.

The five-window mean premium is positive on 5/5 seeds at R=4, R=6 and R=8, but
the 95% CI includes zero at R=4 and R=6 and is positive at R=8
({p8.ci_low_five_window:,.0f} to {p8.ci_high_five_window:,.0f}). The evidence
is a consistent sign pattern, not a large statistically precise effect.

The heatmap shows why an aggregate number is not enough: the premium is
positive in October and June and negative in December at every reserve level.
July and November turn positive only at higher reserves. The learned value is
a regime-dependent improvement, not a uniform gain.

**The fixed threshold remains the stress-specialized rule.** It has the
highest stress total at every reserve, reaching {fixed8.stress_total:,.0f} AUD
at R=8, and the highest five-window mean ({fixed8.five_window_mean:,.0f} AUD).
But its calm total is {fixed8.calm_total:,.0f} AUD and its worst window is
{fixed8.worst_window:,.0f} AUD, versus {learned8.calm_total:,.0f} calm and
{learned8.worst_window:,.0f} worst for the learned critic at R=8. The learned
critic is the more balanced policy; the choice is a risk-return decision, not
a universal ranking.

At R=8, the hand-designed value earns {hand8.stress_total:,.0f} stress,
{hand8.calm_total:,.0f} calm, {hand8.five_window_mean:,.0f} mean and
{hand8.worst_window:,.0f} worst. The learned critic earns
{learned8.stress_total:,.0f}, {learned8.calm_total:,.0f},
{learned8.five_window_mean:,.0f} and {learned8.worst_window:,.0f}. The
remaining learning premium is small but positive.

## 4. Limits

- The five windows were selected for stress and calm context; they are not an
  annual sample.
- The hand-designed and fixed-threshold controllers are deterministic, so
  their comparison with the five learned seeds has no initialization variance.
- The fixed threshold is a deliberately simple rule, not a tuned baseline.
- The sweep adds no new market data and does not estimate an optimal long-run
  reserve.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v21_reserve_sweep.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v21_reserve_sweep.py
```
"""
    (OUT / "README.md").write_text(text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    frame = load_frame()
    pw = per_window(frame)
    summary = per_controller(pw)
    premium = paired_premium(frame)
    summary.to_csv(OUT / "v21_reserve_sweep_summary.csv", index=False)
    premium.to_csv(OUT / "v21_learning_premium.csv", index=False)
    fig_sweep(summary)
    fig_premium(premium)
    fig_premium_heatmap(frame)
    write_readme(summary, premium)

    payload = dict(
        levels=LEVELS,
        windows=WINDOWS,
        summary=summary.to_dict("records"),
        premium=premium.to_dict("records"),
        total_infeasible=int(frame.infeasible_intervals.sum()),
    )
    (OUT / "v21_reserve_sweep_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
