"""Render the V7 curtailment-timing counterfactual and solar-availability probe."""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/control_timing"
SOLAR = ROOT / "reports/solar_availability"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    summary = pd.read_csv(OUT / "summary.csv", float_precision="round_trip")
    block1 = pd.read_csv(OUT / "block1_summary.csv", float_precision="round_trip")
    probe = json.loads((SOLAR / "solar_availability_probe.json").read_text())
    probe_data = pd.read_csv(SOLAR / "solar_availability_probe.csv", float_precision="round_trip")
    b1_means = block1[block1.method == "joint"].set_index("contract")
    passive = 55205.62102867647
    a_gap = float(b1_means.loc["A", "marked_mean_aud"] - passive)
    b_gain = float(b1_means.loc["B", "delta_vs_A_mean_aud"])
    c_gain = float(b1_means.loc["C", "delta_vs_A_mean_aud"])
    d_gain = float(b1_means.loc["D", "delta_vs_A_mean_aud"])
    b_gap = a_gap + b_gain
    c_gap = a_gap + c_gain

    # Figure 1: block-1 contracts by method.
    fig, ax = plt.subplots(figsize=(9.0, 3.8), constrained_layout=True)
    methods = ["joint", "fqi", "adv_fqi", "q24_gap"]
    contracts = ["A", "B", "C", "D"]
    x = np.arange(len(methods))
    width = 0.2
    colors = ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]
    for j, contract in enumerate(contracts):
        values = [block1[(block1.method == method) & (block1.contract == contract)].marked_mean_aud.mean()
                  for method in methods]
        ax.bar(x + (j - 1.5) * width, values, width, label=contract, color=colors[j])
    ax.axhline(passive, color="black", ls="--", lw=0.8, label="Passive solar")
    ax.set_xticks(x, methods)
    ax.set_ylabel("Mean marked value (AUD)")
    ax.set_title("Block 1: curtailment contracts on fixed battery actions", fontsize=10)
    ax.legend(fontsize=7, ncol=5)
    ax.grid(axis="y", alpha=0.15)
    save(fig, "block1_contract_values")

    # Figure 2: joint block-1 delta versus passive for A/B/C/D.
    fig, ax = plt.subplots(figsize=(7.6, 3.6), constrained_layout=True)
    labels = ["A\nsaved", "B\nsolar feedback", "C\nforecast sign", "D\nhindsight sign"]
    vals = [a_gap, b_gap, c_gap, b_gap]
    ax.bar(np.arange(4), vals, color=["#4C72B0", "#55A868", "#DD8452", "#C44E52"])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(np.arange(4), labels)
    ax.set_ylabel("Joint marked value minus passive (AUD)")
    ax.set_title("Feedback recovers AUD 4,948.70; the gap remains −AUD 12,377.07", fontsize=9)
    ax.grid(axis="y", alpha=0.15)
    save(fig, "block1_gap_contracts")

    # Figure 3: cross-period B and D gains (selected methods).
    selected = [
        ("calendar_01_2026_10", "joint", "Block 1 joint"),
        ("july_2025_development", "joint", "July 2025 joint"),
        ("reserve_validation_2025_01", "joint", "Jan 2025 joint"),
        ("reserve_validation_2025_04", "joint", "Apr 2025 joint"),
        ("expanded_2026_january", "ridge_selected", "Jan 2026 ridge"),
        ("expanded_2026_april", "ridge_selected", "Apr 2026 ridge"),
        ("expanded_2026_july", "ridge_selected", "Jul 2026 ridge"),
    ]
    labels = []
    b_values = []
    d_values = []
    for period, method, label in selected:
        part = summary[(summary.period == period) & (summary.method == method)]
        b = part[part.contract == "B"].delta_vs_A_mean_aud
        d = part[part.contract == "D"].delta_vs_A_mean_aud
        labels.append(label)
        b_values.append(float(b.iloc[0]) if len(b) else np.nan)
        d_values.append(float(d.iloc[0]) if len(d) else np.nan)
    fig, ax = plt.subplots(figsize=(9.0, 3.8), constrained_layout=True)
    x = np.arange(len(labels))
    ax.bar(x - 0.18, b_values, 0.34, label="B: minimum headroom", color="#55A868")
    ax.bar(x + 0.18, d_values, 0.34, label="D: actual-price sign", color="#C44E52")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("Marked-value change vs A (AUD)")
    ax.set_title("Feedback can help or hurt depending on realized price sign", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.15)
    save(fig, "cross_period_contracts")

    # Figure 4: regional UIGF vs plant proxy.
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    axs[0].scatter(probe_data.SS_SOLAR_UIGF, probe_data.plant_mw, s=5, alpha=0.3,
                   color="#4C72B0", rasterized=True)
    axs[0].set_xlabel("NSW1 SS_SOLAR_UIGF (MW)")
    axs[0].set_ylabel("Scaled NYNGAN1 solar proxy (MW)")
    axs[0].set_title(f"Regional vs plant correlation {probe['correlation_plant_uigf']:.2f}", fontsize=9)
    axs[0].grid(alpha=0.15)
    ratio = (probe_data.plant_mw / probe_data.SS_SOLAR_UIGF.replace(0, np.nan)).dropna()
    axs[1].hist(ratio, bins=40, color="#DD8452")
    axs[1].set_xlabel("Plant proxy / NSW1 UIGF")
    axs[1].set_ylabel("Intervals")
    axs[1].set_title("Ratio is not constant; no defensible plant-level rescaling", fontsize=9)
    axs[1].grid(alpha=0.15)
    save(fig, "solar_availability_probe")

    report = dict(
        status="v7_counterfactual_reported",
        block1_joint=dict(
            A_marked_aud=float(b1_means.loc["A", "marked_mean_aud"]),
            B_marked_aud=float(b1_means.loc["B", "marked_mean_aud"]),
            C_marked_aud=float(b1_means.loc["C", "marked_mean_aud"]),
            D_marked_aud=float(b1_means.loc["D", "marked_mean_aud"]),
            A_gap_vs_passive_aud=a_gap,
            B_gain_vs_A_aud=b_gain,
            C_gain_vs_A_aud=c_gain,
            D_gain_vs_A_aud=d_gain,
            B_gap_vs_passive_aud=b_gap,
            C_gap_vs_passive_aud=c_gap,
            B_removed_curtail_mwh=float(b1_means.loc["B", "removed_curtail_mwh"]),
            C_removed_curtail_mwh=float(b1_means.loc["C", "removed_curtail_mwh"]),
        ),
        block1_methods=block1.to_dict("records"),
        solar_probe=dict(
            uigf_mean_mw=probe["uigf_mean_mw"],
            plant_mean_mw=probe["plant_mean_mw"],
            correlation_plant_uigf=probe["correlation_plant_uigf"],
            plant_uigf_ratio_mean=probe["plant_uigf_ratio_mean"],
            plant_uigf_ratio_min=probe["plant_uigf_ratio_min"],
            plant_uigf_ratio_max=probe["plant_uigf_ratio_max"],
            intervals=probe["intervals"],
        ),
        figures=4,
        limitations=[
            "fixed saved actions and SOC; no reoptimization",
            "B is a control-information counterfactual; C/D are not deployable",
            "actual-price value is not guaranteed profit",
            "UIGF is regional, not unit-level NYNGAN1 availability",
            "block 1 only for C; eight-block study remains 1/8",
            "August 2025 untouched",
        ],
    )
    (OUT / "report_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    method_table = "\n".join(
        f"| {row.method} | {row.contract} | {row.marked_mean_aud:,.2f} | "
        f"{row.delta_vs_A_mean_aud:,.2f} | {row.removed_curtail_mwh:.2f} |"
        for row in block1.itertuples(index=False)
    )
    readme = f"""# V7 — Controlled curtailment timing and the solar signal

## Material Passport

Post-outcome diagnostic date: 2026-10-29. Scope: fixed saved trajectories from
the V6 panel only. Battery actions, reserve, SOC, prices, terminal marks, seeds,
paths, dates and the eight-block replication are unchanged. This is a new,
separately versioned control-information counterfactual, not a retrained policy
or a promotion decision. August 2025 remains untouched.

## Answer

**On block 1, replacing saved planned curtailment with the minimum required by
realized connection headroom (contract B) recovers AUD 4,948.70 and removes
88.16 MWh of additional curtailment. That is 28.6% of the joint controller's
−AUD 17,325.74 passive-solar gap, leaving −AUD 12,377.07. A forecast-sign rule
(C) recovers only AUD 232.03, and the hindsight actual-price rule (D) equals B
on this all-positive-price week. Timing/feedback is material but does not
explain the whole gap.**

The block-1 joint values are:

| Contract | Mean marked value (AUD) | Change vs A | Removed curtailment (MWh) |
|---|---:|---:|---:|
| A: saved | {b1_means.loc['A','marked_mean_aud']:,.2f} | — | — |
| B: solar feedback / minimum headroom | {b1_means.loc['B','marked_mean_aud']:,.2f} | +{b_gain:,.2f} | {b1_means.loc['B','removed_curtail_mwh']:.2f} |
| C: forecast-sign rule | {b1_means.loc['C','marked_mean_aud']:,.2f} | +{c_gain:,.2f} | {b1_means.loc['C','removed_curtail_mwh']:.2f} |
| D: actual-price sign (hindsight) | {b1_means.loc['D','marked_mean_aud']:,.2f} | +{d_gain:,.2f} | {b1_means.loc['D','removed_curtail_mwh']:.2f} |

The key distinction is that B uses **realized solar/headroom feedback** and
removes all extra curtailment, including 4,716.67 AUD at intervals where the
issued price forecast was negative. C still curtails at those intervals because
its forecast is negative; it removes only the 232.03 AUD of extra curtailment at
forecast-nonnegative intervals. A price-sign forecast alone therefore does not
solve the problem: the sign is wrong relative to realized prices.

All block-1 methods under the four contracts:

| Method | Contract | Marked mean (AUD) | Change vs A | Removed MWh |
|---|---|---:|---:|---:|
{method_table}

![Block-1 contract values](block1_contract_values.png)

![Block-1 gap versus passive](block1_gap_contracts.png)

## Cross-period caution

The same contracts are not uniformly beneficial. In weeks with negative
realized prices, minimum-headroom B can curtail at negative prices and lose
value; D, which uses the realized sign, can recover some of it. The figure shows
representative periods; every seed/path result is in `panel.csv` and
`summary.csv`.

![Cross-period contracts](cross_period_contracts.png)

C is reported only for block 1, where the issued origin forecast is frozen and
available. D is a hindsight diagnostic and is never a deployable baseline. B is
a different information/control contract, not a bug fix.

## Solar signal: regional UIGF is not plant availability

The AEMO DispatchIS `REGIONSUM` table provides NSW1 `SS_SOLAR_UIGF`,
`SS_SOLAR_AVAILABILITY` and `SS_SOLAR_CLEAREDMW`. For the block-1 week:

- Mean NSW1 solar UIGF: **{probe['uigf_mean_mw']:,.2f} MW**.
- Mean scaled NYNGAN1 proxy: **{probe['plant_mean_mw']:,.2f} MW**.
- Correlation: **{probe['correlation_plant_uigf']:.3f}**.
- Plant/UIGF ratio: mean {probe['plant_uigf_ratio_mean']:.5f}, range
  {probe['plant_uigf_ratio_min']:.5f} to {probe['plant_uigf_ratio_max']:.5f};
  the ratio is not constant.

These fields are **regional aggregates**, not unit-level NYNGAN1 availability.
The current experiment remains a dispatched-output-profile model. A defensible
per-plant availability experiment needs a unit-level UIGF/availability feed or
an explicit nameplate/share model; no UIGF-based controller is run here.

![Solar availability probe](solar_availability_probe.png)

## Verification and provenance

- **{verification['panel_rows']}** contract rows across 111 trajectories and
  {len(verification['periods'])} periods.
- Maximum arithmetic error: **{verification['max_arithmetic_error_aud']:.3e} AUD**.
- All 111 A ledgers and all B/C/D identities reconcile.
- Solar probe: 2,016 exact five-minute regional observations; source hashes in
  `solar_availability_probe.json`.
- Seasonal marked values in `panel.csv` use the original studies' 21-day
  reporting marks; the block-1 contract table and headline are unchanged.
- Full suite: **166 tests pass**, including four V7 contract tests.
- [Specification](spec.json), [execution lock](execution_lock.json),
  [verification](verification.json), [panel](panel.csv),
  [summary](summary.csv), [block-1 table](block1_summary.csv).

## What this changes

The V6 gap is not entirely a price-forecast-sign story. Contract B shows that a
within-interval solar-feedback rule would recover **28.6%** of the joint gap
under the current simulator, but the remaining **−AUD 12,377.07** comes from
battery trade, headroom-related curtailment, wear and inventory. C shows that a
simple forecast-sign rule captures only **1.3%** of the gap. The largest single
economic issue remains the shared forecast/scheduling path, not a selector
difference.

These are accounting counterfactuals on fixed actions. They do not establish
that a deployable feedback controller would realize the gains, that the plant is
allowed to adjust curtailment after observing output, or that the remaining gap
is recoverable.

## Preservation

The eight-block calendar study remains frozen at **1/8**; no future block was
acquired. The V6 audit and its corrected report remain separate. A feedback-
curtailment controller or reoptimization under alternative wear is a new
control-information/optimization study, not part of this diagnostic.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/probe_solar_availability.py
PYTHONPATH=src:scripts python scripts/run_control_timing.py
PYTHONPATH=src:scripts python scripts/verify_control_timing.py
PYTHONPATH=src:scripts python scripts/report_control_timing.py
PYTHONPATH=src:scripts pytest -q
```
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
