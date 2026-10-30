"""Render the V6 economic-consistency audit without selecting a policy."""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/economic_consistency"
COLORS = ["#0072B2", "#CC79A7", "#009E73", "#D55E00", "#E69F00"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    correction = json.loads((OUT / "forecast_conditional_correction.json").read_text())
    mark_correction = json.loads((OUT / "seasonal_mark_correction.json").read_text())
    neg = correction["forecast_negative_subset"]
    ext = correction["extra_curtailment_subset"]
    panel = pd.read_csv(OUT / "panel.csv", float_precision="round_trip")
    summary = pd.read_csv(OUT / "summary.csv", float_precision="round_trip")
    forecast = pd.read_csv(OUT / "forecast_diagnostic.csv", float_precision="round_trip")
    wear = pd.read_csv(OUT / "wear_summary.csv", float_precision="round_trip")
    b1 = panel[(panel.period == "calendar_01_2026_10") & (panel.method == "joint") & (panel.path == 1701)].iloc[0]
    b1_methods = panel[panel.period == "calendar_01_2026_10"].groupby("method").delta_aud.mean()
    b1_forecast = forecast[(forecast.method == "joint") & (forecast.path == 1701)].iloc[0]
    b1_wear = wear[(wear.period == "calendar_01_2026_10") & (wear.method == "joint")]

    # Figure 1: block-1 waterfall.
    fig, ax = plt.subplots(figsize=(9.2, 4.0), constrained_layout=True)
    labels = ["Passive\nsolar", "Battery\ntrade", "Curtailment", "Reserve\nactivation",
              "Reserve\ncapacity", "Wear", "Terminal", "Marked\nvalue"]
    values = [b1.passive_aud, b1.battery_trade_aud, b1.curtail_effect_aud,
              b1.activation_aud, b1.capacity_aud, b1.wear_aud, b1.terminal_aud,
              b1.marked_aud]
    cumulative = [0.0]
    for value in values[:-1]:
        cumulative.append(cumulative[-1] + float(value))
    colors = ["#4C72B0", "#C44E52", "#C44E52", "#55A868", "#55A868", "#8172B2", "#64B5CD", "#333333"]
    for i, (label, value) in enumerate(zip(labels, values)):
        if i == 0:
            ax.bar(i, value, color=colors[i], width=0.65)
        elif i == len(values) - 1:
            ax.bar(i, value, color=colors[i], width=0.65)
        else:
            ax.bar(i, value, bottom=cumulative[i], color=colors[i], width=0.65)
        ax.text(i, (cumulative[i] if 0 < i < len(values) - 1 else value) +
                (abs(value) * 0.02 + 120), f"{value:,.0f}", ha="center", fontsize=7)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylabel("AUD")
    ax.set_title("Block 1 joint MPC minus passive solar: AUD 37,880 vs AUD 55,206", fontsize=10)
    ax.grid(axis="y", alpha=0.15)
    save(fig, "waterfall_block1_joint")

    # Figure 2: delta vs passive by period and method.
    fig, ax = plt.subplots(figsize=(9.5, 4.2), constrained_layout=True)
    periods = summary.period.drop_duplicates().tolist()
    offsets = {period: i for i, period in enumerate(periods)}
    for j, method in enumerate(summary.method.drop_duplicates()):
        part = summary[summary.method == method]
        x = [offsets[p] + (j - 1.5) * 0.08 for p in part.period]
        ax.scatter(x, part.delta_aud, s=24, alpha=0.7, label=method, color=COLORS[j % len(COLORS)])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(range(len(periods)), periods, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Mean marked value minus passive solar (AUD)")
    ax.set_title("Only the fresh October block has a negative period/method mean", fontsize=10)
    ax.legend(fontsize=6, ncol=2)
    ax.grid(axis="y", alpha=0.15)
    save(fig, "panel_delta_vs_passive")

    # Figure 3: block-1 curtailment split and extra value.
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    axs[0].bar(["Passive\nonly", "Headroom", "Extra\nplanned", "Total"],
               [b1.curtail_passive_mwh, b1.curtail_headroom_mwh,
                b1.curtail_extra_mwh, b1.curtail_total_mwh],
               color=["#4C72B0", "#DD8452", "#C44E52", "#55A868"])
    axs[0].set_ylabel("MWh in the test week")
    axs[0].set_title("Curtailment split", fontsize=9)
    axs[0].grid(axis="y", alpha=0.15)
    axs[1].bar(["At forecast\nnegative", "At forecast\nnonnegative"],
               [b1_forecast.extra_mwh_forecast_negative,
                b1_forecast.extra_mwh_forecast_nonnegative],
               color=["#C44E52", "#55A868"])
    axs[1].set_ylabel("Additional planned curtailment (MWh)")
    axs[1].set_title("Where the extra curtailment occurs", fontsize=9)
    axs[1].grid(axis="y", alpha=0.15)
    save(fig, "curtailment_split")

    # Figure 4: issued vs realized price, colored by extra curtailment.
    frame = pd.read_csv(ROOT / "reports/mechanism_replication/calendar_01/market.csv").iloc[6048:].reset_index(drop=True)
    traj = pd.read_csv(ROOT / "reports/mechanism_replication/calendar_01/joint_1701_trajectory.csv")
    with np.load(ROOT / "reports/mechanism_replication/calendar_01/forecast.npz") as z:
        points = z["points"]
    fc = points[:, 0, 0]
    actual = frame.RRP.to_numpy(float)
    head = np.maximum(frame.solar_mw.to_numpy(float) + traj.discharge_mw.to_numpy(float)
                      - traj.charge_mw.to_numpy(float) + traj.enabled_reserve_mw.to_numpy(float) - 15.0, 0.0)
    extra = np.maximum(traj.curtailed_mw.to_numpy(float) - head, 0.0)
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    ax.scatter(fc[extra <= 1e-9], actual[extra <= 1e-9], s=8, alpha=0.35,
               color="#4C72B0", label="No extra curtailment", rasterized=True)
    ax.scatter(fc[extra > 1e-9], actual[extra > 1e-9], s=16, alpha=0.8,
               color="#C44E52", label="Extra planned curtailment", rasterized=True)
    ax.axvline(0, color="gray", lw=0.8)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Issued current energy-price forecast (AUD/MWh)")
    ax.set_ylabel("Realized energy price (AUD/MWh)")
    ax.set_title("Block 1: extra curtailment clusters where forecast prices are negative but actual prices are positive", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.15)
    save(fig, "forecast_price_and_curtailment")

    # Figure 5: block-1 wear sensitivity.
    fig, ax = plt.subplots(figsize=(8.2, 3.8), constrained_layout=True)
    for color, (method, part) in zip(COLORS, b1_wear.groupby("method")):
        ax.plot(part.wear_rate_aud_mwh, part.delta_vs_passive_aud, marker="o", label=method, color=color)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Uniform wear rate (AUD/MWh throughput; accounting-only)")
    ax.set_ylabel("Marked value minus passive solar (AUD)")
    ax.set_title("Higher wear worsens the block-1 gap; the gap already exists at AUD 1/MWh", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.15)
    save(fig, "wear_sensitivity")

    report = dict(
        status="posthoc_economic_audit_reported",
        block1_joint_path_1701={k: float(b1[k]) for k in (
            "passive_aud", "marked_aud", "delta_aud", "battery_trade_aud",
            "curtail_effect_aud", "activation_aud", "capacity_aud", "wear_aud",
            "terminal_aud", "curtail_total_mwh", "curtail_headroom_mwh",
            "curtail_extra_mwh", "extra_curtail_value_aud", "equivalent_full_cycles")},
        block1_method_deltas={k: float(v) for k, v in b1_methods.items()},
        negative_periods=sorted(panel.groupby("period").delta_aud.mean().loc[lambda x: x < 0].index.tolist()),
        mark_correction=mark_correction,
        block1_forecast=dict(
            price_mae_aud_mwh=float(b1_forecast.price_mae_aud_mwh),
            price_rmse_aud_mwh=float(b1_forecast.price_rmse_aud_mwh),
            solar_mae_mw=float(b1_forecast.solar_mae_mw),
            extra_mwh_forecast_negative=float(b1_forecast.extra_mwh_forecast_negative),
            extra_value_forecast_negative_aud=float(b1_forecast.extra_value_forecast_negative_aud),
            intervals_forecast_negative=int(b1_forecast.intervals_forecast_negative),
            forecast_negative_subset=neg,
            extra_curtailment_subset=ext,
            correction=correction,
        ),
        wear_rates=list(wear.wear_rate_aud_mwh.drop_duplicates()),
        validation=verification,
        figures=5,
        limitations=[
            "post-outcome arithmetic audit, not a new policy test",
            "passive solar is a benchmark, not a deployable strategy",
            "extra curtailment value is not guaranteed recoverable profit",
            "price-forecast association is descriptive, not a causal intervention",
            "one market week and overlapping periods",
            "August 2025 remains untouched",
        ],
    )
    (OUT / "report_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    method_table = "\n".join(
        f"| {method} | {value:,.2f} |" for method, value in b1_methods.items()
    )
    period_table = "\n".join(
        f"| {period} | {row.delta_aud:,.2f} |"
        for period, row in summary.groupby("period").delta_aud.mean().reset_index().set_index("period").iterrows()
    )
    selected = [
        ("calendar_01_2026_10", "joint", 1701, "Oct 2026 fresh"),
        ("july_2025_development", "joint", 1701, "July 2025 joint"),
        ("reserve_validation_2025_01", "joint", 1701, "Jan 2025 joint"),
        ("reserve_validation_2025_04", "joint", 1701, "Apr 2025 joint"),
        ("expanded_2026_january", "ridge_selected", 0, "Jan 2026 ridge"),
        ("expanded_2026_april", "ridge_selected", 0, "Apr 2026 ridge"),
        ("expanded_2026_july", "ridge_selected", 0, "Jul 2026 ridge"),
    ]
    component_rows = []
    for period, method, path, label in selected:
        row = panel[(panel.period == period) & (panel.method == method)
                    & (panel.path == path)].iloc[0]
        component_rows.append(
            f"| {label} | {row.passive_aud:,.0f} | {row.battery_trade_aud:,.0f} | "
            f"{row.curtail_effect_aud:,.0f} | {row.activation_aud:,.0f} | "
            f"{row.capacity_aud:,.0f} | {row.wear_aud:,.0f} | {row.terminal_aud:,.0f} | "
            f"{row.delta_aud:,.0f} |"
        )
    component_table = "\n".join(component_rows)
    wear_table = "\n".join(
        f"| {rate:.0f} | {part.delta_vs_passive_aud.iloc[0]:,.2f} |"
        for rate, part in b1_wear.groupby("wear_rate_aud_mwh")
    )
    readme = f"""# Economic consistency and control-mechanism audit

## Material Passport

Post-outcome audit date: 2026-10-29. Scope: existing saved trajectories only.
No policy, forecast, seed, path, activation path, market date or frozen
eight-block result was changed. The eight-block replication remains **1/8**.
This audit was motivated by the V6 review and is explicitly descriptive; it is
not a new policy experiment or a promotion decision. August 2025 remains
untouched.

**Reporting correction (V7).** The original V6 README said the 82
forecast-negative intervals averaged AUD 10.98 forecast and AUD 61.80 realized.
Those values belong to the 129-interval *extra-curtailment* subset, not the
82-interval forecast-negative subset. The underlying audit values are unchanged.
Corrected values are in
[forecast_conditional_correction.json](forecast_conditional_correction.json);
the pre-correction README is preserved as
[README_v6_pre_v7.md](README_v6_pre_v7.md).

**Seasonal mark correction (V7.1).** The first V6 panel used the 14-day
first-4032 median for the expanded 2026 seasonal weeks. Those studies report the
21-day train+validation median (`report_value_aud_mwh`). January changes by
AUD 0.00011/MWh, April by +AUD 2.35/MWh and July by +AUD 3.11/MWh. Block 1,
July 2025 and the reserve-validation weeks are unchanged. Pre-mark-fix outputs
are preserved in git history at `9dbf854`; corrected values are in
[seasonal_mark_correction.json](seasonal_mark_correction.json).

## Answer

**The block-1 joint controller earned AUD 37,879.88 versus AUD 55,205.62 for a
passive-solar reference, a gap of −AUD 17,325.74. The gap is dominated by
curtailment, and the additional planned curtailment occurs when the issued price
forecast is negative while actual prices are positive. The October block is the
only evaluated period/method mean with a negative passive gap; July 2025 and the
seasonal reserve/energy studies beat passive solar.**

This does not establish that the passive strategy is deployable or that the gap
is recoverable by a simple controller change. It does identify a concrete
forecast/scheduling mechanism that is much larger than the differences between
the learned selectors.

## Block-1 waterfall (joint MPC, path 1701)

| Component | AUD |
|---|---:|
| Passive solar reference | 55,205.62 |
| Battery charging/discharging energy cash | −5,725.91 |
| Curtailment effect relative to passive | −11,280.60 |
| Reserve activation energy cash | +126.11 |
| Reserve capacity payments | +8.19 |
| Modeled wear | −957.27 |
| Terminal inventory adjustment | +503.73 |
| **Joint marked value** | **37,879.88** |
| **Difference from passive** | **−17,325.74** |

The components reconcile to the saved trajectory within 1e-7 AUD. The same
waterfall for learned families gives block-1 deltas:

| Family | Mean difference vs passive (AUD) |
|---|---:|
{method_table}

The fixed joint controller is the best of the four on this block; the Q24 ranker
is the worst. That ordering is separate from the larger passive gap.

![Block-1 waterfall](waterfall_block1_joint.png)

## Curtailment diagnosis

The joint trajectory curtails **221.09 MWh** over the test week. Of this,
**132.93 MWh** is required by the realized connection headroom and
**88.16 MWh** is additional planned curtailment beyond headroom. Passive solar
would have curtailed **45.96 MWh**. The additional curtailment is worth
**AUD 4,948.70** at actual prices; this is a counterfactual solar-revenue loss,
not guaranteed recoverable profit.

The additional curtailment is concentrated where the issued current price
forecast is negative:

- **84.95 MWh** and **AUD 4,716.67** at forecast-negative intervals.
- **3.21 MWh** and **AUD 232.03** at forecast-nonnegative intervals.
- The **{neg['count']} forecast-negative intervals** have a mean issued price of
  **−AUD {abs(neg['forecast_mean_aud_mwh']):.2f}/MWh** and a mean realized price of
  **AUD {neg['actual_mean_aud_mwh']:.2f}/MWh** (bias −AUD {abs(neg['bias_aud_mwh']):.2f}/MWh).
- The **{ext['count']} intervals with additional curtailment** have a mean issued
  forecast of **AUD {ext['forecast_mean_aud_mwh']:.2f}/MWh** and a mean realized
  price of **AUD {ext['actual_mean_aud_mwh']:.2f}/MWh**; {neg['count']} of the
  {ext['count']} are forecast-negative.
- The test week has **no energy price above AUD 1,000/MWh** (maximum 202.37;
  R6 maximum 0.20). Actual prices are all positive.

Price-forecast errors are much larger than solar-forecast errors:
**MAE 28.18 / RMSE 35.87 AUD/MWh** for energy price versus
**MAE 0.82 / RMSE 1.68 MW** for solar. The controller is behaving consistently
with its forecast—curtailing solar and charging when it expects negative
prices—but the forecast is wrong about realized prices. This points to a
forecasting/scheduling mismatch, not an executor-curtailment clipping bug.

![Curtailment split](curtailment_split.png)

![Forecast price and curtailment](forecast_price_and_curtailment.png)

## Is October unusual?

Period mean across included methods of marked value minus passive solar:

| Period | Mean delta (AUD) |
|---|---:|
{period_table}

Only `calendar_01_2026_10` has a negative period/method mean. July 2025 beats
passive by roughly AUD 12.5k for joint and learned families; January and April
2025 reserve-validation means are positive; the 2026 seasonal energy-only
controllers are positive. October is therefore an unusual week under this
benchmark, not a universal property of the controller library.

The panel includes overlapping July periods and different controller classes;
the period means are descriptive and not independent market blocks.

Representative component waterfalls across periods (AUD):

| Period/controller | Passive | Battery | Curtail | Activation | Capacity | Wear | Terminal | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{component_table}

The block-1 joint row is the anomaly; the other representative rows have
positive passive gaps. The component columns are signed contributions to
marked-minus-passive.

![Delta versus passive by period](panel_delta_vs_passive.png)

## Cycling and wear sensitivity

The block-1 joint trajectory has **957.27 MWh** of charge, discharge and
activation throughput, or **23.93 equivalent full cycles per week**
(957.27 / (2 × 20 MWh)). Modeled wear at AUD 1/MWh is AUD 957.27.

Accounting-only wear sensitivity on fixed actions:

| Wear rate (AUD/MWh) | Block-1 joint delta vs passive (AUD) |
|---:|---:|
{wear_table}

The block-1 gap exists at the original AUD 1/MWh wear rate and widens at higher
rates. Wear is not the cause of the gap; it is a secondary sensitivity. This
calculation changes accounting only, not actions or SOC.

![Wear sensitivity](wear_sensitivity.png)

## Strict control validation

The independent validator checks finite controls, nonnegative charge/discharge/
reserve, binary mode, power/energy/reserve headroom, connection limits and
curtailment-fraction bounds. All **{len(verification['periods'])} periods /
{verification['panel_trajectories']} saved trajectories** pass. The production
executor still clips curtailment fractions; the audit test documents this latent
risk without changing the frozen executor or any prior source hash. A strict
wrapper or a future executor version must be introduced as a new source-locked
change, not retrofitted into old results.

## Verification and provenance

- {verification['source_hashes_checked']} frozen source hashes checked.
- Maximum panel reconstruction error: **0 AUD** for passive, marked, delta,
  curtailment, extra curtailment, wear and throughput.
- Maximum forecast-diagnostic error: **0 AUD/MW**.
- Maximum wear sensitivity error: **1.46e−11 AUD**.
- All {verification['panel_trajectories']} trajectories reconcile; all strict
  control checks pass. The full suite passes **162 tests**, including five new
  economic-consistency tests.
- [Specification](spec.json), [execution lock](execution_lock.json),
  [verification](verification.json), [panel](panel.csv),
  [period summary](summary.csv), [curtailment panel](curtailment_panel.csv),
  [forecast diagnostic](forecast_diagnostic.csv),
  [wear sensitivity](wear_sensitivity.csv).

## Preservation and next step

The eight-block calendar study remains frozen at **1/8** completed. This audit
does not change its runner, verifier, dates, policies or primary analysis, and
does not acquire future blocks early. A feedback-curtailment model or a
reoptimization under different wear would be a **new control-information
experiment**, not a harmless code refactor. The next confirmatory data step is
still block 2 after November 4, 2026.

The immediate paper implication is to add the economic-consistency audit as a
post-hoc diagnostic: the largest block-1 loss is a price-forecast/scheduling
gap relative to passive solar, not a selector difference. That qualifies the
algorithm comparison and prevents over-reading the −AUD 20/−AUD 69 selector
deltas as the main economic problem.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/audit_economic_consistency.py
PYTHONPATH=src:scripts python scripts/verify_economic_consistency.py
PYTHONPATH=src:scripts python scripts/report_economic_consistency.py
PYTHONPATH=src:scripts pytest -q
```

Use an isolated copy with an empty `reports/economic_consistency` directory.
The audit reads frozen trajectories and markets; it fits and selects nothing.
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
