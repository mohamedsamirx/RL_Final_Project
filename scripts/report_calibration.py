"""Report measurement correction, forecast quality and spike economics separately."""

import hashlib
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from report_expanded import markdown_table
from run_calibration import fit_model, load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/calibration"
LABELS = {
    "rule": "Validated rule",
    "point": "Point MPC",
    "fixed": "Fixed-bank risk MPC",
    "rolling": "Rolling-bank risk MPC",
    "ecc": "ECC-Q risk MPC",
    "oracle": "Hindsight",
}
ORDER = list(LABELS)


def main():
    assert (OUT / "COMPLETE.json").exists()
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    selected = json.loads((OUT / "selected.json").read_text())
    audit = json.loads((OUT / "verification.json").read_text())
    m = pd.read_csv(OUT / "metrics.csv")
    f = pd.read_csv(OUT / "forecast_scores.csv")
    variant = selected["calibration_variant"]
    val = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
    m["effective_risk_weight"] = np.where(
        m.kind.isin(["fixed", "rolling", "ecc"]), c["risk_weight"], 0.0
    )
    # Generic simulator call arguments are preserved in raw per-case metrics; expose
    # the actual solver penalty explicitly in the analysis table.
    m.to_csv(OUT / "metrics.csv", index=False)
    (OUT / "figures").mkdir(exist_ok=True)
    summary = []
    for (window, method, signal), group in f.groupby(["window", "variant", "signal"]):
        row = {"Window": window, "Method": method, "Signal": signal}
        for convention in c["interval_methods"]:
            part = group[group.interval_method == convention]
            row[convention + " coverage"] = float(
                np.average(part.coverage_75, weights=part.leads)
            )
        part = group[group.interval_method == c["primary_interval_method"]]
        row["Mean width"] = float(np.average(part.width, weights=part.leads))
        row["Empirical CRPS"] = float(np.average(part.crps, weights=part.leads))
        row["Normalized CRPS"] = float(
            np.average(part.normalized_crps, weights=part.leads)
        )
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "forecast_summary.csv", index=False)
    price_regimes = []
    event_rows = []
    all_event_snapshots = []
    for window in c["windows"]:
        name = window["name"]
        frame = load(name)
        test = frame.iloc[val:]
        price_regimes.append(
            {
                "Window": name,
                "Role": "event stress" if name == "december_stress" else "calendar",
                "Days": window["test_days"],
                "Negative intervals": int((test.RRP < 0).sum()),
                "Spikes >1000": int((test.RRP > 1000).sum()),
                "Min price": float(test.RRP.min()),
                "Max price": float(test.RRP.max()),
            }
        )
        for row in m[m.window == name].itertuples():
            tr = pd.read_csv(OUT / name / (row.kind + "_trajectory.csv"))
            spike = tr.price > 1000
            baseline = (
                tr.price * np.minimum(tr.solar_mw, c["battery"]["connection_mw"]) / 12
            )
            event_rows.append(
                {
                    "Window": name,
                    "Method": row.kind,
                    "Spike intervals": int(spike.sum()),
                    "Battery spike energy cash AUD": float(
                        ((tr.discharge_mw - tr.charge_mw) * tr.price / 12)[spike].sum()
                    ),
                    "Charging cost at spikes AUD": float(
                        (tr.charge_mw * tr.price / 12)[spike].sum()
                    ),
                    "Incremental spike cash AUD": float(
                        (tr.reward_aud - baseline)[spike].sum()
                    ),
                    "Other incremental cash AUD": float(
                        (tr.reward_aud - baseline)[~spike].sum()
                    ),
                    "Mean pre-spike energy MWh": float(
                        tr.loc[spike, "energy_before_mwh"].mean()
                    )
                    if spike.any()
                    else np.nan,
                    "Solar curtailed at spikes MWh": float(
                        tr.loc[spike, "curtailed_mw"].sum() / 12
                    ),
                }
            )
        if name == "december_stress":
            spike_indices = np.flatnonzero(frame.RRP.to_numpy()[val:] > 1000) + val
            for method in ["point", "fixed", "rolling", "ecc"]:
                model = fit_model(frame, c, "fixed" if method == "point" else method)
                points = model.point_cube(frame, val, len(frame))
                tr = pd.read_csv(OUT / name / (method + "_trajectory.csv"))
                for t in spike_indices:
                    point = points[t - val]
                    paths, _ = model.paths(point, t, frame.timestamp.iloc[t])
                    scenario = point[:1][None] if method == "point" else paths
                    record = tr.iloc[t - val]
                    all_event_snapshots.append(
                        {
                            "timestamp": str(frame.timestamp.iloc[t]),
                            "method": method,
                            "actual_price": record.price,
                            "point_first_price": point[0, 0],
                            "scenario_first_mean": float(scenario[:, 0, 0].mean()),
                            "scenario_price_min": float(scenario[:, :, 0].min()),
                            "scenario_price_max": float(scenario[:, :, 0].max()),
                            "energy_before_mwh": record.energy_before_mwh,
                            "charge_mw": record.charge_mw,
                            "discharge_mw": record.discharge_mw,
                            "curtail_fraction": record.curtail_fraction,
                        }
                    )
    regimes = pd.DataFrame(price_regimes)
    regimes.to_csv(OUT / "test_regimes.csv", index=False)
    events = pd.DataFrame(event_rows)
    events.to_csv(OUT / "event_attribution.csv", index=False)
    pd.DataFrame(all_event_snapshots).to_csv(
        OUT / "spike_decision_snapshots.csv", index=False
    )
    pivot = (
        m.pivot(index="kind", columns="window", values="net_value_aud")
        .reindex(ORDER)[[w["name"] for w in c["windows"]]]
        .rename(index=LABELS)
        .rename_axis("Controller")
        .reset_index()
    )
    increments = (
        m.pivot(index="kind", columns="window", values="incremental_value_aud")
        .reindex(ORDER)
        .rename(index=LABELS)
        .rename_axis("Controller")
        .reset_index()
    )
    downside = m[
        [
            "window",
            "kind",
            "daily_cvar_loss_75_aud",
            "worst_daily_incremental_aud",
            "throughput_mwh",
        ]
    ].copy()
    downside.kind = downside.kind.map(LABELS)
    stress = m[m.window == "december_stress"].set_index("kind")
    calendar = m[m.window != "december_stress"].groupby("kind").net_value_aud.sum()
    delta = float(
        stress.loc[variant, "net_value_aud"] - stress.loc["point", "net_value_aud"]
    )
    calendar_delta = float(calendar[variant] - calendar["point"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["#6b7280", "#2563eb", "#93c5fd", "#be123c", "#0f766e", "#a16207"]
    for ax, window in zip(axes, c["windows"]):
        part = m[m.window == window["name"]].set_index("kind").loc[ORDER]
        ax.bar(range(6), part.incremental_value_aud, color=colors)
        ax.set_xticks(
            range(6), ["Rule", "Point", "Fixed", "Rolling", "ECC-Q", "Oracle"]
        )
        ax.set_title(window["name"].replace("_", " "))
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Increment above passive solar, inventory-adjusted (AUD)")
    fig.tight_layout()
    fig.savefig(OUT / "figures/value_comparison.png", dpi=160)
    plt.close(fig)
    # Full two official event days, chosen from the external source rather than profits.
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    for method in ["rule", "point", "fixed", "rolling", "ecc"]:
        tr = pd.read_csv(OUT / "december_stress" / (method + "_trajectory.csv"))
        stamp = pd.to_datetime(tr.timestamp)
        mask = (stamp >= pd.Timestamp("2025-12-18 00:05:00+10:00")) & (
            stamp <= pd.Timestamp("2025-12-20 00:00:00+10:00")
        )
        tr = tr[mask]
        stamp = stamp[mask]
        if method == "point":
            axes[0].plot(stamp, tr.price, color="black", lw=0.8)
        axes[1].plot(stamp, tr.energy_before_mwh, label=LABELS[method], lw=0.8)
        axes[2].step(stamp, tr.discharge_mw - tr.charge_mw, where="mid", lw=0.8)
        baseline = (
            tr.price * np.minimum(tr.solar_mw, c["battery"]["connection_mw"]) / 12
        )
        axes[3].plot(stamp, (tr.reward_aud - baseline).cumsum(), lw=0.9)
    for ax, label in zip(
        axes,
        ["Price AUD/MWh", "Pre-action MWh", "Battery net MW", "Incremental cash AUD"],
    ):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[1].legend(ncol=3, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "figures/december_spike_actions.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    primary = summary[summary.Signal == "price"]
    for method in ["fixed", "rolling", "ecc"]:
        part = (
            primary[primary.Method == method]
            .set_index("Window")
            .loc[[w["name"] for w in c["windows"]]]
        )
        axes[0].plot(range(3), part["weibull coverage"], marker="o", label=method)
        axes[1].plot(range(3), part["Empirical CRPS"], marker="o", label=method)
    for ax in axes:
        ax.set_xticks(range(3), ["Dec stress", "June", "October"])
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].axhline(0.75, color="black", ls="--")
    axes[0].set_ylabel("Price coverage, same Weibull convention")
    axes[1].set_ylabel("Price empirical CRPS, AUD/MWh; lower better")
    fig.tight_layout()
    fig.savefig(OUT / "figures/forecast_quality.png", dpi=160)
    plt.close(fig)
    old = pd.read_csv(OUT / "old_coverage_audit.csv")
    old_price = old[old.signal == "price"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(old_price))
    ax.bar(
        x - 0.18,
        old_price.original_linear_coverage,
        0.36,
        label="Same old paths: linear",
    )
    ax.bar(x + 0.18, old_price.weibull_coverage, 0.36, label="Same old paths: Weibull")
    ax.axhline(0.75, color="black", ls="--", label="Nominal 75%")
    ax.set_xticks(x, ["May", "September"])
    ax.set_ylabel("Price coverage")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "figures/coverage_measurement_correction.png", dpi=160)
    plt.close(fig)
    selection = pd.read_csv(OUT / "validation_calibration_selection.csv")
    direction = "less" if delta < 0 else "more"
    calendar_direction = "less" if calendar_delta < 0 else "more"
    report = f"""# Causal calibration and a fresh price-spike stress test

Completed 2026-10-24. This study separates a measurement correction from actual
forecast changes and from economic performance. Prior trading results are retained.

## Main result

Validation selected **{variant}** by joint forecast empirical CRPS, without using
test revenue. On the externally documented December spike week, this selected
controller has inventory-adjusted value **AUD {stress.loc[variant, "net_value_aud"]:,.2f}**,
compared with **AUD {stress.loc["point", "net_value_aud"]:,.2f}** for point MPC:
**AUD {abs(delta):,.2f} {direction}**. On the separate 21 calendar test days, the selected
controller has AUD {calendar[variant]:,.2f}, versus point MPC AUD {calendar["point"]:,.2f}
(AUD {abs(calendar_delta):,.2f} {calendar_direction}).

**Calibration or forecast-score improvement is not evidence of better bidding.**
Both forecast quality and trading results are shown below. A negative incremental
battery value means the modeled controller reduced value relative to exporting
solar without a battery, even if its total solar-plus-battery cash remains positive.

## Correction to the preceding coverage interpretation

The prior 54–59% figures are numerically reproducible using default linear
quantiles of eight paths. However, a perfectly calibrated eight-member uniform
example has only 58.33% expected coverage with that endpoint convention. On the
SAME old forecasts, Weibull endpoints yield 76.09%/69.91% price coverage in
May/September. The earlier claim of severe undercoverage from those numbers alone
was overstated. [Full measurement audit](coverage_correction.md).

This is a change in interpretation and diagnostics, **not** an improvement to old
forecasts or trading decisions. The old report is annotated and the original is
preserved. Weibull here is a sample-quantile method, not a fitted distribution.
No distribution-free or time-series coverage theorem is claimed.

## Research and frozen protocol

[Research review](../../docs/research/calibration_review.md),
[protocol](../../docs/calibration_protocol.md), [configuration](../../configs/calibration.json).
ECC-Q is adapted from the primary ensemble-copula-coupling literature: marginal
quantiles i/(8+1) are reordered using sampled historical joint price/solar path
ranks. The rolling bank retains the latest 14 days of **completely matured** error
paths. At decision t, origin+72<=t is required. Future cached entries are filtered
out even during an earlier replay. Forecast weights remain frozen after 14 training
days; the initial error bank uses the next seven days.

Selection uses December 11–17 validation empirical CRPS, averaged over price and
solar after training-only standard-deviation normalization. This score concerns
the actual issued empirical distribution; no iid fair correction is used for
stratified ECC members. Risk weight remains 0.25 for all three scenario policies.
Rule quantiles selected on December validation are {selected["low_quantile"]:g}/
{selected["high_quantile"]:g}. All choices are frozen for all three tests.

{markdown_table(selection)}

The generic simulation call records its requested risk_weight argument in raw
per-case metadata; that argument is ignored by point/rule/oracle branches.
The aggregate metrics table adds effective_risk_weight explicitly: zero for those
three and 0.25 for fixed/rolling/ECC. No controller action changed in this clarification.

## Sampling and price regimes

{markdown_table(regimes)}

December 18–24 was selected from AEMO Q4 2025 Table 2 and corroborating AER reporting,
not from controller profits. It is an event-targeted retrospective stress week,
not a representative sample. June 1–14 and October 15–21 are fixed calendar tests.
New test dates are disjoint from the earlier 80-day and 28-day studies. No event
warning flag enters observations. This is a historical hindcast using a method
designed after prior research, not actual historical deployment.

## Economic outcomes: inventory-adjusted net value, AUD

{markdown_table(pivot)}

### Increment above passive solar, AUD

{markdown_table(increments)}

Each separate block starts with 10 MWh and carries energy continuously through
all its days. Daily marks use one pretest inventory value and telescope to the
block total. Do not pool the deliberately selected stress week with calendar
periods to estimate annual profitability or success frequencies.

### Daily empirical downside and throughput

{markdown_table(downside)}

CVaR75 is a descriptive mean over the worst quarter of observed incremental daily
losses, with fractional tail mass handled explicitly. Lower loss is better; a
negative value means positive incremental returns even across that quarter on
average. It is neither a maximum-loss constraint nor a population risk guarantee.

## Forecast quality, with matched conventions

{markdown_table(summary)}

CRPS is scored on the same eight-member empirical forecast for every method.
Coverage must be compared within the same endpoint convention. Width and coverage
alone can be improved by over-widening, so they do not replace proper scores.
Hourly origins have overlapping six-hour targets and are not independent trials.
A joint normalized-score improvement can be driven mainly by solar; inspect the
individual price and solar rows before calling it a price-forecast improvement.
Rank coupling does not establish multivariate extreme-event calibration.

## What happened during the spikes

Exact accounting by price regime is in event_attribution.csv. The event action
figure shows prices, pre-action stored energy, signed battery power and cumulative
incremental cash for the two externally identified event days. Spike snapshots
include the issued point/scenario first-step forecasts and scenario price ranges,
which were unavailable as realized prices when actions were chosen.

The financial difference may combine mean/bias changes, tail representation,
price/solar dependence, and conservative all-path feasibility. The latter can
curtail low-path solar to protect high-path headroom with a shared fraction.
This study does not isolate each of those mechanisms. It does isolate calibration
variants at the same risk weight, actuator, physics and information boundary.
Statistical price forecasts are not truncated to market limits in this matched
comparison; extreme forecast ranges are retained in the snapshots. All financial
accounting uses actual historical prices, not those forecast scenarios.

## Verification

Independent audit passed **{audit["controller_runs"]} controller/block results,
{audit["executed_intervals"]:,} executed intervals, {audit["archive_hashes"]} archive hashes**,
and **{audit["audited_maturity_records"]:,} error-access records**. Every recorded
latest target precedes its decision. Checks cover source fingerprints, validation
selection, test disjointness, battery dynamics, power/connection limits, cash,
inventory continuity, empirical CVaR and hindsight bounds. Unit tests reproduce
the finite-ensemble measurement effect, enforce maturation and future-input
invariance, and check ECC marginal quantiles and historical rank templates.

All hypothetical reserve income remains excluded. Solar is scaled dispatched
telemetry rather than unconstrained available sunlight. No live bid clearing,
direct RL training, emissions result or financial return guarantee is claimed.

## Research implication

Forecast scoring and calibration should be evaluated alongside the downstream
control objective. The stress case is evidence against assuming that a better
bulk distribution score and a CVaR penalty automatically protect battery value.
The next method comparison should separate decision-focused forecasting and
bounded feedback recourse from pure marginal calibration, with market-consistent
forecast support and new evaluation blocks. Preserve this negative stress result
as a benchmark rather than retuning until it disappears.

## Artifacts

- [Coverage interpretation correction](coverage_correction.md)
- [Unchanged old paths, two endpoint conventions](figures/coverage_measurement_correction.png)
- [Value above passive solar](figures/value_comparison.png)
- [December spike actions and incremental cash](figures/december_spike_actions.png)
- [Forecast quality](figures/forecast_quality.png)
- [Metrics](metrics.csv), [daily values](daily_values.csv), [forecast summary](forecast_summary.csv)
- [Spike decision snapshots](spike_decision_snapshots.csv), [event accounting](event_attribution.csv)
- [Frozen selection](selected.json), [independent verification](verification.json)
- [Source/runtime specification](run_spec.json), [reproduction guide](../../README.md)
"""
    (OUT / "README.md").write_text(report)
    source = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ["src", "scripts", "configs", "tests"]
        for p in (ROOT / directory).rglob("*")
        if p.is_file() and "__pycache__" not in str(p)
    }
    (OUT / "source_manifest.json").write_text(json.dumps(source, indent=2) + "\n")
    print(report[:1500])


if __name__ == "__main__":
    main()
