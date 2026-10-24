"""Build human-readable results and provenance after a completed experiment."""

import hashlib
import json
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solar_bidding.model import DT

ROOT = Path(__file__).resolve().parents[1]


def main():
    metrics = pd.read_csv(ROOT / "reports/metrics.csv")
    meta = json.loads((ROOT / "reports/run_metadata.json").read_text())
    quality = json.loads((ROOT / "reports/data_quality.json").read_text())
    forecast = json.loads((ROOT / "reports/forecast_metrics.json").read_text())
    frame = pd.read_csv(ROOT / "data/processed/market.csv")
    start, end = meta["test_intervals"]
    test = frame.iloc[start:end]
    connection = meta["config"]["battery"]["connection_mw"]
    solar_only = float((test.solar_mw.clip(upper=connection) * test.RRP * DT).sum())
    metrics["passive_solar_only_aud"] = metrics.market.map(
        {"energy": 0.0, "solar": solar_only, "solar_reserve": solar_only}
    )
    metrics["incremental_battery_value_aud"] = (
        metrics.net_value_aud - metrics.passive_solar_only_aud
    )
    metrics.to_csv(ROOT / "reports/metrics.csv", index=False)
    if metrics.violations.sum():
        raise AssertionError("Constraint violations")
    if (metrics.regret_aud < -0.01).any():
        raise AssertionError("Hindsight upper bound exceeded")
    table = [
        "| Configuration | Controller | Net value (AUD) | Increment over passive solar (AUD) | Oracle regret (AUD) | Projected intervals |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in metrics.itertuples():
        table.append(
            f"| {row.market} | {row.method} | {row.net_value_aud:,.2f} | {row.incremental_battery_value_aud:,.2f} | {row.regret_aud:,.2f} | {row.projected_intervals} |"
        )
    forecast_table = [
        "| Forecast | Energy MAE (AUD/MWh) | Reserve MAE (AUD/MWh) | Solar MAE (MW) |",
        "|---|---:|---:|---:|",
    ]
    for row in forecast:
        forecast_table.append(
            f"| {row['method']} | {row['RRP_mae']:.3f} | {row['RAISE6SECRRP_mae']:.4f} | {row['solar_mw_mae']:.3f} |"
        )
    learned = metrics[
        (metrics.market == "solar_reserve") & (metrics.method == "ridge_mpc")
    ].iloc[0]
    classic = (
        metrics[
            (metrics.market == "solar_reserve")
            & metrics.method.isin(["persistence_mpc", "seasonal_mpc"])
        ]
        .sort_values("net_value_aud", ascending=False)
        .iloc[0]
    )
    delta = learned.net_value_aud - classic.net_value_aud
    rule = metrics[
        (metrics.market == "solar_reserve") & (metrics.method == "rule")
    ].iloc[0]
    trajectories = pd.read_csv(ROOT / "reports/trajectories.csv")
    event = []
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for method in ["rule", "ridge_mpc", "seasonal_mpc", "perfect_foresight"]:
        group = trajectories[
            (trajectories.market == "solar_reserve") & (trajectories.method == method)
        ]
        spike = group.price > 1000
        event.append(
            {
                "method": method,
                "spike_intervals": int(spike.sum()),
                "spike_cash_aud": float(group.loc[spike, "reward_aud"].sum()),
                "other_cash_aud": float(group.loc[~spike, "reward_aud"].sum()),
            }
        )
        axes[1].plot(
            pd.to_datetime(group.timestamp), group.reward_aud.cumsum(), label=method
        )
    group = trajectories[
        (trajectories.market == "solar_reserve") & (trajectories.method == "rule")
    ]
    axes[0].plot(pd.to_datetime(group.timestamp), group.price, color="black", lw=0.8)
    axes[0].set_ylabel("Energy price (AUD/MWh)")
    axes[1].set_ylabel("Cumulative cash (AUD)")
    axes[1].legend(ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/spike_comparison.png", dpi=160)
    plt.close(fig)
    (ROOT / "reports/spike_attribution.json").write_text(
        json.dumps(event, indent=2) + "\n"
    )
    text = f"""# Pilot results — 2026-10-24

## What ran

Real AEMO NSW energy and Raise-6-second prices plus NYNGAN1 measured solar telemetry.
{quality["rows"]:,} consecutive five-minute observations, from {quality["first"]} to
{quality["last"]}. Eight days train, two validate, four test. Test window:
{meta["test_start"]} through {meta["test_end"]}. Battery state is continuous across
test days. No future realized prices or solar enter causal controllers.

Energy price range over all fourteen days: AUD {quality["ranges"]["RRP"]["min"]:,.2f}
to {quality["ranges"]["RRP"]["max"]:,.2f}/MWh. Missing intervals: 0; duplicates: 0.
Ridge alpha selected on validation: {meta["selected_alpha"]:g}. Planning horizon:
{meta["config"]["horizon"]} intervals. Fixed terminal value: AUD {meta["terminal_aud_mwh"]:.3f}/MWh.

## Economic comparison

Net value includes cash plus the common final-minus-initial inventory valuation.
Passive solar exports min(replayed output, connection limit), without a battery
or price-responsive curtailment; its four-day cash value is AUD {solar_only:,.2f}.
Incremental battery value subtracts that common counterfactual. Energy-only has
zero passive generation. Comparisons across configurations change the asset setup;
compare controllers within a configuration to assess learning.

{chr(10).join(table)}

In the joint configuration, ridge MPC differs from the stronger classical forecast
MPC ({classic["method"]}) by **AUD {delta:+,.2f}** on these four days. This is a
pilot observation, not a claim of statistically significant or general improvement.
**The rule-based controller is the strongest deployable baseline in this pilot:**
its joint net value is AUD {rule.net_value_aud:,.2f}, compared with ridge MPC's
AUD {learned.net_value_aud:,.2f}. Thus the pilot does **not** demonstrate that learning
beats a strong simple policy. See spike_attribution.json and the event comparison
plot for cash earned during prices above AUD 1,000/MWh versus other intervals.
That threshold is descriptive, chosen after the run, not a tuned trading rule.

A simpler controller winning is a valid result; do not select a favorable subset
of test days after seeing outcomes.

## Forecast comparison

Forecasts evaluated in non-overlapping {meta["config"]["horizon"]}-interval test blocks;
all three modeled signals are scored. Forecast accuracy and control value are
separate outcomes.

{chr(10).join(forecast_table)}

## Feasibility and practical limits

Recorded post-projection constraint violations: **{int(metrics.violations.sum())}**.
Safety projections are reported separately. A safe execution does not imply the
original requested action was feasible. Oracle timings in trajectories exclude
its one full-window planning solve; they are not comparable to online solve times.

Solar is rescaled instantaneous dispatched SCADA, not available irradiation or
settlement generation. Reserve capacity is **assumed enabled**, with zero activation;
reserve earnings are hypothetical under this assumption. This is not verified
Australian market bid clearing. Degradation is a simple throughput charge.
No claims of actual profits, emissions savings, or annualized returns are supported.

Four days do not establish seasonal/market-shift robustness or reliable tail risk.
No direct RL policy, SDP, calibrated scenarios or CVaR optimization ran. The learned
component here is a causal joint forecast feeding constrained MPC.

## Artifacts

- [Signal plots](figures/signals.png)
- [Revenue comparison](figures/revenue.png)
- [Battery/reserve/cash trajectories](figures/trajectories.png)
- [Spike and strongest-baseline comparison](figures/spike_comparison.png)
- [Independent accounting and archive audit](verification.json)
- [Metrics](metrics.csv), [full trajectories](trajectories.csv)
- [Forecast errors](forecast_metrics.json)
- [Run metadata and validation scores](run_metadata.json)
- [Data checks](data_quality.json)
- [Model contract](../docs/formulation.md), [next experiments](../docs/roadmap.md)

## Reproduce

See the root README. Run `scripts/run_experiment.py`, then this report generator.
Provenance includes SHA256 of every downloaded archive and source/config files.
Runtime package versions are in run metadata and requirements-observed.txt.
"""
    (ROOT / "reports/pilot_results.md").write_text(text)
    sources = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ["src", "scripts", "configs", "tests"]
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and "__pycache__" not in str(p)
    }
    (ROOT / "reports/source_manifest.json").write_text(
        json.dumps(sources, indent=2) + "\n"
    )
    print(text)


if __name__ == "__main__":
    main()
