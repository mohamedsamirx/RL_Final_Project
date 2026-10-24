"""Render all uncertainty-study outcomes, including negative and calibration results."""

import hashlib
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from report_expanded import markdown_table
from solar_bidding.scenario import empirical_cvar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/uncertainty"
LABELS = {
    "rule_original": "Original rule",
    "rule_sign": "Sign-aware rule",
    "rule_tuned": "Validation-tuned rule",
    "point": "Point MPC",
    "scenario_mean": "Bootstrap-mean MPC",
    "scenario_neutral": "Scenario neutral MPC",
    "scenario_risk": "Scenario risk MPC",
    "oracle": "Hindsight",
}
ORDER = list(LABELS)


def main():
    assert (OUT / "COMPLETE.json").exists()
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    selected = json.loads((OUT / "selected.json").read_text())
    audit = json.loads((OUT / "verification.json").read_text())
    metrics = pd.read_csv(OUT / "metrics.csv")
    daily = pd.read_csv(OUT / "daily_values.csv")
    coverage = pd.read_csv(OUT / "forecast_calibration.csv")
    (OUT / "figures").mkdir(exist_ok=True)
    totals = metrics.groupby("kind").net_value_aud.sum()
    incremental = metrics.groupby("kind").incremental_value_aud.sum()
    risk_delta = float(totals["scenario_risk"] - totals["point"])
    rule_delta = float(totals["rule_tuned"] - totals["rule_original"])
    summary = []
    for method in ORDER:
        part = daily[daily.method == method]
        loss = -part.incremental_value_aud.to_numpy()
        summary.append(
            {
                "Controller": LABELS[method],
                "Total net AUD": float(totals[method]),
                "Battery increment AUD": float(incremental[method]),
                "Mean daily increment AUD": float(part.incremental_value_aud.mean()),
                "Empirical daily loss CVaR75 AUD": empirical_cvar(loss, 0.75),
                "Worst daily increment AUD": float(part.incremental_value_aud.min()),
            }
        )
    ablations = pd.DataFrame(
        [
            {
                "Change": "Sign-aware minus original rule",
                "Net difference AUD": float(
                    totals["rule_sign"] - totals["rule_original"]
                ),
            },
            {
                "Change": "Tuned minus sign-aware rule",
                "Net difference AUD": float(totals["rule_tuned"] - totals["rule_sign"]),
            },
            {
                "Change": "Bootstrap mean minus point",
                "Net difference AUD": float(totals["scenario_mean"] - totals["point"]),
            },
            {
                "Change": "Scenario neutral minus bootstrap mean",
                "Net difference AUD": float(
                    totals["scenario_neutral"] - totals["scenario_mean"]
                ),
            },
            {
                "Change": "Scenario risk minus scenario neutral",
                "Net difference AUD": float(
                    totals["scenario_risk"] - totals["scenario_neutral"]
                ),
            },
        ]
    )
    ablations.to_csv(OUT / "ablations.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False)
    price_regimes = []
    start = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
    forecast_summary = []
    for window in c["windows"]:
        name = window["name"]
        frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        test = frame.iloc[start:]
        price_regimes.append(
            {
                "Window": name,
                "Days": len(test) // 288,
                "Negative intervals": int((test.RRP < 0).sum()),
                "Spikes above 1000": int((test.RRP > 1000).sum()),
                "Minimum price": float(test.RRP.min()),
                "Maximum price": float(test.RRP.max()),
            }
        )
        for signal in ["price", "solar"]:
            part = coverage[(coverage.window == name) & (coverage.signal == signal)]
            w = part.horizon.to_numpy()
            forecast_summary.append(
                {
                    "Window": name,
                    "Signal": signal,
                    "Hourly origins": len(part),
                    "Central75 coverage": float(
                        np.average(part.coverage_75, weights=w)
                    ),
                    "Mean interval width": float(np.average(part.width, weights=w)),
                    "Point MAE": float(np.average(part.point_mae, weights=w)),
                }
            )
    price_regimes = pd.DataFrame(price_regimes)
    price_regimes.to_csv(OUT / "test_regimes.csv", index=False)
    forecast_summary = pd.DataFrame(forecast_summary)
    forecast_summary.to_csv(OUT / "forecast_summary.csv", index=False)
    pivot = (
        metrics.pivot(index="kind", columns="window", values="net_value_aud")
        .reindex(ORDER)
        .rename(index=LABELS)
        .rename_axis("Controller")
        .reset_index()
    )
    downside_pivot = (
        metrics.pivot(index="kind", columns="window", values="daily_cvar_loss_75_aud")
        .reindex(ORDER)
        .rename(index=LABELS)
        .rename_axis("Controller")
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    shown = [
        "rule_original",
        "rule_tuned",
        "point",
        "scenario_mean",
        "scenario_neutral",
        "scenario_risk",
        "oracle",
    ]
    for ax, window in zip(axes, c["windows"]):
        name = window["name"]
        part = metrics[metrics.window == name].set_index("kind").loc[shown]
        ax.bar(
            range(len(shown)),
            part.incremental_value_aud,
            color=[
                "#9ca3af",
                "#4b5563",
                "#2563eb",
                "#93c5fd",
                "#0f766e",
                "#be123c",
                "#a16207",
            ],
        )
        ax.set_xticks(
            range(len(shown)),
            [
                "Rule",
                "Tuned\nrule",
                "Point",
                "Mean",
                "Scenario\nneutral",
                "Scenario\nrisk",
                "Oracle",
            ],
        )
        ax.set_title(name.replace("_uncertainty", "").capitalize())
        ax.axhline(0, color="black", lw=0.5)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Increment over passive solar, inventory-adjusted (AUD)")
    fig.tight_layout()
    fig.savefig(OUT / "figures/value_comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    offsets = {
        "Original rule": (8, -14, "left"),
        "Sign-aware rule": (8, 7, "left"),
        "Validation-tuned rule": (8, 7, "left"),
        "Point MPC": (6, 7, "left"),
        "Bootstrap-mean MPC": (-8, 10, "right"),
        "Scenario neutral MPC": (-8, -2, "right"),
        "Scenario risk MPC": (-8, -15, "right"),
    }
    for row in summary.itertuples(index=False, name=None):
        if row[0] == "Hindsight":
            continue
        ax.scatter(row[3], row[4], s=50)
        dx, dy, alignment = offsets[row[0]]
        ax.annotate(
            row[0],
            (row[3], row[4]),
            xytext=(dx, dy),
            ha=alignment,
            textcoords="offset points",
            fontsize=8,
        )
    ax.margins(x=0.12, y=0.12)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Mean daily incremental battery value (AUD; higher better)")
    ax.set_ylabel("Empirical CVaR75 of daily loss (AUD; lower better)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "figures/risk_return.png", dpi=160)
    plt.close(fig)
    grid = pd.read_csv(OUT / "validation_selection.csv")
    rules = grid[grid.family == "rule"].pivot(
        index="low_quantile", columns="high_quantile", values="utility"
    )
    risks = grid[grid.family == "scenario"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    im = axes[0].imshow(rules.to_numpy(), aspect="auto")
    axes[0].set_xticks(range(3), rules.columns)
    axes[0].set_yticks(range(3), rules.index)
    axes[0].set_xlabel("Discharge quantile")
    axes[0].set_ylabel("Charge quantile")
    axes[0].set_title("May validation: rule risk-adjusted utility")
    for i in range(3):
        for j in range(3):
            axes[0].text(
                j, i, f"{rules.iloc[i, j]:.0f}", ha="center", va="center", color="white"
            )
    fig.colorbar(im, ax=axes[0], label="AUD/day utility")
    axes[1].plot(risks.risk_weight, risks.utility, marker="o")
    axes[1].set_xlabel("Planning CVaR penalty")
    axes[1].set_ylabel("Validation utility (AUD/day)")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "figures/validation_selection.png", dpi=160)
    plt.close(fig)
    # Show actual versus issued point/scenario intervals at a fixed first test noon.
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    from solar_bidding.uncertainty import JointResidualBootstrap

    for j, window in enumerate(c["windows"]):
        frame = pd.read_csv(ROOT / "data/expanded" / window["name"] / "market.csv")
        frame["timestamp"] = pd.to_datetime(frame.timestamp)
        train = c["train_days"] * 288
        cal = train + c["calibration_days"] * 288
        model = JointResidualBootstrap(
            c["horizon"],
            c["ridge_alpha"],
            c["scenarios"],
            c["seed"],
            c["solar_capacity_mw"],
            c["calibration_origin_stride"],
            c["clock_match_hours"],
        ).fit(frame, train, cal)
        t = start + 143
        point = model.point_cube(frame, t, t + 1)[0]
        paths, _ = model.paths(point, t, frame.timestamp.iloc[t])
        lo, hi = np.quantile(paths, [0.125, 0.875], axis=0)
        truth = frame[["RRP", "solar_mw"]].iloc[t : t + c["horizon"]].to_numpy()
        for i, signal in enumerate(["Price AUD/MWh", "Solar MW"]):
            ax = axes[i, j]
            x = np.arange(c["horizon"]) * 5
            ax.fill_between(
                x, lo[:, i], hi[:, i], alpha=0.2, label="Empirical central75"
            )
            ax.plot(x, point[:, i], label="Point forecast")
            ax.plot(x, truth[:, i], label="Actual (unavailable at origin)")
            ax.set_xlabel("Lead minutes")
            ax.set_ylabel(signal)
            ax.set_title(
                window["name"].replace("_uncertainty", "").capitalize()
                + " first test noon"
            )
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "figures/forecast_example.png", dpi=160)
    plt.close(fig)
    result_sentence = "outperformed" if risk_delta > 0 else "underperformed"
    report = f"""# Uncertainty-aware control: research and held-out results

Completed 2026-10-24. This experiment follows a targeted primary-source review and
uses **28 new held-out days**, disjoint from the previous 80-day study. It reports
all outcomes, including failures of the uncertainty model or tuned baseline.

## Main finding

Scenario risk MPC **{result_sentence} point MPC by AUD {abs(risk_delta):,.2f}** in total
inventory-adjusted value. Point MPC totals **AUD {totals["point"]:,.2f}**; scenario
risk MPC totals **AUD {totals["scenario_risk"]:,.2f}**. The validation-tuned rule totals
**AUD {totals["rule_tuned"]:,.2f}**, compared with **AUD {totals["rule_original"]:,.2f}**
for the original rule (difference AUD {rule_delta:+,.2f}).

The selected CVaR penalty adds only **AUD {totals["scenario_risk"] - totals["scenario_neutral"]:,.2f}** over
risk-neutral scenario MPC. The bootstrap-mean change alone adds AUD
{totals["scenario_mean"] - totals["point"]:,.2f} over point MPC. Do not attribute the
whole scenario-versus-point gain to risk aversion.

Pooled worst-quarter daily loss improves relative to point MPC, but the **single
worst daily incremental result is worse** for scenario risk MPC. CVaR at 0.75 is
an average over a quarter of observed days, not a maximum-loss constraint. May
and September also reverse the point-versus-scenario ranking. Neither new test
block has prices above AUD 1,000/MWh, so these data do not establish price-spike
robustness.

These are two separate continuous 14-day replays, each initialized at 10 MWh.
Do not pool these financial totals into the earlier study: the forecast fit is now
strictly separated from calibration and the fractional curtailment actuator is
matched across all new MPC comparators.

## Research and implementation

[Research review](../../docs/research/uncertainty_review.md) covers scenario-MPC
positive/negative evidence, multivariate scenario dependence, newer probabilistic
forecasting and explicit realized-response models. Sources distinguish full-text
reading from abstract screening. [Frozen protocol](../../docs/uncertainty_protocol.md)
and [configuration](../../configs/uncertainty.json) document the exact choices.

- Forecast training: 14 days, ridge alpha 100, six-hour horizon.
- Calibration: next 7 days, 163 complete held-out joint price/solar error paths.
- Controller validation: next 7 days; tests: May 1–14 and September 1–14.
- Eight whole residual paths sampled by time-of-day, preserving cross-signal and
  lead-time dependence within each sampled path. No artificial price-spike injection.
- Every planned charge/discharge/curtailment fraction is shared across paths.
  This is a conservative non-anticipative open-loop plan, with feedback at each
  new solve. It is not a full multistage scenario tree or per-path perfect foresight.
- Only May validation selects controller parameters. Selected CVaR weight:
  **{selected["risk_weight"]:g}**. Rule charge/discharge quantile levels:
  **{selected["low_quantile"]:g}/{selected["high_quantile"]:g}**. Both are frozen for both tests.

## Economic and empirical downside results

CVaR below is the mean of the worst quarter of the **observed daily incremental
losses**. Negative values mean the worst-quarter days still earned positive
incremental value on average; lower loss is better. It is an empirical descriptive
statistic over 28 days, not a population guarantee or a confidence interval.

{markdown_table(summary)}

### Per-window inventory-adjusted net value, AUD

{markdown_table(pivot)}

### Per-window empirical daily loss CVaR75, AUD (lower is better)

{markdown_table(downside_pivot)}

The passive solar counterfactual exports min(realized solar, connection limit).
Cash and final-minus-initial inventory are recorded separately. Daily inventory
marks telescope to each block's total; there is no daily energy reset.

## Forecast diagnostics

Nominal central-75% bootstrap intervals are assessed at hourly origins. Coverage,
width and point MAE are weighted by the number of forecast leads. Adjacent
six-hour forecasts overlap, so observations cannot be treated as independent.

{markdown_table(forecast_summary)}

The bootstrap is not conformal prediction. The seven-day error library can be
biased, stale or miss extreme events. Marginal coverage does not establish joint
path calibration. More scenarios do not manufacture missing tail information.

## Test price regimes

{markdown_table(price_regimes)}

Dates were fixed before new test outcomes. No further event-driven date extension
was added. A lack of spikes in these tests would limit any spike-robustness claim.

## What the ablations mean

- Original/sign-aware/tuned rules separate threshold tuning from curtailing solar
  when the **previous** price is negative. Tuning can overfit validation and is
  not guaranteed to improve a new block.
- Point versus bootstrap-mean separates a residual mean adjustment from the
  original point forecast.
- Bootstrap-mean versus scenario-neutral changes the supplied uncertainty and
  all-path feasibility constraints, not just a risk penalty.
- Scenario-neutral versus scenario-risk uses the same paths and constraints,
  isolating the selected CVaR penalty. Report mean and downside together.

{markdown_table(ablations)}

These financial differences distinguish which implemented changes helped or hurt.
They do not identify a causal mechanism outside this simulator. In particular,
the neutral-versus-mean comparison changes joint price/solar objective dependence
as well as all-path constraints; it does not isolate conservatism alone.

All-path feasibility with a common curtailment fraction is conservative: guarding
high-solar headroom can curtail too much solar on low paths. That can reduce value
independently of CVaR. Therefore a negative result here is not proof that all
stochastic MPC, calibrated distributions or multistage recourse are ineffective.
The planner's eight scenarios have only two effective CVaR tail paths at alpha
0.75; it is not 95%-tail protection. The planning objective penalizes incremental
battery loss rather than allowing exogenous solar income to conceal it.

## Verification and remaining limits

Independent audit passed: **{audit["controller_runs"]} controller/block runs,
{audit["executed_intervals"]:,} executed intervals, {audit["archive_hashes"]} archive hashes**,
calibration-library reconstruction, training/calibration/validation separation,
disjoint new test timestamps, validation-only selection, physical constraints,
cash/inventory accounting, independent daily CVaR and hindsight bounds.

Regression tests include deterministic equivalence for one scenario, duplicate-
path/permutation invariance of the objective, the CVaR loss sign, physical
feasibility, causal sampling, and a counterexample showing why independent
per-path optimization earns unavailable foresight. These verify the implemented
approximation, not a theorem about real-market profits or forecast calibration.

Solar remains scaled dispatched telemetry. Reserve income and live bid clearing
are excluded. No direct RL policy was trained in this experiment. No significance,
coverage, emissions, annual-return or operational-compliance guarantee is claimed.
Per-step latency excludes batched forecast preparation; oracle preparation is
excluded from its per-step timing. Source/runtime specifications and raw hashes
are retained. Prior reports and sources remain preserved.

## Next research decision

The immediate priority is **better joint forecast calibration**, followed by
fresh spike-regime stress tests. Nominal central-75% price coverage is only about
59% in May and 54% in September. A larger or causally rolling mature-error library,
and time-series-adapted calibration, should be validated before interpreting the
scenario CVaR as trustworthy risk information. Use the ablations to distinguish
this calibration issue from conservative open-loop feasibility or the risk penalty. A sensible
next candidate is a better-calibrated joint forecast with an explicit bounded
feedback policy or a genuine non-anticipative scenario tree. Compare it on new
holdouts against the strongest current point MPC and tuned rule; do not keep
adding risk penalties until one happens to win. SAC can use the same frozen
physical environment if the final course scope calls for direct RL.

## Artifacts

- [Value comparison](figures/value_comparison.png)
- [Empirical risk–return comparison](figures/risk_return.png)
- [Validation selection](figures/validation_selection.png)
- [Issued forecast example](figures/forecast_example.png)
- [Full metrics](metrics.csv), [daily values](daily_values.csv), [summary](summary.csv)
- [Forecast diagnostics](forecast_summary.csv), [test regimes](test_regimes.csv)
- [Frozen selection](selected.json), [independent audit](verification.json)
- [Source/runtime spec](run_spec.json), [reproduction guide](../../README.md)
"""
    (OUT / "README.md").write_text(report)
    manifest = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ["src", "scripts", "configs", "tests"]
        for p in (ROOT / directory).rglob("*")
        if p.is_file() and "__pycache__" not in str(p)
    }
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(report[:1400])


if __name__ == "__main__":
    main()
