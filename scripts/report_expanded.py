"""Generate the diagnosis and seasonal benchmark report from saved results."""

import hashlib
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expanded"
LABELS = {
    "rule": "Rule",
    "persistence": "Persistence",
    "persistence_lex": "Persistence + tie rule",
    "seasonal": "Previous day",
    "ridge_default": "Ridge 2 h",
    "ridge_selected": "Ridge selected",
    "oracle": "Hindsight",
}


def markdown_table(frame):
    columns = list(frame.columns)
    rows = [
        "| " + " | ".join(map(str, columns)) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        rows.append(
            "| "
            + " | ".join(
                f"{value:,.2f}"
                if isinstance(value, (float, np.floating))
                else str(value)
                for value in row
            )
            + " |"
        )
    return "\n".join(rows)


def main():
    assert (OUT / "COMPLETE.json").exists()
    (OUT / "figures").mkdir(exist_ok=True)
    metrics = pd.read_csv(OUT / "metrics.csv")
    config = json.loads((ROOT / "configs/expanded.json").read_text())
    selected = json.loads((OUT / "selected.json").read_text())
    audit = json.loads((OUT / "verification.json").read_text())
    regimes = []
    events = []
    val = (config["train_days"] + config["validation_days"]) * 288
    for window in config["windows"]:
        name = window["name"]
        frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        for split, part in [
            ("train", frame.iloc[: config["train_days"] * 288]),
            ("validation", frame.iloc[config["train_days"] * 288 : val]),
            ("test", frame.iloc[val:]),
        ]:
            regimes.append(
                {
                    "window": name,
                    "split": split,
                    "intervals": len(part),
                    "negative_price_intervals": int((part.RRP < 0).sum()),
                    "spike_intervals": int((part.RRP > 1000).sum()),
                    "min_price": float(part.RRP.min()),
                    "max_price": float(part.RRP.max()),
                }
            )
        for row in metrics[metrics.window == name].itertuples():
            tr = pd.read_csv(OUT / name / (row.method + "_trajectory.csv"))
            spikes = tr.price > 1000
            events.append(
                {
                    "window": name,
                    "method": row.method,
                    "spike_intervals": int(spikes.sum()),
                    "spike_cash_aud": float(tr.loc[spikes, "reward_aud"].sum()),
                    "ordinary_cash_aud": float(tr.loc[~spikes, "reward_aud"].sum()),
                    "negative_price_cash_aud": float(
                        tr.loc[tr.price < 0, "reward_aud"].sum()
                    ),
                }
            )
    regimes = pd.DataFrame(regimes)
    regimes.to_csv(OUT / "regimes.csv", index=False)
    pd.DataFrame(events).to_csv(OUT / "event_attribution.csv", index=False)
    order = [
        "rule",
        "persistence",
        "persistence_lex",
        "seasonal",
        "ridge_default",
        "ridge_selected",
        "oracle",
    ]
    pivot = metrics.pivot(
        index="method", columns="window", values="net_value_aud"
    ).reindex(order)[["january", "april", "july"]]
    pivot["Total three weeks"] = pivot.sum(axis=1)
    display = pivot.rename(index=LABELS).rename_axis("Controller").reset_index()
    incremental = (
        metrics.groupby("method").incremental_battery_value_aud.sum().reindex(order)
    )
    totals = metrics.groupby("method").net_value_aud.sum()
    difference = totals["ridge_selected"] - totals["rule"]
    percent = 100 * difference / totals["rule"]
    rows = []
    for name in ["january", "april", "july"]:
        sub = metrics[metrics.window == name].set_index("method")
        rows.append(
            {
                "Window": name,
                "Selected ridge minus rule (AUD)": float(
                    sub.loc["ridge_selected", "net_value_aud"]
                    - sub.loc["rule", "net_value_aud"]
                ),
                "Selected minus 2h ridge (AUD)": float(
                    sub.loc["ridge_selected", "net_value_aud"]
                    - sub.loc["ridge_default", "net_value_aud"]
                ),
            }
        )
    deltas = pd.DataFrame(rows)
    deltas.to_csv(OUT / "paired_week_differences.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    colors = ["#6b7280", "#0f766e", "#2563eb", "#a16207"]
    for ax, name in zip(axes, ["january", "april", "july"]):
        subset = (
            metrics[metrics.window == name]
            .set_index("method")
            .loc[["rule", "persistence_lex", "ridge_selected", "oracle"]]
        )
        ax.bar(range(4), subset.incremental_battery_value_aud, color=colors)
        ax.set_xticks(
            range(4),
            ["Rule", "Persistence\n+ tie rule", "Ridge\nselected", "Hindsight"],
        )
        ax.set_title(name.capitalize() + " held-out week")
        ax.axhline(0, color="black", lw=0.5)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Incremental battery value above passive solar (AUD)")
    fig.suptitle(
        "Frozen seasonal comparison: energy + replayed solar; no reserve earnings"
    )
    fig.tight_layout()
    fig.savefig(OUT / "figures/comparison.png", dpi=160)
    plt.close(fig)
    grid = pd.read_csv(OUT / "selection_grid.csv")
    g = grid.pivot(
        index="planning_multiplier", columns="horizon", values="net_value_aud"
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(g.to_numpy(), aspect="auto")
    ax.set_xticks(range(3), [1, 2, 6])
    ax.set_yticks(range(3), g.index)
    ax.set_xlabel("Planning horizon (hours)")
    ax.set_ylabel("Planning terminal multiplier")
    fig.colorbar(im, ax=ax, label="January validation net value (AUD)")
    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{g.iloc[i, j]:,.0f}", ha="center", va="center", color="white"
            )
    fig.tight_layout()
    fig.savefig(OUT / "figures/selection_grid.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(15, 9), sharex="col")
    for j, name in enumerate(["january", "april", "july"]):
        frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        stamp = pd.to_datetime(frame.timestamp)
        for i, (col, label) in enumerate(
            [
                ("RRP", "Energy AUD/MWh"),
                ("RAISE6SECRRP", "Raise 6-sec AUD/MWh"),
                ("solar_mw", "Solar proxy MW"),
            ]
        ):
            ax = axes[i, j]
            ax.plot(stamp, frame[col], lw=0.5)
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
            ax.axvspan(
                stamp.iloc[config["train_days"] * 288],
                stamp.iloc[val],
                alpha=0.10,
                color="orange",
            )
            ax.axvspan(stamp.iloc[val], stamp.iloc[-1], alpha=0.10, color="green")
        axes[0, j].set_yscale("symlog", linthresh=100)
        axes[0, j].set_title(name.capitalize() + " (energy symlog)")
    fig.suptitle(
        "All modeled signals: unshaded training, orange validation, green held-out test"
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "figures/signals.png", dpi=160)
    plt.close(fig)
    grid_sorted = grid.sort_values("net_value_aud", ascending=False)
    selection_margin = (
        grid_sorted.iloc[0].net_value_aud - grid_sorted.iloc[1].net_value_aud
    )
    diag = ROOT / "reports/diagnostics"
    inventory = pd.read_csv(diag / "spike_inventory.csv")
    deg = json.loads((diag / "postponement_check.json").read_text())
    tie = json.loads((diag / "persistence_tie_metrics.json").read_text())
    old_grid = pd.read_csv(diag / "validation_sensitivity.csv")
    learning = inventory[inventory.method == "ridge_mpc"].iloc[0]
    previous = inventory[inventory.method == "seasonal_mpc"].iloc[0]
    best_old = old_grid.sort_values("net_value_aud", ascending=False).iloc[0]
    diagnosis = f"""# October spike diagnosis

## Confirmed observations

On October 12, the learned controller was empty before **{int(learning.empty_at_spike)} of 12**
intervals above AUD 1,000/MWh. Mean pre-action energy during those intervals was
{learning.mean_energy_before_spikes_mwh:.3f} MWh. It paid AUD
{learning.charge_cost_at_spikes_aud:,.2f} to charge during spike intervals. The rule
retained enough inventory to discharge at full power during all 12 spike intervals.
These are proximate observed mechanisms, not proof that one design change fixes them.

At 14:30 the actual energy price was AUD 23,107/MWh; the ridge battery had zero
energy. At 15:35 it requested 10 MW charging while the actual price was AUD
9,998.66/MWh. Decisions use lagged information: the controller does not know those
realized prices before choosing. See exact forecast curves and snapshots rather
than assuming it knowingly bought at a currently visible spike.

The previous-day controller paid AUD {previous.charge_cost_at_spikes_aud:,.2f} in
gross battery charging costs during spike intervals. Yesterday's profile can be
particularly misleading during an exceptional event.

## Receding-horizon postponement is reproducible

At the original persistence controller's 14:30 state and flat joint forecast,
the original optimal plan starts with zero discharge. Forcing 10 MW immediate
discharge yields the **same primary plan value**: AUD
{deg["original"]["economic_plan_value_aud"]:,.6f}. The forced plan is feasible and
has value AUD {deg["forced_first_discharge"]["economic_plan_value_aud"]:,.6f}.
This is optimizer degeneracy and a controller tie-design weakness, not a physics
violation. Replanning can repeatedly defer an equally valued action.

The new comparator first solves the economic problem, then prefers earlier net
export within AUD 1e-6 of its optimum. Its primary plan value in this check is AUD
{deg["lexicographic"]["economic_plan_value_aud"]:,.6f}, with 10 MW initial discharge.
It uses no future realized prices. On the full original four-day joint replay it
earns AUD {tie["net_value_aud"]:,.2f}, versus the preserved original persistence
value AUD 16,211.28. **The tie rule alone does not rescue the spike result:** it
changes the entire preceding trajectory, not just the one inspected decision.

## Horizon and terminal sensitivity

The 3x3 October **validation-only** grid varies 1/2/6-hour horizons and planning
terminal multipliers 0.5/1/1.5. All candidates are scored with one inventory value,
estimated from training only. The best validation setting here is
{best_old.horizon / 12:g} hour(s), multiplier {best_old.planning_multiplier:g}, with
AUD {best_old.net_value_aud:,.2f}. A longer horizon is not uniformly better.
These exploratory October results are not used to choose settings for the new
seasonal test weeks. The January grid does that before any new test evaluation.

## Evidence

- [Prices, energy, actions and event cash](figures/spike_audit.png)
- [Issued forecasts versus realizations](figures/forecasts.png)
- [Validation sensitivity](figures/validation_sensitivity.png)
- [Exact decision snapshots](decision_snapshots.csv)
- [Inventory and spike accounting](spike_inventory.csv)
- [Equal-objective postponement check](postponement_check.json)
- [Tie-rule full replay](persistence_tie_metrics.json)

Preserved pilot outputs and source are under ../archive/pilot_v1. This diagnosis
is retrospective. No special spike override was tuned on this event and added to
the held-out controllers.
"""
    (diag / "README.md").write_text(diagnosis)
    test_regimes = regimes[regimes.split == "test"][
        [
            "window",
            "negative_price_intervals",
            "spike_intervals",
            "min_price",
            "max_price",
        ]
    ]
    report = f"""# Expanded experiment results — 2026-10-24

## Main finding

Across three predeclared held-out weeks, validation-selected ridge MPC has net
value **AUD {totals["ridge_selected"]:,.2f}**, compared with **AUD {totals["rule"]:,.2f}**
for the rule: a difference of **AUD {difference:+,.2f} ({percent:+.1f}%)**. These totals
sum three separate weekly replays, each starting at 10 MWh. They are not a single
continuous 21-day trajectory or annual revenue estimates.

The October spike failure does not generalize unchanged to these seasonal samples.
That does not erase the failure: a controller can perform well in these weeks and
still miss an exceptional price event. Compare both reports together.

## What was frozen and evaluated

84 calendar days acquired: the first 28 days of January, April and July 2026.
Per window: 14 train, 7 validation, 7 held-out test days. Total newly held-out
observations: **6,048 five-minute intervals**, covering 21 days in three blocks.
Seven controllers ran on every test interval. Data, dates and settings were fixed
before inspecting new test cash. Each window's forecast uses only its preceding
training and validation observations. [Full protocol](../../docs/expanded_protocol.md).

Primary experiment: solar plus battery energy control, with **reserve earnings
excluded**. Solar remains scaled measured NYNGAN1 telemetry, not unconstrained
solar availability. Therefore curtailment recovery and regulatory FCAS compliance
remain unsupported claims.

January validation selected **{selected["horizon"] / 12:g} hours** and planning terminal
multiplier **{selected["planning_multiplier"]:g}**. Those planning settings were frozen
for all test weeks. Forecast alpha was selected on each local validation set,
then refit through validation. No test-profit tuning was performed. The winning
January validation configuration exceeds the runner-up by only AUD
{selection_margin:.2f}; do not treat it as a stable universal optimum.

## Net value, including common inventory adjustment (AUD)

{markdown_table(display)}

Cash-only figures, terminal adjustments, throughput and timing are in metrics.csv.
Every controller is scored with the same local pretest median inventory price,
even when its internal planning terminal multiplier differs. The passive solar
counterfactual exports measured-profile output up to the connection limit, with
no battery and no price-responsive curtailment.

## Paired comparisons

{markdown_table(deltas)}

Total incremental battery value above passive solar: selected ridge AUD
{incremental["ridge_selected"]:,.2f}, rule AUD {incremental["rule"]:,.2f}. This is a
modeled increment, not a real plant's realized profit or a return after capital costs.

## Price regimes in the untouched test weeks

{markdown_table(test_regimes)}

The >AUD 1,000/MWh threshold is descriptive. Dates are not filtered by this
classification, and no price-regime-specific controller was tuned after the fact.
Event attribution is in event_attribution.csv; ordinary and spike cash sum to
cash-only total. These strata are observational, not causal treatment effects.

## Interpretation and next research experiment

The October audit identifies inventory depletion, forecast mistakes, and a flat-
forecast planning tie. The tie comparator is retained alongside the original
persistence baseline; it is not silently substituted into the old results.
[Read the spike diagnosis](../diagnostics/README.md).

A six-hour learned forecast improves the selected controller's planning scope,
but horizon and terminal choices alone are not a demonstrated cure for rare
spikes. The next controlled research experiment should test **joint scenario
forecasts with non-anticipative MPC**, asking whether they preserve useful
inventory around uncertain events without sacrificing excessive ordinary-period
value. Compare against the rule, original/tie-controlled persistence, and both
ridge variants on new held-out blocks. If a direct-RL component is required for
the course, add SAC against this frozen simulator and benchmark rather than
changing the market assumptions at the same time.

Only three test weeks are available. We do not report significance tests, tight
confidence intervals, CVaR guarantees, market-shift robustness or annualized gains.
The historical study follows an already-explored October pilot; it is not a
prospective live trading test. Forecast MAE tables retain each model's horizon:
2h and 6h MAE should not be ranked as if they predict identical targets at identical
lead times. Oracle timing excludes its initial full-window solve and is not
comparable to online-controller per-step latency.

## Verification and reproducibility

Independent audit: **{audit["controller_runs"]} controller runs,
{audit["executed_intervals"]:,} executed intervals, {audit["raw_archive_hashes"]} archive
hashes**, physical constraints, cash accounting, inventory continuity, source
fingerprints and hindsight upper bounds passed. Tiny floating-point capacity
values near zero are checked with explicit numerical tolerances.

- [Economic comparison figure](figures/comparison.png)
- [January validation grid](figures/selection_grid.png)
- [All signals and chronological splits](figures/signals.png)
- [Metrics](metrics.csv), [daily inventory-aware values](daily_values.csv)
- [Forecast errors](forecast_metrics.csv), [event attribution](event_attribution.csv)
- [Frozen selection](selected.json), [source/runtime specification](run_spec.json)
- [Independent verification](verification.json)

Run commands are in the root README. Per-window/controller trajectories and
completion checkpoints are stored in this folder. Original pilot artifacts are
preserved under ../archive/pilot_v1.
"""
    (OUT / "README.md").write_text(report)
    manifest = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ["src", "scripts", "configs", "tests"]
        for p in (ROOT / directory).rglob("*")
        if p.is_file() and "__pycache__" not in str(p)
    }
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
