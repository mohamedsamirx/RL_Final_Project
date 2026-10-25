"""Render final V2 results without changing trained models or test dispatch."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/decision_focus"


def main():
    audit = json.loads((OUT / "verification.json").read_text())
    assert audit["status"] == "passed"
    m = pd.read_csv(OUT / "metrics.csv")
    selected = json.loads((OUT / "selected.json").read_text())
    table = m.pivot(index="kind", columns="window", values="net_value_aud")
    table["calendar_28_days"] = table.march_dfl_calendar + table.june_dfl_calendar
    table.to_csv(OUT / "comparison.csv")
    a = table.loc["A_mse_point", "calendar_28_days"]
    c = table.loc["C_spo_decision", "calendar_28_days"]
    b = table.loc["B_score_scenario", "calendar_28_days"]
    labels = [
        "rule",
        "A_mse_point",
        "B_score_scenario",
        "C_spo_decision",
        "D_ridge_decision",
        "oracle",
    ]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    table.loc[labels, ["november_dfl_stress", "calendar_28_days"]].div(1000).plot.bar(
        ax=ax
    )
    ax.set_ylabel("Net value (thousand AUD, inventory adjusted)")
    ax.legend(["November stress (7 days)", "March + June calendar (28 days)"])
    ax.set_xlabel("Controller")
    ax.tick_params(axis="x", rotation=25)
    fig.savefig(OUT / "net_value.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for window in m.window.unique():
        log = pd.read_csv(OUT / window / "training_log.csv")
        for lr, rows in log.groupby("learning_rate"):
            curve = rows.groupby("epoch").spo_plus_loss_aud.mean()
            ax.plot(curve.index, curve.values, label=f"{window}, lr={lr:g}")
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Mean training SPO+ loss (AUD)")
    ax.legend(fontsize=7)
    fig.savefig(OUT / "training_loss.png", dpi=180)
    plt.close(fig)
    v = pd.read_csv(OUT / "validation_spo_selection.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].bar(v.checkpoint, v.net_value_aud / 1000)
    axes[0].set_ylabel("Validation net value (thousand AUD)")
    axes[1].bar(v.checkpoint, v.price_mse)
    axes[1].set_ylabel("Validation price MSE (AUD/MWh squared)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=65)
    fig.savefig(OUT / "checkpoint_selection.png", dpi=180)
    plt.close(fig)
    lines = [
        "# Decision-focused learning: V2 comparison",
        "",
        "Actual horizonwise SPO+ training is implemented and evaluated. This is supervised decision-focused learning through a MILP oracle, not direct reinforcement learning.",
        "",
        f"On the 28 March/June calendar days, point MPC earned **AUD {a:,.2f}**, score-selected scenario MPC **AUD {b:,.2f}**, and decision-selected SPO+ **AUD {c:,.2f}**. SPO+ changed value by **AUD {c - a:+,.2f}** versus point MPC. These two short calendar blocks do not establish annual profitability or statistical significance.",
        "",
        "The seven November stress days are reported separately. Their prices appeared in an earlier study training history; they are a regression stress test, not pristine unseen market data. No November test labels entered these new models or validation selection.",
        "",
        "## Matched comparison",
        "",
        "All amounts below are AUD net value: realized energy cash less degradation, plus the change in stored energy valued at the same training-only median price. Each block starts at 10 MWh; inventory continues across days. All online forecast prices share the same -1,000 to 20,300 AUD/MWh support. No FCAS revenue or activation is included.",
        "",
        "| Controller | November stress, 7 days | March, 14 days | June, 14 days | Calendar total, 28 days |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in labels:
        r = table.loc[label]
        lines.append(
            f"| {label} | {r.november_dfl_stress:,.2f} | {r.march_dfl_calendar:,.2f} | {r.june_dfl_calendar:,.2f} | {r.calendar_28_days:,.2f} |"
        )
    lines += [
        "",
        "`rule` is a validation-tuned quantile rule, A is ridge point MPC, B is forecast-score-selected ECC scenario MPC with CVaR weight 0.25, C is SPO+ price training plus value-based checkpoint selection, D is ridge regularization selected by validation value. Oracle uses realized future prices and solar and is an unattainable upper bound.",
        "",
        f"Validation selected `{selected['spo_value_checkpoint']}` by value and `{selected['spo_forecast_checkpoint']}` by price MSE from the same seven checkpoints. The latter is exactly the original ridge initialization; its `C_spo_forecast` dispatch equals A and is an ablation, not another independent algorithm. D selected ridge alpha {selected['ridge_value_alpha']:g}. All choices were frozen on November validation before any new test replay and applied globally; local weights use each block's training period only.",
        "",
        "The surrogate learns prices against training-only horizonwise optimal decisions at rotating energy contexts. Its training solar context is a common forecast; it does not differentiate through full closed-loop trajectories. Better surrogate fit or validation value need not transfer to rare price spikes. The November and calendar outcomes must both be considered; no test-based retuning was performed.",
        "",
        "![Net value comparison](net_value.png)",
        "",
        "![Validation checkpoint selection](checkpoint_selection.png)",
        "",
        "![Training surrogate loss](training_loss.png)",
        "",
        "## Evidence and limitations",
        "",
        f"Independent audit passed {audit['controller_runs']} controller/block runs and {audit['controller_intervals']:,} executed intervals, with {audit['unique_raw_archives_hashed']} unique raw archive hashes. It checks source fingerprints, training-target boundaries, selection, physical limits, inventory continuity, cash/terminal accounting, scenario error maturity and the oracle bound. See [verification.json](verification.json).",
        "",
        "The March 10 daily archives omit 21 price intervals and 20 solar intervals. Exact values were recovered from AEMO consolidated monthly archives after verifying overlapping observations match; no interpolation was used. Manifests and repair CSVs record the sources. These archives establish event-time values, not contemporaneous publication vintages. Operational availability of previous-interval observations is assumed.",
        "",
        "The rule can outperform learned controllers, and incremental battery value can be negative even when combined solar-plus-battery net value is positive. Inspect [metrics.csv](metrics.csv) for passive-solar value, incremental value, worst day, daily CVaR and computational timing; these are sample descriptions, not risk guarantees. Prior V1 negative results remain preserved under Git tag `v1-research-baseline`.",
        "",
        "## Reproduce",
        "",
        "```bash\nPYTHONPATH=src python scripts/download_decision_focus.py\nPYTHONPATH=src python scripts/run_decision_focus.py\npython scripts/verify_decision_focus.py\npython scripts/report_decision_focus.py\npytest -q\n```",
        "",
        "The runner resumes saved checkpoints and completed controllers. Start a separate output directory or archive existing outputs before changing configuration; source fingerprints guard incompatible caches. Raw ZIPs and processed market CSVs are ignored by Git and must be downloaded for replay.",
        "",
        "[Frozen protocol](../../docs/decision_focus_protocol.md) · [SPO+ derivation and primary sources](../../docs/research/decision_focus_review.md) · [FCAS next milestone contract](../../docs/fcas_next_milestone.md) · [User V2 review](../../GPT_Notes/v2.md)",
        "",
        "Next: validate a period-appropriate FCAS service, activation and settlement model before joint energy/reserve learning. The website remains a later presentation task.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
