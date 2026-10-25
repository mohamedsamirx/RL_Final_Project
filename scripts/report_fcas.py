"""Render audited FCAS outcomes and a reproducible activation counterexample."""

from pathlib import Path
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solar_bidding.model import Battery
from solar_bidding.fcas import execute_joint, solve_joint, joint_spo_gradient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/fcas"


def counterexample():
    b = Battery()
    energy = 20.0
    terminal = 80.0
    p = 0.0
    q = 12.0
    rows = []
    for label, control in [
        ("idle", [0, 0, 0, 20, 0, 0]),
        ("reserve_4mw", [0, 0, 0, 20, 0, 4]),
    ]:
        for case, a in [("none", 0.0), ("57_second_equivalent", 57 / 300)]:
            row = execute_joint(b, energy, control, p, q, 0, a)
            rows.append(
                dict(
                    action=label,
                    activation_case=case,
                    cash_aud=row["reward_aud"],
                    activation_mwh=row["activation_energy_mwh"],
                    terminal_adjustment_aud=terminal * (row["energy_mwh"] - energy),
                    marked_value_aud=row["reward_aud"]
                    + terminal * (row["energy_mwh"] - energy),
                )
            )
    result = dict(
        description="Two feasible actions at the same initial context; illustrative assumptions, not historical market outcomes.",
        initial_mwh=energy,
        terminal_aud_mwh=terminal,
        price_aud_mwh=p,
        reserve_price_aud_mw_h=q,
        rows=rows,
        identity="delta_V = (p-wear-terminal/eta_discharge)*activation_MWh",
    )
    (OUT / "activation_counterexample.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def solar_context_example():
    import numpy as np

    b = Battery()
    prices = np.array([[100.0, 0.0]])
    loss, _, _ = joint_spo_gradient(
        prices, prices, np.array([0.0]), b, 20, 80, reserve_limit=0.0
    )
    actions = {
        "forecast_solar_0": solve_joint(
            b, 20, np.array([[[100.0, 0.0, 0.0]]]), 80, reserve_limit=0.0
        ).controls[0],
        "actual_solar_20_hindsight": solve_joint(
            b, 20, np.array([[[100.0, 0.0, 20.0]]]), 80, reserve_limit=0.0
        ).controls[0],
    }
    rows = []
    for label, action in actions.items():
        realized = execute_joint(b, 20, action, 100, 0, 20, 0)
        rows.append(
            dict(
                action=label,
                discharge_mw=realized["discharge_mw"],
                curtailed_mw=realized["curtailed_mw"],
                marked_value_aud=realized["reward_aud"]
                + 80 * (realized["energy_mwh"] - 20),
            )
        )
    result = dict(
        description="One interval, exact prices, wrong solar context; illustrates the scope of the surrogate guarantee, not historical performance.",
        fixed_context_price_spo_loss_aud=loss,
        rows=rows,
    )
    (OUT / "solar_context_counterexample.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def main():
    audit = json.loads((OUT / "verification.json").read_text())
    assert audit["status"] == "passed"
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    selected = json.loads((OUT / "selected.json").read_text())
    m = pd.read_csv(OUT / "metrics.csv")
    methods = [
        "energy_only",
        "rule",
        "A_point",
        "B_scenario",
        "C_joint_spo",
        "D_value_ridge",
    ]
    summary = m.pivot(
        index=["window", "method"], columns="activation_case", values="net_value_aud"
    )
    summary["stress_minus_none_aud"] = summary.synthetic_stress - summary.none
    summary.to_csv(OUT / "comparison.csv")
    signal_rows = []
    for window in c["windows"]:
        frame = pd.read_csv(ROOT / "data/expanded" / window["name"] / "market.csv")
        frame = frame.iloc[-window["test_days"] * 288 :]
        signal_rows.append(
            dict(
                window=window["name"],
                intervals=len(frame),
                sampling_minutes=5,
                price_min_aud_mwh=float(frame.RRP.min()),
                price_max_aud_mwh=float(frame.RRP.max()),
                price_spike_intervals_ge1000=int((frame.RRP >= 1000).sum()),
                negative_price_intervals=int((frame.RRP < 0).sum()),
                r6_min_aud_mw_h=float(frame.RAISE6SECRRP.min()),
                r6_max_aud_mw_h=float(frame.RAISE6SECRRP.max()),
                solar_max_mw=float(frame.solar_mw.max()),
            )
        )
    pd.DataFrame(signal_rows).to_csv(OUT / "signal_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, w in zip(axes, c["windows"]):
        summary.loc[w["name"]].loc[methods, ["none", "synthetic_stress"]].div(
            1000
        ).plot.bar(ax=ax)
        ax.set_title(
            "New calendar: Oct 1–14, 2025 (14 days)"
            if w["name"] == c["selection_window"]
            else "Regression: Nov 25–Dec 1, 2025 (7 days)"
        )
        ax.set_ylim(
            0,
            1.3
            * summary.loc[w["name"], ["none", "synthetic_stress"]].to_numpy().max()
            / 1000,
        )
        ax.set_ylabel("Inventory-adjusted gross value (thousand AUD)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=65)
        ax.legend(["No activation", "Synthetic stress"], fontsize=8)
    fig.savefig(OUT / "net_value.png", dpi=180)
    plt.close(fig)
    # Plot every input signal on each evaluation block; no smoothing/imputation.
    fig, axes = plt.subplots(3, 2, figsize=(12, 7), layout="constrained")
    for j, w in enumerate(c["windows"]):
        f = pd.read_csv(ROOT / "data/expanded" / w["name"] / "market.csv")
        start = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
        f = f.iloc[start : start + w["test_days"] * 288].copy()
        f["timestamp"] = pd.to_datetime(f.timestamp)
        for i, (signal, unit) in enumerate(
            [
                ("RRP", "Energy price (AUD/MWh)"),
                ("RAISE6SECRRP", "R6 price (AUD/MW/h)"),
                ("solar_mw", "Solar (MW)"),
            ]
        ):
            axes[i, j].plot(f.timestamp, f[signal], linewidth=0.7)
            axes[i, j].set_ylabel(unit)
            axes[i, j].tick_params(axis="x", rotation=25)
        axes[0, j].set_title(
            "New calendar: Oct 1–14, 2025"
            if w["name"] == c["selection_window"]
            else "Regression: Nov 25–Dec 1, 2025"
        )
    fig.savefig(OUT / "input_signals.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for w in c["windows"]:
        log = pd.read_csv(OUT / w["name"] / "training_log.csv")
        for lr, part in log.groupby("learning_rate"):
            curve = part.groupby("epoch").spo_plus_loss_aud.mean()
            ax.plot(curve.index, curve, label=f"{w['name']}, lr={lr:g}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean joint SPO+ training loss (AUD)")
    ax.legend(fontsize=7)
    fig.savefig(OUT / "training_loss.png", dpi=180)
    plt.close(fig)
    example = counterexample()
    solar_example = solar_context_example()
    fresh = summary.loc[c["selection_window"]]
    a = fresh.loc["A_point", "synthetic_stress"]
    d = fresh.loc["D_value_ridge", "synthetic_stress"]
    baseline = fresh.loc["energy_only", "synthetic_stress"]
    scenario = fresh.loc["B_scenario", "synthetic_stress"]
    lines = [
        "# Conditional solar–battery energy + R6 experiment",
        "",
        f"On the newly evaluated October 1–14 calendar block under synthetic activation stress, point joint MPC earned **AUD {a:,.2f}**, scenario MPC **AUD {scenario:,.2f}**, and value-selected ridge **AUD {d:,.2f}**. The energy-only point baseline earned **AUD {baseline:,.2f}**. These are inventory-adjusted gross operating values under assumed accepted/enabled capacity, not commercial profits.",
        "",
        f"Validation selected SPO+ checkpoint **`{selected['spo_checkpoint']}`**, ridge alpha **{selected['ridge_alpha']:g}**, and scenario family **`{selected['scenario_variant']}`** before test replay. The selected SPO+ checkpoint is the unchanged ridge initialization, so `C_joint_spo` exactly equals `A_point`: actual joint weight training ran, but its candidates failed to improve validation. No DFL revenue gain is demonstrated.",
        "",
        "## What was executed",
        "",
        "Six labeled controllers, two activation cases and two chronological blocks. The new calendar block contains 14 days; November contains seven previously evaluated stress days and is a regression replay. Results are shown separately. `energy_only` uses zero reserve; `rule` uses a causal training-quantile rule; A uses ridge MSE training; B uses forecast-score-selected joint residual scenarios/CVaR; C uses joint SPO+ training and value-selected checkpoint; D selects ridge regularization by validation value. C is not an independent test algorithm after initialization wins. The energy-only runs are also identical across the two activation cases.",
        "",
        "## Economic comparison",
        "",
        "| Block / controller | No activation (AUD) | Synthetic stress (AUD) | Stress minus none (AUD) |",
        "|---|---:|---:|---:|",
    ]
    for w in c["windows"]:
        for method in methods:
            row = summary.loc[(w["name"], method)]
            lines.append(
                f"| {w['name']} / {method} | {row['none']:,.2f} | {row.synthetic_stress:,.2f} | {row.stress_minus_none_aud:+,.2f} |"
            )
    lines += [
        "",
        "### Synthetic-stress cash decomposition",
        "",
        "| Block / controller | Capacity cash (AUD) | Activation energy cash (AUD) | Activation (MWh) |",
        "|---|---:|---:|---:|",
    ]
    for window in c["windows"]:
        for method in methods:
            row = m[
                (m.window == window["name"])
                & (m.method == method)
                & (m.activation_case == "synthetic_stress")
            ].iloc[0]
            lines.append(
                f"| {window['name']} / {method} | {row.capacity_cash_aud:,.2f} | {row.activation_energy_cash_aud:,.2f} | {row.activation_energy_mwh:,.4f} |"
            )
    lines += [
        "",
        "These cash components are included in the net-value table, not added on top. Differences between planners cannot be attributed solely to reserve income: their energy decisions also differ. A compares directly with its own reserve-disabled `energy_only` baseline; B and D do not have a matched reserve-disabled planner in this bounded study.",
    ]
    lines += [
        "",
        "The difference between cases includes feedback changes to later actions and SOC, not just an activation charge added to the same whole-block schedule. Enabling reserve can earn capacity income while reducing energy-market opportunities. The two blocks have different lengths and exposure histories; do not compare their absolute totals as equal-duration samples.",
        "",
        "![Gross operating value by activation case](net_value.png)",
        "",
        "## Delivery and accounting",
        "",
        "The new MILP reserves both inverter/grid headroom and enough energy for a full 300-second request in the committed interval. This is a conservative engineering envelope, not a claim that R6 mandates five-minute sustain. Reserve is restricted to idle/discharging operation. Actual activation consumes SOC with discharge efficiency; metered energy cash, capacity income and wear are separate. Capacity MW are not multiplied by efficiency or activation. Infeasible commitments raise an error instead of silently reducing paid reserve.",
        "",
        "`none` requests zero response. `synthetic_stress` requests full response throughout three consecutive five-minute intervals each noon, plus a six-second ramp and hold through second 60 at 18:00 (57 full-power-equivalent seconds). The exact same requests are used for every controller. These are artificial stress scenarios, not reconstructed historical contingencies. Future activation is not an online observation. Nominal planning/SPO+ assumes zero activation; feedback uses actual post-event SOC.",
        "",
        "The 4 MW eligible-capacity ceiling and ideal response are assumptions. This prototype does not reproduce NEMDE offer clearing, registered trapeziums, hardware droop/control dynamics, metering verification, ramped reference trajectories, network constraints, marginal losses, PFR/FPP incentives or recovery charges. The notional solar/battery co-location is hypothetical. No registration, measured FCAS compliance or production-bidder claim follows.",
        "",
        f"Independent audit passed **{audit['controller_runs']} controller/block/case runs**, **{audit['controller_intervals']:,} executed intervals**, **{audit['unique_raw_archives_hashed']} unique raw archive hashes** and **{audit['mature_error_access_records']:,} mature-error access records**. It reconstructs dispatch, delivery energy, base/activation/capacity cash, continuous inventory, daily CVaR, selection and prior-test overlap. See [verification](verification.json). Counts include equivalent ablations, not independent statistical replications.",
        "",
        "Unit checks cover reserve rejection, repeated full activation near empty SOC, unexpected solar/connection headroom, finite-difference joint SPO+ gradients, train-target mutation and online future-label mutation. Previous V2 numerical results are unchanged and frozen under `v2-decision-focus-baseline`.",
        "",
        "Two scenario-MPC intervals report relative MIP gap 1.0. The diagnostic replay reproduces the same idle action and objective 7.31e-17 AUD versus dual bound 0: the relative ratio is large only because the objective is effectively zero. Both replay solves report success. Original absolute bounds were not logged, so the diagnostic is labeled a replay, not reconstructed original telemetry. The saved relative gaps remain unchanged; the audit requires an explained replay for every flagged row. See [solver diagnostics](solver_gap_diagnostics.json).",
        "",
        "## A small mechanism, not a new theorem",
        "",
        "For a fixed feasible base action and a linear terminal energy mark v, activation changes one-step marked value by `(p - wear - v/eta_discharge) * activation_MWh`. The capacity payment does not change. With a full 20 MWh battery, energy price 0, reserve price 12 AUD/MW/h, terminal mark 80 and a 4 MW action:",
        "",
        "| Feasible action | No activation | 57-second-equivalent request |",
        "|---|---:|---:|",
    ]
    ex = pd.DataFrame(example["rows"]).pivot(
        index="action", columns="activation_case", values="marked_value_aud"
    )
    for label in ["idle", "reserve_4mw"]:
        lines.append(
            f"| {label} | AUD {ex.loc[label, 'none']:,.4f} | AUD {ex.loc[label, '57_second_equivalent']:,.4f} |"
        )
    lines += [
        "",
        "Both actions are physically feasible. A positive capacity payment can rank reserve above idle in the nominal objective and below it after delivery. This is an illustrative single-context counterexample, not a historical revenue estimate or an explanation proven for every controller loss. See [numeric example](activation_counterexample.json).",
        "",
        "## What a zero surrogate loss does not guarantee",
        "",
        f"A second executable example has exact prices and zero fixed-context price SPO+ loss, yet an incorrect solar feasible set loses AUD {solar_example['rows'][1]['marked_value_aud'] - solar_example['rows'][0]['marked_value_aud']:,.4f} of realized one-step marked value versus a solar-hindsight action. Both are evaluated at the same actual solar. A fixed-solar price surrogate does not bound regret arising from solar mismatch or the full feedback trajectory. This illustrates a limitation, not a defect in the SPO+ theorem. See [numeric solar-context example](solar_context_counterexample.json).",
        "",
        "## Signals, learning and paper direction",
        "",
        "![Every evaluation input signal](input_signals.png)",
        "",
        "![Training losses](training_loss.png)",
        "",
        "The new October calendar block contains two price intervals at or above AUD 1,000/MWh; November contains six. Both reach AUD 20,300/MWh. See [signal summary](signal_summary.csv). These are observed properties of the frozen windows, not criteria used to choose replacement test dates. Solar telemetry is observed production and can already reflect historical curtailment; it is not unconstrained plant availability. Full decompositions, passive-solar incremental value, worst day, empirical daily CVaR and timing are in [metrics.csv](metrics.csv), with daily and per-interval files by block. Forecast scores are saved separately and never used for test reselection. Do not infer that a lower training loss or CRPS must imply higher operating value.",
        "",
        "Close prior work already covers reserve DFL, storage SPO+, multi-market RL and activation energy. The possible paper contribution is a controlled failure/mechanism benchmark, subject to broader confirmation. Current one-seed, short-block, linear-model and synthetic-activation evidence is insufficient for a general advantage claim. The [paper research agenda](../../docs/paper/research_agenda.md) defines hypotheses, stronger baselines, nonanticipative recourse ablations, frequency/acceptance validation, locked multi-season data and appropriate uncertainty estimates.",
        "",
        "## Reproduce",
        "",
        "```bash\nPYTHONPATH=src python scripts/download_fcas.py\nPYTHONPATH=src python scripts/run_fcas.py\nPYTHONPATH=src python scripts/diagnose_fcas_solver.py\npython scripts/verify_fcas.py\nPYTHONPATH=src python scripts/report_fcas.py\npytest -q\n```",
        "",
        "Raw archives/processed market CSVs are excluded from Git. The new September/October data use consolidated monthly archives because daily retention no longer covers them. Event-time observations are used; contemporaneous publication vintages are not reconstructed. The November data retain their original daily-archive provenance. Source and input hashes prevent silent cache reuse after numerical changes.",
        "",
        "[Frozen protocol](../../docs/fcas_protocol.md) · [Rules and literature review](../../docs/research/fcas_review.md) · [Research agenda](../../docs/paper/research_agenda.md) · [Previous decision-focused experiment](../decision_focus/README.md)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
