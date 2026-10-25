"""Render the complete locked evaluation and matched effects without reselection."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_confirmatory import model_for
from run_fcas import load, scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/confirmatory"


def main():
    audit = json.loads((OUT / "verification.json").read_text())
    assert audit["status"] == "passed"
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    paired = pd.read_csv(OUT / "matched_comparison.csv")
    unique = paired[paired.method != "C_joint_spo"].copy()
    methods = ["rule", "A_point", "B_scenario", "D_value_ridge"]
    windows = c["windows"]
    summaries = []
    effects = []
    signal_rows = []
    forecast_rows = []
    decomposition = []
    for w in windows:
        name = w["name"]
        frame = load(w)
        folder = OUT / name
        start = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
        end = start + w["test_days"] * 288
        test = frame.iloc[start:end]
        signal_rows.append(
            dict(
                window=name,
                intervals=len(test),
                sampling_minutes=5,
                energy_min_aud_mwh=float(test.RRP.min()),
                energy_max_aud_mwh=float(test.RRP.max()),
                negative_price_intervals=int((test.RRP < 0).sum()),
                spike_intervals_ge1000=int((test.RRP >= 1000).sum()),
                r6_min_aud_mw_h=float(test.RAISE6SECRRP.min()),
                r6_max_aud_mw_h=float(test.RAISE6SECRRP.max()),
                solar_max_mw=float(test.solar_mw.max()),
            )
        )
        for method in methods:
            rows = unique[
                (unique.window == name) & (unique.method == method)
            ].set_index("activation_case")
            summaries.append(
                dict(
                    window=name,
                    method=method,
                    off_value_aud=rows.loc["none", "off_value_aud"],
                    on_none_value_aud=rows.loc["none", "on_value_aud"],
                    on_stress_value_aud=rows.loc["synthetic_stress", "on_value_aud"],
                    reserve_effect_none_aud=rows.loc[
                        "none", "incremental_fcas_value_aud"
                    ],
                    reserve_effect_stress_aud=rows.loc[
                        "synthetic_stress", "incremental_fcas_value_aud"
                    ],
                )
            )
            off = json.loads((folder / f"{method}_off_none_metrics.json").read_text())
            for case in c["activation_cases"]:
                on = json.loads(
                    (folder / f"{method}_on_{case}_metrics.json").read_text()
                )
                parts = dict(
                    base_energy_change_aud=on["base_energy_cash_aud"]
                    - off["base_energy_cash_aud"],
                    capacity_change_aud=on["capacity_cash_aud"]
                    - off["capacity_cash_aud"],
                    activation_cash_change_aud=on["activation_energy_cash_aud"]
                    - off["activation_energy_cash_aud"],
                    negative_wear_change_aud=off["degradation_aud"]
                    - on["degradation_aud"],
                    terminal_inventory_change_aud=on["terminal_aud_mwh"]
                    * (on["final_energy_mwh"] - off["final_energy_mwh"]),
                )
                total = on["net_value_aud"] - off["net_value_aud"]
                np.testing.assert_allclose(sum(parts.values()), total, atol=2e-5)
                decomposition.append(
                    dict(
                        window=name,
                        method=method,
                        activation_case=case,
                        **parts,
                        total_aud=total,
                    )
                )
        t = unique[unique.window == name].set_index(["method", "activation_case"])
        effect = {
            case: float(
                t.loc[("B_scenario", case), "incremental_fcas_value_aud"]
                - t.loc[("A_point", case), "incremental_fcas_value_aud"]
            )
            for case in c["activation_cases"]
        }
        effects.append(
            dict(
                window=name,
                scenario_minus_point_reserve_effect_none_aud=effect["none"],
                scenario_minus_point_reserve_effect_stress_aud=effect[
                    "synthetic_stress"
                ],
                three_way_interaction_aud=effect["synthetic_stress"] - effect["none"],
            )
        )
        for method in ["A_point", "B_scenario", "D_value_ridge"]:
            path = folder / f"{method}_forecast_scores.csv"
            if not path.exists():
                scores(frame, c, model_for(frame, c, method), start, end).to_csv(
                    path, index=False
                )
            f = pd.read_csv(path).assign(window=name, method=method)
            forecast_rows.append(f)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT / "factorial_effects.csv", index=False)
    pd.DataFrame(decomposition).to_csv(OUT / "value_decomposition.csv", index=False)
    pd.DataFrame(signal_rows).to_csv(OUT / "signal_summary.csv", index=False)
    forecast_all = pd.concat(forecast_rows, ignore_index=True)
    forecast_all.to_csv(OUT / "forecast_scores.csv", index=False)
    forecast_summary = forecast_all.groupby(["window", "method", "signal"])[
        ["crps", "normalized_crps", "ensemble_mse"]
    ].mean()
    forecast_summary.to_csv(OUT / "forecast_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, w in zip(axes, windows):
        f = summary[summary.window == w["name"]].set_index("method").loc[methods]
        f[["off_value_aud", "on_none_value_aud", "on_stress_value_aud"]].div(
            1000
        ).plot.bar(ax=ax)
        maximum = float(
            f[["off_value_aud", "on_none_value_aud", "on_stress_value_aud"]]
            .to_numpy()
            .max()
            / 1000
        )
        minimum = min(
            0.0,
            float(
                f[["off_value_aud", "on_none_value_aud", "on_stress_value_aud"]]
                .to_numpy()
                .min()
                / 1000
            ),
        )
        ax.set_ylim(
            minimum - 0.04 * (maximum - minimum), maximum + 0.35 * (maximum - minimum)
        )
        ax.set_title(
            f"{w['name'].split('_')[0].title()} locked block ({w['test_days']} days)"
        )
        ax.set_ylabel("Inventory-adjusted gross value (thousand AUD)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=40)
        ax.legend(
            [
                "Reserve disabled",
                "Enabled / no activation",
                "Enabled / synthetic stress",
            ],
            fontsize=7,
        )
    fig.savefig(OUT / "operating_value.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, w in zip(axes, windows):
        f = summary[summary.window == w["name"]].set_index("method").loc[methods]
        f[["reserve_effect_none_aud", "reserve_effect_stress_aud"]].plot.bar(ax=ax)
        low = min(
            0.0,
            float(
                f[["reserve_effect_none_aud", "reserve_effect_stress_aud"]]
                .to_numpy()
                .min()
            ),
        )
        high = max(
            0.0,
            float(
                f[["reserve_effect_none_aud", "reserve_effect_stress_aud"]]
                .to_numpy()
                .max()
            ),
        )
        span = max(high - low, 1.0)
        ax.set_ylim(low - 0.05 * span, high + 0.35 * span)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_title(f"{w['name'].split('_')[0].title()} ({w['test_days']} days)")
        ax.set_ylabel("Matched enabled minus disabled value (AUD)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=40)
        ax.legend(
            handles=[ax.containers[0], ax.containers[1]],
            labels=["No activation", "Synthetic stress"],
            fontsize=8,
        )
    fig.savefig(OUT / "reserve_contribution.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(12, 7), layout="constrained")
    for j, w in enumerate(windows):
        frame = load(w).iloc[-w["test_days"] * 288 :]
        for i, (column, label) in enumerate(
            [
                ("RRP", "Energy price (AUD/MWh)"),
                ("RAISE6SECRRP", "R6 price (AUD/MW/h)"),
                ("solar_mw", "Observed solar (MW)"),
            ]
        ):
            axes[i, j].plot(frame.timestamp, frame[column], linewidth=0.7)
            axes[i, j].set_ylabel(label)
            axes[i, j].tick_params(axis="x", rotation=25)
        axes[0, j].set_title(w["name"].replace("_", " "))
    fig.savefig(OUT / "input_signals.png", dpi=180)
    plt.close(fig)
    lines = [
        "# Locked December/March controller evaluation",
        "",
        "The dates and selection rule were locked during V3, before these controller outcomes were evaluated. This study uses the fixed September A/B/D settings and the completed V3 SPO+ selector. No selector, date or model family was retuned on these test results. It is a local predeclared evaluation, not public preregistration or independent data acquisition.",
        "",
        "**C is an initialization fallback:** the predeclared three-seed selector chose init. New local ridge models are fitted on each block's first 14 days; all three seed initializations are verified equal to A. They reuse A's results explicitly. There are zero new SPO+ gradient updates and no demonstrated trained-SPO+ advantage.",
        "",
        "**Observed pattern:** point MPC beats the scenario pipeline in December, while the scenario pipeline beats point MPC in March. Allowing reserve reduces all four pipelines' realized marked value in both blocks, including the no-activation condition. This is a result for these forecasts/policies and conditional model, not a statement that the best attainable value of reserve access is negative.",
        "",
        "Both locked blocks contain zero energy-price intervals at or above AUD 1,000/MWh. They test chronological transfer in ordinary-price regimes, not new extreme-spike protection. Prior spike-regression results stay separate and unchanged.",
        "",
        "## Complete operating-value comparison",
        "",
        "Values are AUD gross operating cash less modeled wear, plus the change in stored energy at a common training-median mark. Capacity is assumed accepted/enabled; activation is synthetic. Raw cash and component ledgers are saved separately. Neither commercial profit nor actual FCAS delivery is established.",
        "",
        "| Locked block / controller | Reserve disabled | Enabled, no activation | Enabled, synthetic stress |",
        "|---|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.window} / {row.method} | {row.off_value_aud:,.2f} | {row.on_none_value_aud:,.2f} | {row.on_stress_value_aud:,.2f} |"
        )
    lines += [
        "",
        "C (seeds 42/43/44) equals A in every condition; it is not another independent controller. The rule, point, scenario and value-selected ridge pipelines are all retained, including unfavorable outcomes.",
        "",
        "![Operating value](operating_value.png)",
        "",
        "## Matched reserve contribution",
        "",
        "| Block / controller | Enabled minus disabled, no activation | Enabled minus disabled, synthetic stress |",
        "|---|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.window} / {row.method} | {row.reserve_effect_none_aud:+,.2f} | {row.reserve_effect_stress_aud:+,.2f} |"
        )
    lines += [
        "",
        "These differences isolate allowing reserve for the same frozen controller, not the value of capacity payments alone. Energy scheduling, curtailment, activation, wear and terminal inventory may change. [value_decomposition.csv](value_decomposition.csv) reconstructs every difference exactly.",
        "",
        "![Reserve contribution](reserve_contribution.png)",
        "",
        "## Factorial interpretation",
        "",
        "| Block | Scenario minus point reserve effect, no activation | Same difference under stress | Change under stress |",
        "|---|---:|---:|---:|",
    ]
    for row in effects:
        lines.append(
            f"| {row['window']} | {row['scenario_minus_point_reserve_effect_none_aud']:+,.2f} | {row['scenario_minus_point_reserve_effect_stress_aud']:+,.2f} | {row['three_way_interaction_aud']:+,.2f} |"
        )
    lines += [
        "",
        "The point/scenario contrast compares configured pipelines, including forecast centering and CVaR. It does not isolate probabilistic information alone. Scenario paths model price and solar uncertainty, not a learned activation distribution. Results across these two short blocks do not establish a general winner or an actual contingency probability. No five-minute independence, statistical significance, annualized profit or emissions inference is made.",
        "",
        "The three-way interaction is positive on these new blocks (+AUD 6.31 in December, +AUD 84.07 in March), unlike its negative sign on the earlier October/November regression blocks. That is descriptive regime dependence, not a replicated universal benefit of probabilistic planning or a statistical interaction test.",
        "",
        "## Forecast accuracy versus decision value",
        "",
        "The December point-planner comparison is particularly useful: D's energy-price forecast MSE is 900.02 versus A's 1,194.45, yet its enabled/stress value is AUD 10,815.66 versus A's AUD 11,850.56. Both use the same point MPC and solar forecaster. This is a bounded counterexample to assuming a lower average price error guarantees more realized value; it does not show that improving a forecast generally causes losses.",
        "",
        "Forecast scores summarize complete six-hour horizons at hourly origins, whereas control executes every five minutes and replans. They are not identical loss functions or observation counts. In March, B improves forecast scores and value together. See [forecast_summary.csv](forecast_summary.csv) for every signal and method, including counterexamples to any universal ranking claim.",
        "",
        "## Data, forecasts and original solver evidence",
        "",
        "![Every used market/solar signal](input_signals.png)",
        "",
        "Exact monthly observations cover both locked windows without gaps, duplicate intervals or interpolation. Raw archive sizes, URLs and SHA256 manifests remain under the corresponding `data/expanded` directories; market CSVs and raw ZIPs are excluded from Git. Solar is scaled observed NYNGAN1 production, not unconstrained availability. Historical publication vintages are not reconstructed. Raw monthly archives could already contain some observations before this evaluation.",
        "",
        "Forecast scores are computed after execution from complete within-test horizons and never used for selection. [forecast_scores.csv](forecast_scores.csv) contains marginal empirical CRPS, normalization by training standard deviation and ensemble MSE. C has the same forecasts as A. Forecast-score differences alone do not establish decision-value improvements.",
        "",
        f"Independent audit passed **{audit['actual_controller_runs']} actually executed controller/block/case runs**, **{audit['actual_controller_intervals']:,} actual intervals**, **{audit['unique_raw_archives_hashed']} unique archive hashes**, **{audit['original_solver_records']:,} original solver records**, and **{audit['mature_error_access_records']:,} mature-error accesses**. The 56 logical cells and 28 method/seed/activation pairs include explicitly identified equivalences and are not 56 independent runs.",
        "",
        f"There are {audit['relative_gap_flags_with_original_bounds']} relative-gap flags above the requested relative tolerance. Every flagged solve is checked against its original absolute primal–dual bound, not a later reconstruction. All solves pass the 1e-6 relative criterion or the 1e-6 AUD absolute criterion. Rule cases have no optimization calls.",
        "",
        "The preserved frozen config contains three inherited narrative strings referring to the earlier October study. They are non-operative; structured `windows` and `fixed_selection` define this execution. [metadata_notes.json](metadata_notes.json) records the descriptive corrections without rewriting the frozen snapshot or changing any numerical setting.",
        "",
        "## Limits and next deliverable",
        "",
        "The 4 MW eligibility ceiling, ideal response, accepted capacity, constant interval base schedule and full-interval energy guard are model assumptions. NEMDE clearing, registration, measured fast-service compliance, hardware response, PFR/FPP, recovery charges, network constraints, loss factors, capex and detailed degradation remain outside the model. Newly evaluated periods strengthen a bounded chronological comparison, not a commercial or universal-learning claim.",
        "",
        "Next: use these audited outputs for the interactive project website and poster, with one central message about forecasting/decision objectives and matched reserve obligations. Preserve this study rather than tune models to make these test periods favorable.",
        "",
        "## Reproduce",
        "",
        "```bash\nPYTHONPATH=src python scripts/download_confirmatory.py\nPYTHONPATH=src python scripts/run_confirmatory.py\npython scripts/verify_confirmatory.py\nPYTHONPATH=src python scripts/report_confirmatory.py\npytest -q\n```",
        "",
        "[Audit](verification.json) · [Protocol](../../docs/confirmatory_protocol.md) · [Original date lock](../../configs/confirmatory_lock.json) · [V3 evidence](../v3_results.md) · [Exposure audit](exposure_audit.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
