"""Build V3 matched-inference and reproducibility reports from audited artifacts."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/fcas_ablation"


def main():
    audit = json.loads((OUT / "verification.json").read_text())
    assert audit["status"] == "passed"
    table = pd.read_csv(OUT / "matched_comparison.csv")
    c = json.loads((ROOT / "configs/fcas.json").read_text())
    decomposition = []
    for row in table.itertuples():
        original = ROOT / "reports/fcas" / row.window
        if row.method in ["A_point", "C_joint_spo"]:
            off = json.loads((original / "energy_only_none_metrics.json").read_text())
        else:
            off = json.loads(
                (OUT / row.window / f"{row.method}_off_metrics.json").read_text()
            )
        on = json.loads(
            (original / f"{row.method}_{row.activation_case}_metrics.json").read_text()
        )
        parts = dict(
            base_energy_cash_change_aud=on["base_energy_cash_aud"]
            - off["base_energy_cash_aud"],
            capacity_cash_change_aud=on["capacity_cash_aud"] - off["capacity_cash_aud"],
            activation_cash_change_aud=on["activation_energy_cash_aud"]
            - off["activation_energy_cash_aud"],
            negative_wear_change_aud=off["degradation_aud"] - on["degradation_aud"],
            terminal_inventory_change_aud=on["terminal_aud_mwh"]
            * (on["final_energy_mwh"] - off["final_energy_mwh"]),
        )
        np.testing.assert_allclose(
            sum(parts.values()), row.incremental_fcas_value_aud, atol=2e-5
        )
        decomposition.append(
            dict(
                window=row.window,
                method=row.method,
                activation_case=row.activation_case,
                **parts,
                total_incremental_fcas_value_aud=row.incremental_fcas_value_aud,
            )
        )
    pd.DataFrame(decomposition).to_csv(OUT / "value_decomposition.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, w in zip(axes, c["windows"]):
        pivot = table[table.window == w["name"]].pivot(
            index="method",
            columns="activation_case",
            values="incremental_fcas_value_aud",
        )
        pivot[["none", "synthetic_stress"]].plot.bar(ax=ax)
        ax.axhline(0, color="black", linewidth=0.7)
        bottom = float(pivot[["none", "synthetic_stress"]].to_numpy().min())
        top = float(pivot[["none", "synthetic_stress"]].to_numpy().max())
        span = top - bottom
        ax.set_ylim(bottom - 0.05 * span, top + 0.35 * span)
        ax.set_ylabel("Matched reserve-enabled minus disabled value (AUD)")
        ax.set_title(
            "October regression (14 days)"
            if w["name"] == "october_fcas_fresh"
            else "November regression (7 days)"
        )
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=55)
        ax.legend(
            handles=[ax.containers[0], ax.containers[1]],
            labels=["No activation", "Synthetic stress"],
            fontsize=8,
        )
    fig.savefig(OUT / "matched_reserve_value.png", dpi=180)
    plt.close(fig)
    lines = [
        "# V3: what is the incremental value of allowing FCAS?",
        "",
        "This matched ablation holds each controller, trained weights, forecasting, risk penalty and selected hyperparameters fixed and changes only its reserve limit from 4 MW to zero. These are post-review replays of known October/November periods, not new generalization evidence. Original enabled runs are preserved unchanged.",
        "",
        "**Matched attribution finding:** scenario MPC's higher October total value is not evidence of a positive FCAS contribution. Under synthetic activation, its own reserve-enabled value is AUD 161.91 below its own energy-only value. Point MPC gains AUD 387.91.",
        "",
        "| Block / controller | FCAS contribution, no activation | FCAS contribution, synthetic stress |",
        "|---|---:|---:|",
    ]
    for window in c["windows"]:
        for method in ["rule", "A_point", "B_scenario", "C_joint_spo", "D_value_ridge"]:
            rows = table[
                (table.window == window["name"]) & (table.method == method)
            ].set_index("activation_case")
            lines.append(
                f"| {window['name']} / {method} | AUD {rows.loc['none', 'incremental_fcas_value_aud']:+,.2f} | AUD {rows.loc['synthetic_stress', 'incremental_fcas_value_aud']:+,.2f} |"
            )
    lines += [
        "",
        "The October scenario controller earns AUD 57,150.88 without reserve and AUD 56,988.98 with reserve under synthetic stress. Comparing it with the different point controller's AUD 53,304.90 energy-only result would mix planner and reserve effects.",
        "",
        "![Matched reserve contribution](matched_reserve_value.png)",
        "",
        "## Factorial result",
        "",
        "Scenario-minus-point differences in reserve contribution are negative on both blocks. Synthetic stress makes that difference another AUD 339.43 worse in October and AUD 681.96 worse in November relative to no activation. Thus this configured experiment does not support a claim that scenario planning gains a larger relative benefit from reserve participation under the chosen stress protocol. The scenario forecast models price/solar uncertainty, not a learned activation distribution. The point-versus-scenario factor compares configured pipelines: scenario centering and CVaR also differ, so it does not isolate the effect of probabilistic information alone. No significance or real-market contingency-rate inference is made.",
        "",
        "## Value decomposition and interpretation",
        "",
        "Reserve income is not incremental FCAS value. The exact decomposition is change in base energy cash + change in capacity cash + change in activation energy cash − change in wear + change in terminal inventory value. [value_decomposition.csv](value_decomposition.csv) verifies this identity for every pair. The rule controller's effect can include additional forced solar curtailment, so even its positive difference is not solely capacity income. These are gross conditional operating values, not commercial profits.",
        "",
        "Enabling reserve enlarges the model's feasible decision set, but a forecast-based receding-horizon controller can still lose realized value. Ex ante optimization under forecasts does not guarantee an ex post improvement under actual prices/solar and unmodeled requests.",
        "",
        "## Verification and reuse",
        "",
        f"Independent audit passes {audit['new_controller_runs']} new reserve-disabled block runs and {audit['new_controller_intervals']:,} new executed intervals, with 20 matched method/case pairs. A already had a matched disabled baseline. C selected its unchanged initialization and equals A. Reserve-disabled outcomes are invariant to activation when r=0, so duplicate cells are reused explicitly and do not inflate new-run counts.",
        "",
        "All baseline source/result hashes remain unchanged. See [verification](verification.json), [pair table](matched_comparison.csv), [factorial effects](verified_factorial_effects.csv) and the [frozen protocol](../../docs/v3_protocol.md). This intervention retains the original joint-trained C: it does not compare retraining C separately for each market task.",
        "",
        "## Reproduce",
        "",
        "```bash\nPYTHONPATH=src python scripts/run_fcas_ablation.py\npython scripts/verify_fcas_ablation.py\npython scripts/report_v3.py\n```",
        "",
        "Separate V3 work: [clean reproducibility](../v3_reproducibility/README.md), [multi-seed optimization diagnostic](../spo_optimization/README.md), and [locked confirmatory dates](../../configs/confirmatory_lock.json). The confirmatory study is locked but not claimed executed by this report.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(
        table[["window", "method", "activation_case", "incremental_fcas_value_aud"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
