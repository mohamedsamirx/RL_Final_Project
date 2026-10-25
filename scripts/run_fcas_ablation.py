"""Matched FCAS-off intervention with all existing forecasts/selection held fixed."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from run_fcas import simulate, load
from solar_bidding.fcas_learning import JointForecaster, JointEnsemble

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/fcas_ablation"


def main():
    OUT.mkdir(exist_ok=True)
    c = json.loads((ROOT / "configs/fcas.json").read_text())
    selected = json.loads((ROOT / "reports/fcas/selected.json").read_text())
    files = [
        Path(__file__),
        ROOT / "scripts/run_fcas.py",
        ROOT / "configs/fcas.json",
        ROOT / "reports/fcas/selected.json",
        *sorted((ROOT / "src/solar_bidding").glob("*.py")),
    ]
    spec = dict(
        intervention="reserve_limit_mw=0 only; no retraining or reselection; original joint-trained C frozen",
        fingerprints={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        activation_cases=c["activation_cases"],
        selection=selected,
        interpretation="Post-review matched intervention on known test blocks, not new generalization evidence",
        equivalences="Reserve-off cash/actions independent of activation. C init equals A; equivalent cells reuse A. Reused cells are not counted as new solves.",
    )
    path = OUT / "run_spec.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec, "Source drift"
    else:
        path.write_text(json.dumps(spec, indent=2) + "\n")
    rows = []
    new_runs = 0
    intervals = 0
    for w in c["windows"]:
        frame = load(w)
        target = OUT / w["name"]
        target.mkdir(exist_ok=True)
        start = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
        end = start + w["test_days"] * 288
        off = dict(c, reserve_limit_mw=0.0)
        for method in ["rule", "A_point", "B_scenario", "C_joint_spo", "D_value_ridge"]:
            original = ROOT / "reports/fcas" / w["name"]
            result_path = target / f"{method}_off_metrics.json"
            if method == "A_point":
                metrics = json.loads(
                    (original / "energy_only_none_metrics.json").read_text()
                )
                source_kind = "original matched A energy-only run"
            elif method == "C_joint_spo" and selected["spo_checkpoint"] == "init":
                metrics = json.loads(
                    (original / "energy_only_none_metrics.json").read_text()
                )
                source_kind = (
                    "A off equivalence: selected C weights equal ridge initialization"
                )
            elif result_path.exists():
                metrics = json.loads(result_path.read_text())
                source_kind = "new reserve-disabled run (resumed)"
                new_runs += 1
                intervals += end - start
            else:
                if method == "B_scenario":
                    model = JointEnsemble(frame, c, selected["scenario_variant"])
                elif method == "D_value_ridge":
                    model = JointForecaster(frame, c, alpha=selected["ridge_alpha"])
                elif method == "C_joint_spo":
                    with np.load(original / "joint_checkpoints.npz") as weights:
                        model = JointForecaster(
                            frame, c, weights[selected["spo_checkpoint"]]
                        )
                else:
                    model = JointForecaster(frame, c)
                tr, daily, metrics = simulate(
                    frame, off, model, start, end, method, "none", progress=True
                )
                tr.to_csv(target / f"{method}_off_trajectory.csv", index=False)
                daily.to_csv(target / f"{method}_off_daily.csv", index=False)
                if model.trace:
                    pd.DataFrame(model.trace).to_csv(
                        target / f"{method}_off_maturity.csv", index=False
                    )
                result_path.write_text(json.dumps(metrics, indent=2) + "\n")
                source_kind = "new reserve-disabled run"
                new_runs += 1
                intervals += end - start
            for case in c["activation_cases"]:
                enabled = json.loads(
                    (original / f"{method}_{case}_metrics.json").read_text()
                )
                rows.append(
                    dict(
                        window=w["name"],
                        method=method,
                        activation_case=case,
                        off_source=source_kind,
                        off_value_aud=metrics["net_value_aud"],
                        on_value_aud=enabled["net_value_aud"],
                        incremental_fcas_value_aud=enabled["net_value_aud"]
                        - metrics["net_value_aud"],
                        capacity_cash_aud=enabled["capacity_cash_aud"],
                        activation_energy_mwh=enabled["activation_energy_mwh"],
                    )
                )
            pd.DataFrame(rows).to_csv(OUT / "matched_comparison.csv", index=False)
            print("COMPLETE", w["name"], method, metrics["net_value_aud"], flush=True)
    table = pd.DataFrame(rows)
    effects = []
    for w in c["windows"]:
        t = table[table.window == w["name"]].set_index(["method", "activation_case"])
        p = (
            t.loc[("A_point", "synthetic_stress"), "incremental_fcas_value_aud"]
            - t.loc[("A_point", "none"), "incremental_fcas_value_aud"]
        )
        s = (
            t.loc[("B_scenario", "synthetic_stress"), "incremental_fcas_value_aud"]
            - t.loc[("B_scenario", "none"), "incremental_fcas_value_aud"]
        )
        effects.append(
            dict(
                window=w["name"],
                scenario_minus_point_activation_interaction_aud=s - p,
                meaning="Difference in activation effect on FCAS incremental value; deterministic paired comparison, no significance claim",
            )
        )
    pd.DataFrame(effects).to_csv(OUT / "factorial_interaction.csv", index=False)
    (OUT / "COMPLETE.json").write_text(
        json.dumps(
            dict(
                new_controller_runs=new_runs,
                new_controller_intervals=intervals,
                reused_equivalent_cells=True,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
