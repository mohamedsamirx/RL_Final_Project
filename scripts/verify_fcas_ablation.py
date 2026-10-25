"""Independent physics and factorial arithmetic checks for matched FCAS ablation."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/fcas_ablation"


def near(a, b):
    np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-9)


def main():
    frozen = json.loads((ROOT / "reports/archive/v3_freeze/manifest.json").read_text())
    for path, digest in frozen["files"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    spec = json.loads((OUT / "run_spec.json").read_text())
    for path, digest in spec["fingerprints"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    original_spec = json.loads((ROOT / "reports/fcas/run_spec.json").read_text())
    for path, digest in original_spec["fingerprints"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    c = json.loads((ROOT / "configs/fcas.json").read_text())
    b = c["battery"]
    table = pd.read_csv(OUT / "matched_comparison.csv")
    assert len(table) == 20
    count = 0
    intervals = 0
    for w in c["windows"]:
        original = ROOT / "reports/fcas" / w["name"]
        source_frame = pd.read_csv(ROOT / "data/expanded" / w["name"] / "market.csv")
        first = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
        expected = source_frame.iloc[first : first + w["test_days"] * 288].reset_index(
            drop=True
        )
        for method in ["rule", "A_point", "B_scenario", "C_joint_spo", "D_value_ridge"]:
            if method in ["A_point", "C_joint_spo"]:
                tr_path = original / "energy_only_none_trajectory.csv"
                m_path = original / "energy_only_none_metrics.json"
            else:
                tr_path = OUT / w["name"] / f"{method}_off_trajectory.csv"
                m_path = OUT / w["name"] / f"{method}_off_metrics.json"
                count += 1
                intervals += w["test_days"] * 288
            tr = pd.read_csv(tr_path)
            m = json.loads(m_path.read_text())
            assert len(tr) == w["test_days"] * 288
            assert np.isfinite(tr.select_dtypes(include="number")).all().all()
            assert tr.mip_gap.max() <= 1e-6 + 1e-9
            assert np.array_equal(
                pd.to_datetime(tr.timestamp), pd.to_datetime(expected.timestamp)
            )
            near(tr.price, expected.RRP)
            near(tr.solar_mw, expected.solar_mw)
            assert tr.curtailed_mw.min() >= -1e-6
            assert (tr.curtailed_mw - tr.solar_mw).max() < 1e-6
            near(tr.enabled_reserve_mw, 0)
            near(tr.capacity_cash_aud, 0)
            near(tr.activation_energy_mwh, 0)
            charge, discharge = tr.charge_mw, tr.discharge_mw
            near(tr.energy_before_mwh.iloc[0], b["initial_mwh"])
            near(tr.energy_before_mwh.iloc[1:], tr.energy_mwh.iloc[:-1])
            near(
                tr.energy_mwh,
                tr.energy_before_mwh
                + b["eta_charge"] * charge / 12
                - discharge / (12 * b["eta_discharge"]),
            )
            assert (
                tr.energy_mwh.min() >= -1e-6
                and tr.energy_mwh.max() <= b["capacity_mwh"] + 1e-6
            )
            assert np.minimum(charge, discharge).max() < 1e-6
            assert min(charge.min(), discharge.min()) >= -1e-6
            assert max(charge.max(), discharge.max()) <= b["power_mw"] + 1e-6
            export = tr.solar_mw - tr.curtailed_mw + discharge - charge
            assert export.abs().max() <= b["connection_mw"] + 1e-6
            cash = (
                tr.price * export / 12
                - b["degradation_aud_mwh"] * (charge + discharge) / 12
            )
            near(cash, tr.reward_aud)
            near(cash.sum(), m["cash_aud"])
            net = cash.sum() + m["terminal_aud_mwh"] * (
                tr.energy_mwh.iloc[-1] - b["initial_mwh"]
            )
            near(net, m["net_value_aud"])
            for case in c["activation_cases"]:
                row = table[
                    (table.window == w["name"])
                    & (table.method == method)
                    & (table.activation_case == case)
                ]
                assert len(row) == 1
                row = row.iloc[0]
                on = json.loads(
                    (original / f"{method}_{case}_metrics.json").read_text()
                )
                near(row.off_value_aud, net)
                near(row.on_value_aud, on["net_value_aud"])
                near(row.incremental_fcas_value_aud, on["net_value_aud"] - net)
            if method == "B_scenario":
                trace = pd.read_csv(OUT / w["name"] / "B_scenario_off_maturity.csv")
                assert (trace.latest_target_index < trace.decision_index).all()
                reference = pd.read_csv(original / "B_scenario_none_maturity.csv")
                assert list(trace.columns) == list(reference.columns)
                for column in trace.columns:
                    if pd.api.types.is_numeric_dtype(trace[column]):
                        near(trace[column], reference[column])
                    else:
                        assert trace[column].equals(reference[column])
    effects = []
    for w in c["windows"]:
        group = table[table.window == w["name"]].set_index(
            ["method", "activation_case"]
        )
        values = {
            case: float(
                group.loc[("B_scenario", case), "incremental_fcas_value_aud"]
                - group.loc[("A_point", case), "incremental_fcas_value_aud"]
            )
            for case in c["activation_cases"]
        }
        effects.append(
            dict(
                window=w["name"],
                scenario_minus_point_reserve_effect_none_aud=values["none"],
                scenario_minus_point_reserve_effect_stress_aud=values[
                    "synthetic_stress"
                ],
                three_way_interaction_aud=values["synthetic_stress"] - values["none"],
            )
        )
    pd.DataFrame(effects).to_csv(OUT / "verified_factorial_effects.csv", index=False)
    result = dict(
        status="passed",
        new_controller_runs=count,
        new_controller_intervals=intervals,
        matched_method_activation_pairs=len(table),
        baseline_files_unchanged=True,
        meaning="Reserve limit intervention with controller training and selection fixed; original C and activation-disabled equivalent cells reused explicitly; known test periods, not new generalization",
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
