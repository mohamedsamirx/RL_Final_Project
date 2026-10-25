"""Independent locked-date, physical, financial, solver and paired-effect audit."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/confirmatory"


def near(a, b):
    np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-9)


def main():
    spec = json.loads((OUT / "run_spec.json").read_text())
    c = spec["config"]
    completed = json.loads((OUT / "COMPLETE.json").read_text())
    assert completed["status"] == "complete"
    for path, digest in spec["fingerprints"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    lock = json.loads((ROOT / "configs/confirmatory_lock.json").read_text())
    assert (
        hashlib.sha256(
            (ROOT / "configs/confirmatory_lock.json").read_bytes()
        ).hexdigest()
        == c["confirmatory_lock_sha256"]
    )
    assert c["windows"] == lock["windows"] and not spec["selection_recomputed"]
    old = json.loads((ROOT / "reports/fcas/selected.json").read_text())
    probe = json.loads((ROOT / "reports/spo_optimization/selection.json").read_text())
    assert c["fixed_selection"] == dict(
        ridge_alpha=old["ridge_alpha"],
        scenario_variant=old["scenario_variant"],
        spo_checkpoint=probe["selected_checkpoint"],
        spo_seeds=probe["seeds"],
    )
    assert probe["selected_checkpoint"] == "init"
    b = c["battery"]
    archives = set()
    actual = []
    solver_rows = 0
    relative_flags = 0
    mature_rows = 0
    case_lookup = {}
    exposure = []
    for w in c["windows"]:
        folder = OUT / w["name"]
        data = ROOT / "data/expanded" / w["name"]
        market = pd.read_csv(data / "market.csv")
        expected = pd.date_range(
            pd.Timestamp(w["start"]) + pd.Timedelta(minutes=5),
            periods=w["days"] * 288,
            freq="5min",
        )
        assert np.array_equal(
            pd.to_datetime(market.timestamp).dt.tz_localize(None), expected
        )
        start = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
        end = start + w["test_days"] * 288
        truth = market.iloc[start:end].reset_index(drop=True)
        stamps = pd.to_datetime(truth.timestamp)
        assert (
            str(stamps.iloc[0]) == w["test_start"]
            and str(stamps.iloc[-1]) == w["test_end"]
        )
        for previous in lock["processed_exposure_inventory"]:
            assert not (
                pd.Timestamp(previous["first"]) <= stamps.iloc[-1]
                and pd.Timestamp(previous["last"]) >= stamps.iloc[0]
            ), previous["path"]
        exposure.append(
            dict(
                window=w["name"],
                test_start=str(stamps.iloc[0]),
                test_end=str(stamps.iloc[-1]),
                previous_processed_window_overlap=False,
            )
        )
        quality = json.loads((data / "quality.json").read_text())
        assert (
            not quality["price_interpolation_used"]
            and not quality["solar_interpolation_used"]
        )
        for entry in json.loads((data / "manifest.json").read_text()):
            path = ROOT / entry["file"]
            assert path.stat().st_size == entry["bytes"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
            archives.add(str(path))
        meta = json.loads((folder / "local_fit_metadata.json").read_text())
        assert (
            meta["last_training_target"] == c["train_days"] * 288 - 1
            and meta["spo_gradient_updates"] == 0
            and not meta["test_selection_performed"]
        )
        with np.load(folder / "local_model_weights.npz") as weights:
            assert (
                np.isfinite(weights["A_initial"]).all()
                and np.isfinite(weights["D_selected"]).all()
            )
            for seed in c["fixed_selection"]["spo_seeds"]:
                np.testing.assert_array_equal(
                    weights[f"C_seed_{seed}"], weights["A_initial"]
                )
        for method in ["rule", "A_point", "B_scenario", "D_value_ridge"]:
            reference_trace = None
            for mode, case in [
                ("off", "none"),
                ("on", "none"),
                ("on", "synthetic_stress"),
            ]:
                key = f"{method}_{mode}_{case}"
                tr = pd.read_csv(folder / f"{key}_trajectory.csv")
                m = json.loads((folder / f"{key}_metrics.json").read_text())
                assert len(tr) == len(truth) and np.array_equal(
                    pd.to_datetime(tr.timestamp), stamps
                )
                assert np.isfinite(tr.select_dtypes(include="number")).all().all()
                near(tr.price, truth.RRP)
                near(tr.reserve_price, truth.RAISE6SECRRP)
                near(tr.solar_mw, truth.solar_mw)
                charge, discharge, reserve = (
                    tr.charge_mw,
                    tr.discharge_mw,
                    tr.enabled_reserve_mw,
                )
                assert min(charge.min(), discharge.min(), reserve.min()) >= -1e-6
                assert (
                    charge.max() <= b["power_mw"] + 1e-6
                    and (discharge + reserve).max() <= b["power_mw"] + 1e-6
                )
                assert (
                    reserve.max()
                    <= (0 if mode == "off" else c["reserve_limit_mw"]) + 1e-6
                )
                assert np.minimum(charge, discharge + reserve).max() < 1e-6
                assert (
                    tr.curtailed_mw.min() >= -1e-6
                    and (tr.curtailed_mw - tr.solar_mw).max() < 1e-6
                )
                near(tr.energy_before_mwh.iloc[0], b["initial_mwh"])
                near(tr.energy_before_mwh.iloc[1:], tr.energy_mwh.iloc[:-1])
                nominal = (
                    tr.energy_before_mwh
                    + b["eta_charge"] * charge / 12
                    - discharge / (12 * b["eta_discharge"])
                )
                assert (
                    nominal.max() <= b["capacity_mwh"] + 1e-6
                    and (nominal - reserve / (12 * b["eta_discharge"])).min() >= -1e-6
                )
                activation = np.zeros(len(tr))
                if case == "synthetic_stress":
                    minute = stamps.dt.hour * 60 + stamps.dt.minute
                    activation[minute.isin([720, 725, 730])] = 1
                    activation[minute == 1080] = (6 / 2 + 54) / 300
                near(tr.activation_fraction, activation)
                activation_mwh = reserve * activation / 12
                near(tr.activation_energy_mwh, activation_mwh)
                near(tr.energy_mwh, nominal - activation_mwh / b["eta_discharge"])
                assert tr.energy_mwh.min() >= -1e-6
                export = tr.solar_mw - tr.curtailed_mw + discharge - charge
                near(tr.base_export_mw, export)
                near(tr.mean_export_mw, export + reserve * activation)
                near(tr.peak_export_mw, export + reserve)
                assert (
                    export.min() >= -b["connection_mw"] - 1e-6
                    and (export + reserve).max() <= b["connection_mw"] + 1e-6
                )
                base = tr.price * export / 12
                event = tr.price * activation_mwh
                capacity = tr.reserve_price * reserve / 12
                wear = b["degradation_aud_mwh"] * (
                    (charge + discharge) / 12 + activation_mwh
                )
                near(tr.base_energy_cash_aud, base)
                near(tr.activation_energy_cash_aud, event)
                near(tr.capacity_cash_aud, capacity)
                near(tr.degradation_aud, wear)
                cash = base + event + capacity - wear
                near(tr.reward_aud, cash)
                near(m["cash_aud"], cash.sum())
                terminal = float(market.RRP.iloc[: c["train_days"] * 288].median())
                near(m["terminal_aud_mwh"], terminal)
                net = cash.sum() + terminal * (
                    tr.energy_mwh.iloc[-1] - b["initial_mwh"]
                )
                near(m["net_value_aud"], net)
                near(m["capacity_cash_aud"], capacity.sum())
                near(m["activation_energy_mwh"], activation_mwh.sum())
                daily = pd.read_csv(folder / f"{key}_daily.csv")
                increments = []
                for day, offset in enumerate(range(0, len(tr), 288)):
                    block = tr.iloc[offset : offset + 288]
                    value = cash.iloc[offset : offset + 288].sum() + terminal * (
                        block.energy_mwh.iloc[-1] - block.energy_before_mwh.iloc[0]
                    )
                    passive = (
                        block.price
                        * np.minimum(block.solar_mw, b["connection_mw"])
                        / 12
                    ).sum()
                    near(daily.net_value_aud.iloc[day], value)
                    near(daily.passive_solar_aud.iloc[day], passive)
                    increments.append(value - passive)
                near(daily.incremental_value_aud, increments)
                near(m["incremental_value_aud"], sum(increments))
                near(m["worst_daily_incremental_aud"], min(increments))
                losses = -np.asarray(increments)
                tail = min(
                    z + np.maximum(losses - z, 0).mean() / (1 - c["cvar_alpha"])
                    for z in losses
                )
                near(m["daily_cvar_loss_75_aud"], tail)
                if method != "rule":
                    solver = pd.read_csv(folder / f"{key}_solver.csv")
                    assert (
                        len(solver) == len(tr)
                        and solver.success.all()
                        and (solver.status == 0).all()
                    )
                    assert (
                        np.isfinite(solver.select_dtypes(include="number")).all().all()
                    )
                    assert np.array_equal(pd.to_datetime(solver.timestamp), stamps)
                    reconstructed_gap = abs(
                        solver.primal_objective_aud - solver.dual_bound_aud
                    )
                    np.testing.assert_allclose(
                        solver.absolute_gap_aud, reconstructed_gap, atol=1e-8, rtol=1e-6
                    )
                    near(solver.relative_gap, tr.mip_gap)
                    assert (
                        (solver.relative_gap <= 1e-6 + 1e-9)
                        | (solver.absolute_gap_aud <= 1e-6 + 1e-9)
                    ).all()
                    relative_flags += int((solver.relative_gap > 1e-6 + 1e-9).sum())
                    solver_rows += len(solver)
                if method == "B_scenario":
                    trace = pd.read_csv(folder / f"{key}_maturity.csv")
                    assert len(trace) == len(tr)
                    assert (trace.latest_target_index < trace.decision_index).all()
                    assert (
                        trace.price_min.min() >= c["price_floor"]
                        and trace.price_max.max() <= c["price_cap"]
                    )
                    assert (
                        trace.reserve_price_min.min() >= 0
                        and trace.reserve_price_max.max() <= c["price_cap"]
                    )
                    if reference_trace is None:
                        reference_trace = trace.copy()
                    else:
                        assert list(trace.columns) == list(reference_trace.columns)
                        for column in trace:
                            if pd.api.types.is_numeric_dtype(trace[column]):
                                near(trace[column], reference_trace[column])
                            else:
                                assert trace[column].equals(reference_trace[column])
                    mature_rows += len(trace)
                actual.append(m)
                case_lookup[(w["name"], key)] = m
    saved = pd.read_csv(OUT / "metrics.csv").sort_values(["window", "canonical_case"])
    derived = pd.DataFrame(actual).sort_values(["window", "canonical_case"])
    near(saved.net_value_aud.to_numpy(), derived.net_value_aud.to_numpy())
    logical = pd.read_csv(OUT / "logical_metrics.csv")
    pairs = pd.read_csv(OUT / "matched_comparison.csv")
    assert len(logical) == 56 and len(pairs) == 28
    assert not logical.duplicated(
        ["window", "method", "seed", "reserve_mode", "activation_case"]
    ).any()
    assert not pairs.duplicated(["window", "method", "seed", "activation_case"]).any()
    for w in c["windows"]:
        group = logical[logical.window == w["name"]]
        for method in ["rule", "A_point", "B_scenario", "D_value_ridge"]:
            assert len(group[group.method == method]) == 4
        for seed in c["fixed_selection"]["spo_seeds"]:
            assert (
                len(group[(group.method == "C_joint_spo") & (group.seed == seed)]) == 4
            )
    for row in logical.itertuples():
        canonical = case_lookup[(row.window, row.canonical_case)]
        near(row.net_value_aud, canonical["net_value_aud"])
        expected_method = "A_point" if row.method == "C_joint_spo" else row.method
        expected_case = "none" if row.reserve_mode == "off" else row.activation_case
        assert (
            row.canonical_case
            == f"{expected_method}_{row.reserve_mode}_{expected_case}"
        )
        if row.method == "C_joint_spo":
            assert (
                row.seed in c["fixed_selection"]["spo_seeds"]
                and "seed invariant" in row.equivalence_reason
            )
    for row in pairs.itertuples():
        off = case_lookup[(row.window, row.off_canonical)]
        on = case_lookup[(row.window, row.on_canonical)]
        near(row.off_value_aud, off["net_value_aud"])
        near(row.on_value_aud, on["net_value_aud"])
        near(row.incremental_fcas_value_aud, on["net_value_aud"] - off["net_value_aud"])
    result = dict(
        status="passed",
        actual_controller_runs=len(actual),
        actual_controller_intervals=sum(m["days"] * 288 for m in actual),
        logical_cells=len(logical),
        matched_pairs=len(pairs),
        unique_raw_archives_hashed=len(archives),
        original_solver_records=solver_rows,
        relative_gap_flags_with_original_bounds=relative_flags,
        mature_error_access_records=mature_rows,
        selection_recomputed=False,
        spo_checkpoint="init",
        gradient_updates=0,
        activation_historical=False,
        capacity_assumed_enabled=True,
        scope="Locked dates; unchanged inputs/selectors; physical and financial accounting; original solver certificates; chronology; equivalence mapping. Not actual acceptance, registration, historical activation or significance.",
    )
    assert (
        result["actual_controller_runs"] == 24
        and result["actual_controller_intervals"] == 72576
    )
    (OUT / "exposure_audit.json").write_text(json.dumps(exposure, indent=2) + "\n")
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
