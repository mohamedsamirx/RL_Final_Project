"""Independent audit of conditional FCAS dispatch and saved experiment selection."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/fcas"


def near(a, b):
    np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-9)


def main():
    spec = json.loads((OUT / "run_spec.json").read_text())
    c = spec["config"]
    b = c["battery"]
    assert json.loads((OUT / "COMPLETE.json").read_text())["status"] == "complete"
    for path, digest in spec["fingerprints"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    selected = json.loads((OUT / "selected.json").read_text())
    v = pd.read_csv(OUT / "validation_spo.csv")
    assert (
        selected["spo_checkpoint"]
        == v.loc[v.mean_validation_value_aud.idxmax(), "checkpoint"]
    )
    v = pd.read_csv(OUT / "validation_ridge.csv")
    near(selected["ridge_alpha"], v.loc[v.mean_validation_value_aud.idxmax(), "alpha"])
    v = pd.read_csv(OUT / "validation_scenario.csv")
    assert selected["scenario_variant"] == v.loc[v.normalized_crps.idxmin(), "variant"]
    assert selected["test_outcomes_used"] is False
    prior = set()
    for path in [
        "reports/study_metrics.csv",
        "reports/uncertainty/metrics.csv",
        "reports/calibration/metrics.csv",
        "reports/decision_focus/metrics.csv",
    ]:
        f = pd.read_csv(ROOT / path)
        for _, r in f[["test_start", "test_end"]].drop_duplicates().iterrows():
            prior.update(pd.date_range(r.test_start, r.test_end, freq="5min"))
    hashes = set()
    intervals = 0
    records = []
    maturity_records = 0
    gap_diagnostics = json.loads((OUT / "solver_gap_diagnostics.json").read_text())
    gap_records_checked = 0
    overlap_rows = []
    methods = [
        "energy_only",
        "rule",
        "A_point",
        "B_scenario",
        "C_joint_spo",
        "D_value_ridge",
    ]
    for w in c["windows"]:
        folder = OUT / w["name"]
        data = ROOT / "data/expanded" / w["name"]
        market = pd.read_csv(data / "market.csv")
        start = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
        truth = market.iloc[start : start + w["test_days"] * 288].reset_index(drop=True)
        stamps = pd.to_datetime(truth.timestamp)
        count = len(set(stamps) & prior)
        if w["name"] == c["selection_window"]:
            assert count == 0
        else:
            assert count == len(stamps)
        overlap_rows.append(
            dict(
                window=w["name"],
                test_intervals=len(stamps),
                previously_tested_intervals=count,
                interpretation=w["role"],
            )
        )
        assert len(market) == w["days"] * 288
        expected_market = pd.date_range(
            pd.Timestamp(w["start"]) + pd.Timedelta(minutes=5),
            periods=w["days"] * 288,
            freq="5min",
        )
        assert np.array_equal(
            pd.to_datetime(market.timestamp).dt.tz_localize(None), expected_market
        )
        assert (
            pd.to_datetime(market.timestamp)
            .diff()
            .dropna()
            .eq(pd.Timedelta(minutes=5))
            .all()
        )
        for source in json.loads((data / "manifest.json").read_text()):
            path = ROOT / source["file"]
            assert path.stat().st_size == source["bytes"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
            hashes.add(str(path))
        meta = json.loads((folder / "training_metadata.json").read_text())
        logs = pd.read_csv(folder / "training_log.csv")
        assert (
            meta["max_training_target_index"]
            == int(logs.last_target_index.max())
            < c["train_days"] * 288
        )
        assert not meta["reflected_costs_clipped"]
        assert np.isfinite(logs.select_dtypes(include="number")).all().all()
        with np.load(folder / "joint_checkpoints.npz") as weights:
            assert all(
                weights[k].shape == (19, c["horizon"], 2)
                and np.isfinite(weights[k]).all()
                for k in weights.files
            )
        for method in methods:
            for case in c["activation_cases"]:
                stem = f"{method}_{case}"
                tr = pd.read_csv(folder / f"{stem}_trajectory.csv")
                m = json.loads((folder / f"{stem}_metrics.json").read_text())
                assert len(tr) == w["test_days"] * 288
                assert np.isfinite(tr.select_dtypes(include="number")).all().all()
                for offset in tr.index[tr.mip_gap > 1e-6 + 1e-9]:
                    match = [
                        d
                        for d in gap_diagnostics
                        if d["window"] == w["name"]
                        and d["trajectory_file"] == f"{stem}_trajectory.csv"
                        and d["interval_offset"] == int(offset)
                    ]
                    assert len(match) == 1, "Unexplained solver relative-gap flag"
                    diagnostic = match[0]
                    assert (
                        diagnostic["success"]
                        and diagnostic["absolute_primal_dual_gap_aud"] <= 1e-6
                    )
                    assert diagnostic["timestamp"] == tr.timestamp.iloc[offset]
                    near(diagnostic["saved_relative_gap"], tr.mip_gap.iloc[offset])
                    near(
                        diagnostic["recorded_first_action"],
                        tr.loc[
                            offset,
                            [
                                "charge_mw",
                                "discharge_mw",
                                "curtail_fraction",
                                "enabled_reserve_mw",
                            ],
                        ].to_numpy(dtype=float),
                    )
                    near(
                        np.array(diagnostic["reproduced_first_control"])[[0, 1, 2, 5]],
                        diagnostic["recorded_first_action"],
                    )
                    gap_records_checked += 1
                assert np.array_equal(pd.to_datetime(tr.timestamp), stamps)
                near(tr.price, truth.RRP)
                near(tr.reserve_price, truth.RAISE6SECRRP)
                near(tr.solar_mw, truth.solar_mw)
                charge, discharge, r = (
                    tr.charge_mw,
                    tr.discharge_mw,
                    tr.enabled_reserve_mw,
                )
                assert min(charge.min(), discharge.min(), r.min()) >= -1e-6
                assert charge.max() <= b["power_mw"] + 1e-6
                assert (discharge + r).max() <= b["power_mw"] + 1e-6
                assert r.max() <= c["reserve_limit_mw"] + 1e-6
                assert np.minimum(charge, discharge + r).max() < 1e-6
                assert (
                    tr.curtailed_mw.min() >= -1e-6
                    and (tr.curtailed_mw - tr.solar_mw).max() < 1e-6
                )
                assert tr.curtail_fraction.min() >= 0 and tr.curtail_fraction.max() <= 1
                near(tr.energy_before_mwh.iloc[0], b["initial_mwh"])
                near(tr.energy_before_mwh.iloc[1:], tr.energy_mwh.iloc[:-1])
                nominal = (
                    tr.energy_before_mwh
                    + b["eta_charge"] * charge / 12
                    - discharge / (12 * b["eta_discharge"])
                )
                assert nominal.max() <= b["capacity_mwh"] + 1e-6
                assert (nominal - r / (12 * b["eta_discharge"])).min() >= -1e-6
                expected = np.zeros(len(tr))
                if case == "synthetic_stress":
                    clock = stamps.dt.hour * 60 + stamps.dt.minute
                    expected[clock.isin([720, 725, 730])] = 1
                    # Integral of a linear six-second ramp plus 54 s hold.
                    expected[clock == 1080] = (6 / 2 + 54) / 300
                near(tr.activation_fraction, expected)
                activation_mwh = r * expected / 12
                near(tr.activation_energy_mwh, activation_mwh)
                near(tr.energy_mwh, nominal - activation_mwh / b["eta_discharge"])
                assert tr.energy_mwh.min() >= -1e-6
                export = tr.solar_mw - tr.curtailed_mw + discharge - charge
                near(tr.base_export_mw, export)
                near(tr.peak_export_mw, export + r)
                near(tr.mean_export_mw, export + r * expected)
                assert (export + r).max() <= b["connection_mw"] + 1e-6
                assert export.min() >= -b["connection_mw"] - 1e-6
                base = tr.price * export / 12
                event = tr.price * activation_mwh
                capacity = tr.reserve_price * r / 12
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
                near(m["activation_energy_mwh"], activation_mwh.sum())
                near(m["capacity_cash_aud"], capacity.sum())
                near(m["enabled_capacity_mw_h"], r.sum() / 12)
                assert m["unserved_reserve_mwh"] == 0
                assert m["conditional_enablement"] and not m["activation_historical"]
                daily = pd.read_csv(folder / f"{stem}_daily.csv")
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
                    near(value, daily.net_value_aud.iloc[day])
                    near(passive, daily.passive_solar_aud.iloc[day])
                    increments.append(value - passive)
                near(daily.incremental_value_aud, increments)
                near(m["incremental_value_aud"], sum(increments))
                near(m["worst_daily_incremental_aud"], min(increments))
                losses = -np.array(increments)
                cvar = min(
                    z + np.maximum(losses - z, 0).mean() / (1 - c["cvar_alpha"])
                    for z in losses
                )
                near(m["daily_cvar_loss_75_aud"], cvar)
                if method == "energy_only":
                    near(r, 0)
                if method == "B_scenario":
                    trace = pd.read_csv(folder / f"{stem}_maturity.csv")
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
                    maturity_records += len(trace)
                if method == "C_joint_spo" and selected["spo_checkpoint"] == "init":
                    other = pd.read_csv(folder / f"A_point_{case}_trajectory.csv")
                    near(other.reward_aud, tr.reward_aud)
                intervals += len(tr)
                records.append(m)
        # Energy-only dispatch must be exactly invariant to reserve activation.
        none = pd.read_csv(folder / "energy_only_none_trajectory.csv")
        stress = pd.read_csv(folder / "energy_only_synthetic_stress_trajectory.csv")
        near(none.reward_aud, stress.reward_aud)
    saved = pd.read_csv(OUT / "metrics.csv").sort_values(
        ["window", "method", "activation_case"]
    )
    derived = pd.DataFrame(records).sort_values(["window", "method", "activation_case"])
    near(saved.net_value_aud.to_numpy(), derived.net_value_aud.to_numpy())
    (OUT / "holdout_overlap.json").write_text(json.dumps(overlap_rows, indent=2) + "\n")
    result = dict(
        status="passed",
        controller_runs=len(records),
        controller_intervals=intervals,
        unique_raw_archives_hashed=len(hashes),
        mature_error_access_records=maturity_records,
        relative_gap_records_diagnosed=gap_records_checked,
        gap_diagnostic_note="Two relative-gap flags replay with near-zero primal/dual objectives; original absolute bounds were not recorded. See diagnostic JSON.",
        new_calendar_test_days=14,
        regression_test_days=7,
        capacity_assumed_enabled=True,
        activation_historical=False,
        scope="Source/data hashes; train boundaries; selection; actual data alignment; full-interval delivery, grid/SOC/operating mode; cash, activation and inventory; independent daily CVaR; initialization ablation; prior-test overlap. Not registration, dynamics or NEMDE verification.",
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
