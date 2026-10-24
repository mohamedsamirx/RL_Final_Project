"""Independent data, timing, calibration, physics, cash and risk-score audit."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from solar_bidding.forecast import COLS, DirectRidge, feature_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/uncertainty"


def tail_mean(values, alpha=0.75):
    # Independent CVaR calculation via the convex scalar objective at each loss value.
    values = np.asarray(values, dtype=float)
    return float(
        min(z + np.maximum(values - z, 0).mean() / (1 - alpha) for z in values)
    )


def main():
    assert (OUT / "COMPLETE.json").exists()
    spec = json.loads((OUT / "run_spec.json").read_text())
    c = spec["config"]
    b = c["battery"]
    dt = 1 / 12
    for name, digest in spec["fingerprints"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, (
            f"Source drift {name}"
        )
    metrics = pd.read_csv(OUT / "metrics.csv")
    days = pd.read_csv(OUT / "daily_values.csv")
    selection = pd.read_csv(OUT / "validation_selection.csv")
    chosen = json.loads((OUT / "selected.json").read_text())
    for family in ["rule", "scenario"]:
        part = selection[selection.family == family]
        utility = (
            part.mean_daily_incremental_aud
            - c["validation_daily_risk_weight"] * part.daily_cvar_loss_75_aud
        )
        np.testing.assert_allclose(part.utility, utility, atol=1e-8)
        best = part.loc[utility.idxmax()]
        if family == "rule":
            assert (chosen["low_quantile"], chosen["high_quantile"]) == (
                best.low_quantile,
                best.high_quantile,
            )
        else:
            assert chosen["risk_weight"] == best.risk_weight
    train = c["train_days"] * 288
    cal = train + c["calibration_days"] * 288
    val = cal + c["validation_days"] * 288
    dates = []
    archives = set()
    checks = []
    for window in c["windows"]:
        name = window["name"]
        frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        frame["timestamp"] = pd.to_datetime(frame.timestamp)
        assert len(frame) == window["days"] * 288
        assert (
            frame.timestamp.diff().dropna().eq(pd.Timedelta(minutes=5)).all()
            and not frame.timestamp.duplicated().any()
        )
        assert np.isfinite(frame[COLS].to_numpy()).all()
        test = frame.iloc[val:]
        dates.extend(test.timestamp.astype(str))
        mark = float(frame.RRP.iloc[:val].median())
        library = np.load(OUT / name / "residual_library.npz")
        origins = library["origins"]
        assert (origins >= train).all() and (origins + c["horizon"] <= cal).all()
        forecast = (
            DirectRidge(c["horizon"], c["ridge_alpha"])
            .fit(frame, train)
            .model.predict(feature_matrix(frame, origins))
            .reshape(len(origins), c["horizon"], 3)
        )
        forecast[:, :, 1:] = np.maximum(forecast[:, :, 1:], 0)
        forecast[:, :, 2] = np.clip(forecast[:, :, 2], 0, c["solar_capacity_mw"])
        residual = (
            frame[COLS].to_numpy()[origins[:, None] + np.arange(c["horizon"])]
            - forecast
        )[:, :, [0, 2]]
        np.testing.assert_allclose(residual, library["residuals"], atol=1e-8)
        for row in metrics[metrics.window == name].itertuples():
            tr = pd.read_csv(OUT / name / (row.kind + "_trajectory.csv"))
            assert (
                len(tr) == c["test_days"] * 288
                and pd.to_datetime(tr.timestamp).tolist() == test.timestamp.tolist()
            )
            np.testing.assert_allclose(tr.price, test.RRP)
            np.testing.assert_allclose(tr.solar_mw, test.solar_mw)
            before = tr.energy_before_mwh.to_numpy()
            after = tr.energy_mwh.to_numpy()
            np.testing.assert_allclose(before[0], b["initial_mwh"], atol=1e-6)
            np.testing.assert_allclose(before[1:], after[:-1], atol=1e-6)
            np.testing.assert_allclose(
                after,
                before
                + b["eta_charge"] * tr.charge_mw * dt
                - tr.discharge_mw * dt / b["eta_discharge"],
                atol=2e-6,
            )
            assert ((after >= -1e-6) & (after <= b["capacity_mwh"] + 1e-6)).all()
            for col in ["charge_mw", "discharge_mw"]:
                assert tr[col].between(-1e-6, b["power_mw"] + 1e-6).all()
            assert (np.minimum(tr.charge_mw, tr.discharge_mw) < 1e-6).all()
            assert tr.curtail_fraction.between(-1e-6, 1 + 1e-6).all()
            assert (tr.curtailed_mw >= -1e-6).all() and (
                tr.curtailed_mw <= tr.solar_mw + 1e-6
            ).all()
            np.testing.assert_allclose(tr.reserve_mw, 0, atol=1e-6)
            np.testing.assert_allclose(
                tr.export_mw,
                tr.solar_mw - tr.curtailed_mw + tr.discharge_mw - tr.charge_mw,
                atol=2e-6,
            )
            assert tr.export_mw.between(
                -b["connection_mw"] - 1e-6, b["connection_mw"] + 1e-6
            ).all()
            cash = dt * (
                tr.price * tr.export_mw
                - b["degradation_aud_mwh"] * (tr.charge_mw + tr.discharge_mw)
            )
            np.testing.assert_allclose(cash, tr.reward_aud, atol=2e-6)
            net = float(cash.sum() + mark * (after[-1] - before[0]))
            solar_only = float(
                (tr.price * np.minimum(tr.solar_mw, b["connection_mw"])).sum() * dt
            )
            np.testing.assert_allclose(net, row.net_value_aud, atol=2e-5)
            np.testing.assert_allclose(
                net - solar_only, row.incremental_value_aud, atol=2e-5
            )
            subset = days[(days.window == name) & (days.method == row.kind)]
            np.testing.assert_allclose(subset.net_value_aud.sum(), net, atol=2e-5)
            for day in subset.itertuples():
                block = tr.iloc[day.day_index * 288 : (day.day_index + 1) * 288]
                day_mark = mark * (
                    block.energy_mwh.iloc[-1] - block.energy_before_mwh.iloc[0]
                )
                baseline = (
                    block.price * np.minimum(block.solar_mw, b["connection_mw"])
                ).sum() * dt
                np.testing.assert_allclose(
                    day.incremental_value_aud,
                    block.reward_aud.sum() + day_mark - baseline,
                    atol=2e-5,
                )
            np.testing.assert_allclose(
                tail_mean(-subset.incremental_value_aud.to_numpy(), c["cvar_alpha"]),
                row.daily_cvar_loss_75_aud,
                atol=2e-5,
            )
            assert (
                row.forecast_fit_end == train
                and row.calibration_end == cal
                and row.regret_aud >= -0.05
            )
            assert np.isclose(row.report_value_aud_mwh, mark)
            if row.kind == "scenario_risk":
                assert row.risk_weight == chosen["risk_weight"]
            if row.kind == "rule_tuned":
                assert (row.low_quantile, row.high_quantile) == (
                    chosen["low_quantile"],
                    chosen["high_quantile"],
                )
            checks.append(
                {
                    "window": name,
                    "method": row.kind,
                    "intervals": len(tr),
                    "passed": True,
                }
            )
        for entry in json.loads(
            (ROOT / "data/expanded" / name / "manifest.json").read_text()
        ):
            assert (
                hashlib.sha256((ROOT / entry["file"]).read_bytes()).hexdigest()
                == entry["sha256"]
            )
            archives.add(entry["file"])
    assert len(dates) == len(set(dates))
    previous_dates = set()
    old = pd.read_csv(ROOT / "reports/study_metrics.csv")
    for row in old[old.method == "rule"].itertuples():
        previous_dates.update(
            pd.date_range(row.test_start, row.test_end, freq="5min").astype(str)
        )
    assert not set(dates) & previous_dates, "New holdout overlaps prior 80-day tests"
    result = {
        "status": "passed",
        "controller_runs": len(checks),
        "executed_intervals": sum(r["intervals"] for r in checks),
        "unique_test_intervals": len(dates),
        "test_days": len(dates) // 288,
        "archive_hashes": len(archives),
        "calibration_paths_reconstructed": True,
        "chronology_and_holdout_disjointness": "passed",
        "validation_only_selection": "passed",
        "independent_cash_inventory_and_daily_cvar": "passed",
        "oracle_bounds": "passed",
        "groups": checks,
    }
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {len(checks)} runs, {result['executed_intervals']:,} executed intervals, {len(archives)} raw archive hashes, disjoint calibration/validation/tests and independent CVaR/accounting."
    )


if __name__ == "__main__":
    main()
