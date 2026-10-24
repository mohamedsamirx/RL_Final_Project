"""Independent accounting, score-selection, chronology and matured-error checks."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/calibration"


def tail_mean(loss, alpha=0.75):
    loss = np.asarray(loss, dtype=float)
    return float(min(z + np.maximum(loss - z, 0).mean() / (1 - alpha) for z in loss))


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
    m = pd.read_csv(OUT / "metrics.csv")
    d = pd.read_csv(OUT / "daily_values.csv")
    selected = json.loads((OUT / "selected.json").read_text())
    selection = pd.read_csv(OUT / "validation_forecast_scores.csv")
    selection = selection[selection.interval_method == c["primary_interval_method"]]
    scores = selection.groupby("variant").apply(
        lambda g: np.average(g.normalized_crps, weights=g.leads), include_groups=False
    )
    assert scores.idxmin() == selected["calibration_variant"]
    np.testing.assert_allclose(
        scores.min(), selected["normalized_empirical_crps"], atol=1e-12
    )
    rules = pd.read_csv(OUT / "validation_rule_selection.csv")
    utility = (
        rules.mean_daily_incremental_aud
        - c["validation_daily_risk_weight"] * rules.daily_cvar_loss_75_aud
    )
    best = rules.loc[utility.idxmax()]
    assert (best.low_quantile, best.high_quantile) == (
        selected["low_quantile"],
        selected["high_quantile"],
    )
    train = c["train_days"] * 288
    cal = train + c["calibration_days"] * 288
    val = cal + c["validation_days"] * 288
    traces = 0
    max_offset = -1
    groups = []
    dates = []
    archives = set()
    for path in [*OUT.glob("validation_*_maturity.csv"), *OUT.glob("*/*_maturity.csv")]:
        trace = pd.read_csv(path)
        if not len(trace):
            continue
        assert (trace.latest_target_index < trace.decision_index).all(), (
            f"Immature errors in {path}"
        )
        assert (
            trace.pool_max_origin + c["horizon"] - 1 == trace.latest_target_index
        ).all()
        assert (trace.sample_max_origin <= trace.pool_max_origin).all()
        assert (trace.pool_size >= c["scenarios"]).all()
        assert (trace[trace.variant == "fixed"].latest_target_index < cal).all()
        max_offset = max(
            max_offset, int((trace.latest_target_index - trace.decision_index).max())
        )
        traces += len(trace)
    for window in c["windows"]:
        name = window["name"]
        f = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        stamp = pd.to_datetime(f.timestamp)
        assert (
            len(f) == window["days"] * 288
            and stamp.diff().dropna().eq(pd.Timedelta(minutes=5)).all()
            and not stamp.duplicated().any()
        )
        assert np.isfinite(f[["RRP", "solar_mw"]].to_numpy()).all()
        actual = f.iloc[val:]
        dates.extend(actual.timestamp.tolist())
        mark = float(f.RRP.iloc[:val].median())
        for row in m[m.window == name].itertuples():
            tr = pd.read_csv(OUT / name / (row.kind + "_trajectory.csv"))
            assert (
                len(tr) == window["test_days"] * 288
                and tr.timestamp.tolist() == actual.timestamp.tolist()
            )
            np.testing.assert_allclose(tr.price, actual.RRP)
            np.testing.assert_allclose(tr.solar_mw, actual.solar_mw)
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
            baseline = float(
                (tr.price * np.minimum(tr.solar_mw, b["connection_mw"])).sum() * dt
            )
            np.testing.assert_allclose(net, row.net_value_aud, atol=2e-5)
            np.testing.assert_allclose(
                net - baseline, row.incremental_value_aud, atol=2e-5
            )
            part = d[(d.window == name) & (d.method == row.kind)]
            np.testing.assert_allclose(part.net_value_aud.sum(), net, atol=2e-5)
            recomputed_daily = []
            for day in part.itertuples():
                block = tr.iloc[day.day_index * 288 : (day.day_index + 1) * 288]
                inventory = mark * (
                    block.energy_mwh.iloc[-1] - block.energy_before_mwh.iloc[0]
                )
                passive = (
                    block.price * np.minimum(block.solar_mw, b["connection_mw"])
                ).sum() * dt
                expected = block.reward_aud.sum() + inventory - passive
                np.testing.assert_allclose(
                    day.incremental_value_aud, expected, atol=2e-5
                )
                recomputed_daily.append(expected)
            if row.kind in ["point", "fixed", "rolling", "ecc"]:
                assert (
                    tr.mip_gap.notna().all() and tr.mip_gap.between(0, 1.0001e-6).all()
                )
            np.testing.assert_allclose(
                tail_mean(-np.asarray(recomputed_daily)),
                row.daily_cvar_loss_75_aud,
                atol=2e-5,
            )
            assert (
                row.forecast_fit_end == train
                and row.calibration_end == cal
                and row.regret_aud >= -0.05
            )
            assert np.isclose(row.report_value_aud_mwh, mark)
            if row.kind in ["fixed", "rolling", "ecc"]:
                assert row.risk_weight == c["risk_weight"]
                trace = pd.read_csv(OUT / name / (row.kind + "_maturity.csv"))
                assert len(trace) == len(tr)
            if row.kind == "rule":
                assert (row.low_quantile, row.high_quantile) == (
                    selected["low_quantile"],
                    selected["high_quantile"],
                )
            groups.append(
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
    old_dates = set()
    for path, methodcol in [
        (ROOT / "reports/study_metrics.csv", "method"),
        (ROOT / "reports/uncertainty/metrics.csv", "kind"),
    ]:
        previous = pd.read_csv(path)
        first_method = previous[methodcol].iloc[0]
        for row in previous[previous[methodcol] == first_method].itertuples():
            old_dates.update(
                pd.date_range(row.test_start, row.test_end, freq="5min").astype(str)
            )
    assert not set(dates) & old_dates, "New test overlap"
    result = {
        "status": "passed",
        "controller_runs": len(groups),
        "executed_intervals": sum(g["intervals"] for g in groups),
        "unique_test_intervals": len(dates),
        "test_days": len(dates) // 288,
        "archive_hashes": len(archives),
        "audited_maturity_records": traces,
        "latest_target_minus_decision_max": max_offset,
        "validation_selection": "forecast empirical CRPS, not test revenue",
        "stress_sampling": "externally documented retrospective event, separately reported",
        "heldout_disjointness": "passed",
        "physical_cash_inventory_cvar": "passed",
        "groups": groups,
    }
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {len(groups)} runs, {result['executed_intervals']:,} intervals, {len(archives)} archive hashes, {traces:,} mature-error records."
    )


if __name__ == "__main__":
    main()
