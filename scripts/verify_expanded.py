"""Audit expanded results independently of the controller implementation."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expanded"


def main():
    spec = json.loads((OUT / "run_spec.json").read_text())
    config = spec["config"]
    b = config["battery"]
    dt = 1 / 12
    assert (OUT / "COMPLETE.json").exists(), "Experiment is incomplete"
    for name, digest in spec["fingerprints"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, (
            f"Source drift: {name}"
        )
    metrics = pd.read_csv(OUT / "metrics.csv")
    daily = pd.read_csv(OUT / "daily_values.csv")
    val = (config["train_days"] + config["validation_days"]) * 288
    groups = []
    archive_count = 0
    for window in config["windows"]:
        name = window["name"]
        n_expected = window.get("test_days", config.get("test_days")) * 288
        frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        stamp = pd.to_datetime(frame.timestamp)
        assert stamp.diff().dropna().eq(pd.Timedelta(minutes=5)).all()
        assert len(frame) == window["days"] * 288 and not stamp.duplicated().any()
        assert np.isfinite(frame[["RRP", "RAISE6SECRRP", "solar_mw"]].to_numpy()).all()
        test = frame.iloc[val:]
        common = float(frame.RRP.iloc[:val].median())
        for row in metrics[metrics.window == name].itertuples():
            tr = pd.read_csv(OUT / name / (row.method + "_trajectory.csv"))
            assert len(tr) == n_expected
            assert tr.timestamp.tolist() == test.timestamp.tolist()
            np.testing.assert_allclose(tr.price, test.RRP, atol=1e-6)
            np.testing.assert_allclose(tr.solar_mw, test.solar_mw, atol=1e-6)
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
            np.testing.assert_allclose(
                tr.export_mw,
                tr.solar_mw - tr.curtailed_mw + tr.discharge_mw - tr.charge_mw,
                atol=2e-6,
            )
            assert np.isclose(tr.reserve_mw, 0).all(), (
                "Main benchmark must exclude hypothetical reserve"
            )
            assert (np.minimum(tr.charge_mw, tr.discharge_mw) <= 1e-6).all()
            for power in ["charge_mw", "discharge_mw"]:
                assert tr[power].between(-1e-6, b["power_mw"] + 1e-6).all()
            assert ((after >= -1e-6) & (after <= b["capacity_mwh"] + 1e-6)).all()
            assert (tr.curtailed_mw >= -1e-6).all() and (
                tr.curtailed_mw <= tr.solar_mw + 1e-6
            ).all()
            assert tr.export_mw.between(
                -b["connection_mw"] - 1e-6, b["connection_mw"] + 1e-6
            ).all()
            cash = dt * (
                tr.price * tr.export_mw
                - b["degradation_aud_mwh"] * (tr.charge_mw + tr.discharge_mw)
            )
            np.testing.assert_allclose(cash, tr.reward_aud, atol=2e-6)
            net = float(cash.sum() + common * (after[-1] - before[0]))
            np.testing.assert_allclose(net, row.net_value_aud, atol=2e-5)
            subset = daily[(daily.window == name) & (daily.method == row.method)]
            np.testing.assert_allclose(subset.net_value_aud.sum(), net, atol=2e-5)
            assert row.regret_aud >= -0.02
            assert np.isclose(row.report_value_aud_mwh, common)
            groups.append(
                {
                    "window": name,
                    "method": row.method,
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
            archive_count += 1
    if (OUT / "selection_grid.csv").exists():
        selected = json.loads((OUT / "selected.json").read_text())
        grid = pd.read_csv(OUT / "selection_grid.csv")
        best = grid.sort_values("net_value_aud", ascending=False).iloc[0]
        assert (
            best.horizon == selected["horizon"]
            and best.planning_multiplier == selected["planning_multiplier"]
        )
        selection_status = "validation grid argmax passed"
    else:
        frozen = json.loads((ROOT / config["frozen_controller_selection"]).read_text())
        assert spec["selected"] == frozen
        selection_status = "prior frozen selection unchanged"
    runtime_extensions = []
    for path in OUT.glob("*/oracle_runtime_extension.json"):
        extension = json.loads(path.read_text())
        assert extension["status"] == "complete" and extension["success"]
        assert extension["mip_gap"] <= 1.0001e-6
        assert (
            hashlib.sha256((ROOT / extension["source"]).read_bytes()).hexdigest()
            == extension["source_sha256"]
        )
        runtime_extensions.append(
            {
                "file": str(path.relative_to(ROOT)),
                "time_limit_seconds": extension["time_limit_seconds"],
                "success": True,
            }
        )
    result = {
        "status": "passed",
        "controller_runs": len(groups),
        "executed_intervals": sum(row["intervals"] for row in groups),
        "raw_archive_hashes": archive_count,
        "source_fingerprints_verified": len(spec["fingerprints"]),
        "daily_inventory_attribution": "telescopes to total net value",
        "hypothetical_reserve_revenue": "excluded",
        "oracle_bounds": "passed",
        "selection_check": selection_status,
        "groups": groups,
        "offline_runtime_extensions": runtime_extensions,
    }
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {len(groups)} runs, {result['executed_intervals']:,} intervals, {archive_count} archive hashes, source/selection/accounting checks."
    )


if __name__ == "__main__":
    main()
