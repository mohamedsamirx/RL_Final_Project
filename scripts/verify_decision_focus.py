"""Independently audit saved V2 dispatch, accounting, selection and source hashes."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/decision_focus"


def near(a, b):
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-9)


def main():
    spec = json.loads((OUT / "run_spec.json").read_text())
    c = spec["config"]
    freeze = json.loads((ROOT / "reports/archive/v1_freeze/manifest.json").read_text())
    for path, digest in freeze["files"].items():
        saved = (
            ROOT / path
            if path.startswith("GPT_Notes/")
            else ROOT / "reports/archive/v1_freeze" / path
        )
        assert hashlib.sha256(saved.read_bytes()).hexdigest() == digest, path
    previous = set()
    for path in [
        "reports/study_metrics.csv",
        "reports/uncertainty/metrics.csv",
        "reports/calibration/metrics.csv",
    ]:
        prior = pd.read_csv(ROOT / path)
        for _, row in prior[["test_start", "test_end"]].drop_duplicates().iterrows():
            previous.update(pd.date_range(row.test_start, row.test_end, freq="5min"))
    overlaps = []
    for path, digest in spec["fingerprints"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    selected = json.loads((OUT / "selected.json").read_text())
    v = pd.read_csv(OUT / "validation_spo_selection.csv")
    assert (
        selected["spo_value_checkpoint"]
        == v.loc[v.net_value_aud.idxmax(), "checkpoint"]
    )
    assert (
        selected["spo_forecast_checkpoint"] == v.loc[v.price_mse.idxmin(), "checkpoint"]
    )
    v = pd.read_csv(OUT / "validation_ridge_selection.csv")
    assert selected["ridge_value_alpha"] == v.loc[v.net_value_aud.idxmax(), "alpha"]
    v = pd.read_csv(OUT / "validation_scenario_selection.csv")
    assert selected["scenario_variant"] == v.loc[v.normalized_crps.idxmin(), "variant"]
    v = pd.read_csv(OUT / "validation_rule_selection.csv")
    best = v.loc[v.net_value_aud.idxmax()]
    near(selected["rule_low_quantile"], best.low_quantile)
    near(selected["rule_high_quantile"], best.high_quantile)
    assert selected["test_outcomes_used"] is False
    intervals = 0
    hashes = set()
    metrics = []
    b = c["battery"]
    for window in c["windows"]:
        folder = OUT / window["name"]
        frame = pd.read_csv(ROOT / "data/expanded" / window["name"] / "market.csv")
        test = pd.to_datetime(frame.timestamp.iloc[-288 * window["test_days"] :])
        overlap = len(set(test) & previous)
        assert overlap == 0
        overlaps.append(
            {
                "window": window["name"],
                "test_intervals": len(test),
                "overlap_with_prior_controller_test_intervals": overlap,
                "prior_training_exposure": window["name"] == "november_dfl_stress",
            }
        )
        meta = json.loads((folder / "training_metadata.json").read_text())
        assert meta["max_training_target_index"] < meta["train_end"] == 4032
        with np.load(folder / "spo_checkpoints.npz") as checkpoints:
            assert all(
                np.isfinite(checkpoints[k]).all() and checkpoints[k].shape == (19, 72)
                for k in checkpoints.files
            )
            assert not np.array_equal(
                checkpoints["init"], checkpoints[selected["spo_value_checkpoint"]]
            )
        for source in json.loads(
            (ROOT / "data/expanded" / window["name"] / "manifest.json").read_text()
        ):
            path = ROOT / source["file"]
            assert path.stat().st_size == source["bytes"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
            hashes.add(str(path))
        trace = pd.read_csv(folder / "B_score_scenario_maturity.csv")
        assert (trace.latest_target_index < trace.decision_index).all()
        assert trace.bounded_price_min.min() >= c["price_floor"]
        assert trace.bounded_price_max.max() <= c["price_cap"]
        local = []
        for label in [
            "rule",
            "A_mse_point",
            "B_score_scenario",
            "C_spo_decision",
            "C_spo_forecast",
            "D_ridge_decision",
            "oracle",
        ]:
            tr = pd.read_csv(folder / f"{label}_trajectory.csv")
            m = json.loads((folder / f"{label}_metrics.json").read_text())
            assert len(tr) == window["test_days"] * 288
            assert (
                pd.to_datetime(tr.timestamp)
                .diff()
                .dropna()
                .eq(pd.Timedelta(minutes=5))
                .all()
            )
            charge, discharge = tr.charge_mw, tr.discharge_mw
            assert charge.min() >= -1e-6 and discharge.min() >= -1e-6
            assert max(charge.max(), discharge.max()) <= b["power_mw"] + 1e-6
            assert np.minimum(charge, discharge).max() < 1e-6
            assert (
                tr.energy_mwh.min() >= -1e-6
                and tr.energy_mwh.max() <= b["capacity_mwh"] + 1e-6
            )
            near(tr.energy_before_mwh.iloc[0], b["initial_mwh"])
            near(tr.energy_before_mwh.iloc[1:], tr.energy_mwh.iloc[:-1])
            near(
                tr.energy_mwh,
                tr.energy_before_mwh
                + charge * b["eta_charge"] / 12
                - discharge / (12 * b["eta_discharge"]),
            )
            near(tr.export_mw, tr.solar_mw - tr.curtailed_mw + discharge - charge)
            assert tr.export_mw.abs().max() <= b["connection_mw"] + 1e-6
            assert (
                tr.curtailed_mw.min() >= -1e-6
                and (tr.curtailed_mw - tr.solar_mw).max() < 1e-6
            )
            near(tr.reserve_mw, 0)
            near(tr.reserve_revenue_aud, 0)
            reward = (
                tr.price * tr.export_mw / 12
                - (charge + discharge) * b["degradation_aud_mwh"] / 12
            )
            near(reward, tr.reward_aud)
            near(reward.sum(), m["cash_aud"])
            near(
                reward.sum()
                + m["report_value_aud_mwh"]
                * (tr.energy_mwh.iloc[-1] - b["initial_mwh"]),
                m["net_value_aud"],
            )
            passive = (
                tr.price * np.minimum(tr.solar_mw, b["connection_mw"]) / 12
            ).sum()
            near(passive, m["passive_solar_aud"])
            near(m["net_value_aud"] - passive, m["incremental_value_aud"])
            daily = pd.read_csv(folder / f"{label}_daily.csv")
            near(daily.net_value_aud.sum(), m["net_value_aud"])
            increments = []
            for day, offset in enumerate(range(0, len(tr), 288)):
                block = tr.iloc[offset : offset + 288]
                cash = reward.iloc[offset : offset + 288].sum()
                inventory = m["report_value_aud_mwh"] * (
                    block.energy_mwh.iloc[-1] - block.energy_before_mwh.iloc[0]
                )
                passive_day = (
                    block.price * np.minimum(block.solar_mw, b["connection_mw"]) / 12
                ).sum()
                near(daily.net_value_aud.iloc[day], cash + inventory)
                increments.append(cash + inventory - passive_day)
            near(daily.incremental_value_aud, increments)
            near(min(increments), m["worst_daily_incremental_aud"])
            losses = -np.asarray(increments)
            # Independent quantile-threshold representation of empirical CVaR.
            tail = min(
                z + np.maximum(losses - z, 0).mean() / (1 - c["cvar_alpha"])
                for z in losses
            )
            near(tail, m["daily_cvar_loss_75_aud"])
            local.append(m)
            metrics.append(m)
            intervals += len(tr)
        oracle = next(m["net_value_aud"] for m in local if m["kind"] == "oracle")
        assert all(m["net_value_aud"] <= oracle + 1e-4 for m in local)
        a = pd.read_csv(folder / "A_mse_point_trajectory.csv")
        f = pd.read_csv(folder / "C_spo_forecast_trajectory.csv")
        near(a.reward_aud, f.reward_aud)
    (OUT / "holdout_overlap.json").write_text(json.dumps(overlaps, indent=2) + "\n")
    result = {
        "status": "passed",
        "controller_runs": len(metrics),
        "controller_intervals": intervals,
        "unique_raw_archives_hashed": len(hashes),
        "scope": "source hashes, training boundaries, SPO/ridge selection, dispatch physics, continuous inventory, cash and terminal accounting, oracle bound, equivalent initialization ablation; publication vintages not reconstructed",
    }
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
