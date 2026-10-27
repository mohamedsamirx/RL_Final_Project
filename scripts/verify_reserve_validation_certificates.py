"""Recheck saved MILP bounds and first-action feasibility without new solves."""
from pathlib import Path
import hashlib
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from solar_bidding.fcas_learning import JointForecaster
from solar_bidding.model import Battery, DT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/reserve_validation"
REL_GAP_LIMIT = 1e-6
FEAS_TOL = 2e-7


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check_close(actual, expected, message, atol=2e-9):
    if not np.allclose(actual, expected, rtol=2e-11, atol=atol, equal_nan=False):
        raise AssertionError(message)


def verify_sources(spec):
    for relative, expected in spec["source_hashes"].items():
        path = ROOT / relative
        require(path.is_file() and sha(path) == expected, f"Frozen source/data changed: {relative}")
    execution_lock = json.loads((OUT / "execution_lock.json").read_text())
    require(sha(OUT / "run_spec.json") == execution_lock["spec_sha256"], "Execution spec hash mismatch")
    return execution_lock


def inspect_window(config, window_id, window, counts):
    folder = OUT / window["name"]
    market_path = ROOT / "data/expanded" / window["name"] / "market.csv"
    # Keep the standard pandas parser used by the frozen runner for model fitting.
    frame = pd.read_csv(market_path)
    frame.timestamp = pd.to_datetime(frame.timestamp)
    start = (config["train_days"] + config["context_days"]) * 288
    train_end = config["train_days"] * 288
    model = JointForecaster(frame, config)
    points = model.point_cube(frame, start, len(frame))
    previous_q = frame.RAISE6SECRRP.iloc[start-1:len(frame)-1].to_numpy()
    terminal = float(frame.RRP.iloc[:train_end].median())
    battery = Battery(**config["battery"])
    records = pd.read_csv(folder / "planning_solver.csv", float_precision="round_trip")
    require(records.solve_id.is_unique and np.array_equal(records.solve_id.to_numpy(), np.arange(len(records))), f"{window['name']}: solve IDs are not unique and contiguous")
    require(len(records) == int(json.loads((folder / "COMPLETE.json").read_text())["unique_solves"]), f"{window['name']}: solver record count differs from completion record")
    require(records.energy_mwh.map(float).map(float.hex).equals(records.energy_hex.astype(str)), f"{window['name']}: SOC hex keys do not match stored binary floats")

    absolute_gap = np.abs(records.primal_objective_aud.to_numpy() - records.dual_bound_aud.to_numpy())
    objective_scale = np.maximum(np.abs(records.primal_objective_aud.to_numpy()), np.finfo(float).tiny)
    relative_gap = absolute_gap / objective_scale
    check_close(records.absolute_gap_aud.to_numpy(), absolute_gap, f"{window['name']}: reported absolute gap is inconsistent", atol=2e-12)
    check_close(records.relative_gap.to_numpy(), relative_gap, f"{window['name']}: reported relative gap is inconsistent", atol=3e-12)
    require(records.success.astype(bool).all() and (records.status.to_numpy() == 0).all(), f"{window['name']}: one or more MILPs did not report optimal status")
    require((records.dual_bound_aud.to_numpy() <= records.primal_objective_aud.to_numpy() + 2e-10).all(), f"{window['name']}: dual bound exceeds primal objective")
    require(np.isfinite(absolute_gap).all() and np.isfinite(relative_gap).all(), f"{window['name']}: non-finite solver gap")
    require((relative_gap <= REL_GAP_LIMIT + 2e-12).all(), f"{window['name']}: relative MILP gap exceeds configured 1e-6 target")
    bind_rows = int(np.sum(relative_gap >= .95 * REL_GAP_LIMIT))

    control = records[[f"control_{i}" for i in range(6)]].to_numpy(dtype=float)
    energy = records.energy_mwh.to_numpy(dtype=float)
    limit = records.reserve_limit.to_numpy(dtype=float)
    mode = control[:, 4]
    charge, discharge, curtail, planned_energy, reserve = control[:, 0], control[:, 1], control[:, 2], control[:, 3], control[:, 5]
    nominal_energy = energy + battery.eta_charge*charge*DT - discharge*DT/battery.eta_discharge
    require(np.all(np.abs(planned_energy-nominal_energy) <= FEAS_TOL), f"{window['name']}: first-action SOC recurrence mismatch")
    require((charge >= -FEAS_TOL).all() and (discharge >= -FEAS_TOL).all() and (reserve >= -FEAS_TOL).all(), f"{window['name']}: negative charge/discharge/reserve control")
    require((np.minimum(np.abs(mode), np.abs(mode-1)) <= FEAS_TOL).all(), f"{window['name']}: first-action mode is not binary")
    require(((curtail >= -FEAS_TOL) & (curtail <= 1+FEAS_TOL)).all(), f"{window['name']}: curtailment fraction outside [0,1]")
    require(((nominal_energy >= -FEAS_TOL) & (nominal_energy <= battery.capacity_mwh+FEAS_TOL)).all(), f"{window['name']}: nominal SOC outside battery limits")
    require((charge <= battery.power_mw*mode + FEAS_TOL).all(), f"{window['name']}: charge/mode constraint violated")
    require((discharge+reserve <= battery.power_mw*(1-mode)+FEAS_TOL).all(), f"{window['name']}: discharge/reserve mode-power constraint violated")
    require((reserve <= limit+FEAS_TOL).all(), f"{window['name']}: reserve exceeds its configured limit")
    require((nominal_energy-reserve*DT/battery.eta_discharge >= -FEAS_TOL).all(), f"{window['name']}: first action lacks full-interval reserve energy")

    return_gap = np.empty(len(records), dtype=float)
    for row_index, row in enumerate(records.itertuples(index=False)):
        offset = int(row.decision_index)-start
        require(0 <= offset < len(points), f"{window['name']}: decision index outside forecast window")
        issue = points[offset].copy()
        if row.variant == "persistence":
            issue[:, 1] = previous_q[offset]
        else:
            require(row.variant == "original", f"{window['name']}: unknown forecast variant {row.variant}")
        require(int(row.horizon) == config["horizon"] and len(issue) == 72, f"{window['name']}: solver horizon mismatch")
        check_close([row.forecast_p, row.forecast_q, row.forecast_solar], issue[0], f"{window['name']}: recorded first forecast differs from independent issue")
        solar_now = float(issue[0, 2])
        peak_export = solar_now*(1-curtail[row_index]) + discharge[row_index]-charge[row_index]+reserve[row_index]
        base_export = solar_now*(1-curtail[row_index]) + discharge[row_index]-charge[row_index]
        require(peak_export <= battery.connection_mw+FEAS_TOL, f"{window['name']}: reserve peak export exceeds connection limit")
        require(base_export >= -battery.connection_mw-FEAS_TOL, f"{window['name']}: forecast import exceeds connection limit")
        # The MILP minimizes -return. Its dual telemetry excludes the objective's
        # state/solar constant, which is added back to recover the predicted return.
        constant = float(np.sum(issue[:, 0]*(issue[:, 2]-np.minimum(issue[:, 2], battery.connection_mw)))*DT - terminal*energy[row_index])
        expected_return = -float(row.primal_objective_aud) + constant
        return_gap[row_index] = float(row.predicted_return_aud)-expected_return
    check_close(return_gap, np.zeros_like(return_gap), f"{window['name']}: predicted return does not match primal objective plus omitted constant", atol=3e-7)

    counts["solve_rows"] += len(records)
    counts["relative_gap_rows_near_limit"] += bind_rows
    counts["checked_full_72_step_issues"] += len(records)
    counts["checked_first_actions"] += len(records)
    counts["checked_objective_identities"] += len(records)
    counts["max_absolute_gap_aud"] = max(counts["max_absolute_gap_aud"], float(absolute_gap.max(initial=0)))
    counts["max_relative_gap"] = max(counts["max_relative_gap"], float(relative_gap.max(initial=0)))


def main():
    config = json.loads((ROOT / "configs/reserve_validation.json").read_text())
    lock = json.loads((OUT / "design_lock.json").read_text())
    eligibility = json.loads((OUT / "eligibility.json").read_text())
    require(eligibility["classified_before_model_fits"] is True, "Eligibility was not classified before model fits")
    require(eligibility["config_sha256"] == lock["config_sha256"] and eligibility["design_lock_sha256"] == sha(OUT/"design_lock.json"), "Eligibility lock hashes mismatch")
    spec = json.loads((OUT / "run_spec.json").read_text())
    execution_lock = verify_sources(spec)
    lock_time = datetime.fromisoformat(execution_lock["frozen_at_utc"].replace("Z", "+00:00"))
    eligibility_time = datetime.fromisoformat(eligibility["created_at_utc"].replace("Z", "+00:00"))
    require(lock_time >= eligibility_time, "Execution lock predates eligibility classification")
    eligible_ids = [entry["window_id"] for entry in eligibility["windows"] if entry["status"] == "eligible"]
    require(eligible_ids, "No eligible windows to certify")
    require(len(eligible_ids) == json.loads((OUT/"COMPLETE.json").read_text())["completed_windows"], "Eligible window count differs from completion manifest")
    counts = dict(solve_rows=0, relative_gap_rows_near_limit=0, checked_full_72_step_issues=0,
        checked_first_actions=0, checked_objective_identities=0, max_absolute_gap_aud=0.0, max_relative_gap=0.0)
    for window_id in eligible_ids:
        window = config["windows"][window_id]
        inspect_window(config, window_id, window, counts)
    expected = sum(int(json.loads((OUT/config["windows"][i]["name"]/"COMPLETE.json").read_text())["unique_solves"]) for i in eligible_ids)
    require(counts["solve_rows"] == expected, "Certificate row count differs from per-window completion records")
    result = dict(status="passed", eligible_windows=len(eligible_ids), counts=counts,
        relative_gap_limit=REL_GAP_LIMIT, relative_gap_near_limit_threshold=.95*REL_GAP_LIMIT,
        first_action_feasibility_tolerance=FEAS_TOL,
        source_hashes=spec["source_hashes"], run_spec_sha256=sha(OUT/"run_spec.json"),
        execution_lock_sha256=sha(OUT/"execution_lock.json"), verifier_sha256=sha(Path(__file__)))
    (OUT/"certificate_verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        raise
