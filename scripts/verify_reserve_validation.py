"""Independent integrity and accounting checks for reserve-validation outputs."""
from pathlib import Path
import hashlib
import json
import sys
import csv
import io
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

from solar_bidding.fcas import execute_joint
from solar_bidding.fcas_learning import JointForecaster
from solar_bidding.model import Battery
from solar_bidding.scenario import empirical_cvar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/reserve_validation"
TOL = 2e-7


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def close(a, b, message, atol=TOL):
    if not np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-9, atol=atol, equal_nan=False):
        raise AssertionError(message)


def load_json(path):
    return json.loads(path.read_text())


def reenumerate_fixed_filter(b, energy, control, price, reserve_price, solar, probability, grid, curve):
    """Independent breakpoint enumeration for the piecewise-linear first-step gain."""
    dt = 1 / 12
    charge, discharge = [0.0 if abs(float(v)) < 1e-7 else float(v) for v in control[:2]]
    fraction = float(np.clip(control[2], 0, 1))
    nominal = energy + b.eta_charge * charge * dt - discharge * dt / b.eta_discharge
    if charge > 0:
        candidates = np.array([0.0])
    else:
        limit = max(0.0, min(4.0, b.power_mw-discharge, nominal*b.eta_discharge/dt))
        connection_kink = b.connection_mw - solar*(1-fraction)-discharge+charge
        energy_knots = (nominal-grid)*b.eta_discharge/dt
        candidates = np.unique(np.clip(np.r_[0.0, limit, connection_kink, energy_knots], 0.0, limit))
    reserve = candidates
    base_curtailment = max(solar*fraction, solar+discharge-charge-b.connection_mw, 0.0)
    reserve_curtailment = np.maximum.reduce((np.full(len(reserve), solar*fraction), solar+discharge-charge+reserve-b.connection_mw, np.zeros(len(reserve))))
    base_export_zero = solar-base_curtailment+discharge-charge
    base_export_reserve = solar-reserve_curtailment+discharge-charge
    # Idle increment includes the export curtailment kink and capacity payment.
    idle_increment = price*(base_export_reserve-base_export_zero)*dt + reserve_price*reserve*dt
    # Full activation adds energy revenue and throughput wear; SOC marks are linear between knots.
    full_energy = np.clip(nominal-reserve*dt/b.eta_discharge, 0.0, b.capacity_mwh)
    continuation = np.interp(full_energy, grid, curve)-np.interp(nominal, grid, curve)
    full_minus_idle = price*reserve*dt-b.degradation_aud_mwh*reserve*dt+continuation
    values = idle_increment+probability*full_minus_idle
    best = int(np.flatnonzero(values >= values.max()-1e-9)[0])
    return float(candidates[best]), float(values[best]), candidates


def independently_deliver(b, initial, control, price, reserve_price, solar, activation):
    """Standalone locked accounting equations, deliberately separate from executor."""
    dt = 1/12
    charge, discharge, fraction, _, _, reserve = map(float, control)
    charge, discharge, reserve = [0.0 if abs(v) < 1e-7 else v for v in (charge, discharge, reserve)]
    fraction = float(np.clip(fraction, 0, 1))
    nominal = initial + b.eta_charge*charge*dt - discharge*dt/b.eta_discharge
    curtailed = max(solar*fraction, solar+discharge-charge+reserve-b.connection_mw, 0.0)
    base_export = solar-curtailed+discharge-charge
    activation_mwh = reserve*activation*dt
    energy = float(np.clip(nominal-activation_mwh/b.eta_discharge, 0, b.capacity_mwh))
    base_cash = price*base_export*dt
    activation_cash = price*activation_mwh
    capacity_cash = reserve_price*reserve*dt
    wear = b.degradation_aud_mwh*((charge+discharge)*dt+activation_mwh)
    return dict(energy_before_mwh=initial, energy_mwh=energy, charge_mw=charge,
        discharge_mw=discharge, enabled_reserve_mw=reserve, curtail_fraction=fraction,
        curtailed_mw=curtailed, base_export_mw=base_export,
        mean_export_mw=base_export+reserve*activation, peak_export_mw=base_export+reserve,
        price=price, reserve_price=reserve_price, solar_mw=solar,
        activation_fraction=activation, activation_energy_mwh=activation_mwh,
        base_energy_cash_aud=base_cash, activation_energy_cash_aud=activation_cash,
        capacity_cash_aud=capacity_cash, degradation_aud=wear,
        reward_aud=base_cash+activation_cash+capacity_cash-wear,
        no_activation_ledger_aud=base_cash+capacity_cash-b.degradation_aud_mwh*(charge+discharge)*dt)


def raw_missing_scada_timestamps(archive_path, duid, expected):
    wanted = set(pd.DatetimeIndex(expected))
    found = set()
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith('.csv'):
                continue
            with archive.open(name) as stream:
                for row in csv.reader(io.TextIOWrapper(stream, encoding='utf-8-sig')):
                    if len(row) > 6 and row[:3] == ['D', 'DISPATCH', 'UNIT_SCADA'] and row[5] == duid:
                        stamp = pd.Timestamp(row[4])
                        stamp = stamp.tz_localize(expected.tz) if stamp.tz is None else stamp.tz_convert(expected.tz)
                        if stamp in wanted:
                            found.add(stamp)
    return wanted-found


def verify_lock(c, lock):
    require(sha(ROOT / "configs/reserve_validation.json") == lock["config_sha256"], "Config differs from design lock")
    require(sha(ROOT / "docs/reserve_validation_protocol.md") == lock["protocol_sha256"], "Protocol differs from design lock")
    # Raw archive exposure is recorded rather than treated as a reason to reject
    # a date. Confirm every pre-lock archive still has the recorded byte size.
    for item in lock["raw_inventory"]:
        p = ROOT / item["file"]
        require(p.is_file() and p.stat().st_size == item["bytes"], f"Raw inventory changed/missing: {item['file']}")
    for item in lock["processed_exposure"]:
        p = ROOT / item["path"]
        require(p.is_file() and sha(p) == item["sha256"], f"Pre-existing processed file changed: {item['path']}")
        old = pd.read_csv(p, usecols=["timestamp"])
        ts = pd.to_datetime(old.timestamp).astype(str).to_numpy()
        digest = hashlib.sha256("\n".join(ts).encode()).hexdigest()
        require(digest == item["timestamp_sha256"], f"Processed timestamp inventory changed: {item['path']}")


def verify_market_exclusion(c, lock):
    prior = set()
    for item in lock["processed_exposure"]:
        x = pd.read_csv(ROOT / item["path"], usecols=["timestamp"])
        prior.update(pd.to_datetime(x.timestamp).astype(str))
    for w in c["windows"]:
        folder = ROOT / "data/expanded" / w["name"]
        failure_path = OUT / f"data_failure_{w['name'].replace('reserve_validation_', '')}.json"
        if not (folder / "market.csv").exists():
            require(failure_path.is_file(), f"No market data and no explicit failure record: {w['name']}")
            failure = load_json(failure_path)
            require(failure.get("window") == w["name"] and failure.get("status") == "data_unavailable", f"Invalid data failure record: {w['name']}")
            require(failure.get("expected_rows") == 8064 and len(failure.get("missing_solar_timestamps", [])) > 0, f"Failure record lacks exact gap evidence: {w['name']}")
            source = failure.get("source", {})
            archive = ROOT / source.get("file", "")
            require(archive.is_file() and archive.stat().st_size == source.get("bytes") and sha(archive) == source.get("sha256"), f"Failed-source archive evidence changed: {w['name']}")
            full = pd.date_range(pd.Timestamp(w["start"]) + pd.Timedelta(minutes=5), periods=8064, freq="5min", tz="Etc/GMT-10")
            missing = pd.DatetimeIndex(pd.to_datetime(failure["missing_solar_timestamps"]))
            require(missing.is_unique and missing.isin(full).all(), f"Failure timestamps invalid/outside window: {w['name']}")
            raw_missing = raw_missing_scada_timestamps(archive, c["duid"], full)
            require(set(missing) == raw_missing, f"Failure gaps disagree with raw SCADA contents: {w['name']}")
            require(not (folder / "market.csv").exists(), f"Failed window has a partial processed market file: {w['name']}")
            continue
        m = pd.read_csv(folder / "market.csv")
        expected = pd.date_range(pd.Timestamp(w["start"]) + pd.Timedelta(minutes=5), periods=w["days"] * 288, freq="5min", tz="Etc/GMT-10")
        actual = pd.DatetimeIndex(pd.to_datetime(m.timestamp))
        require(len(m) == 8064 and actual.is_unique and np.array_equal(actual.asi8, expected.asi8), f"Coverage/ordering invalid: {w['name']}")
        require(np.isfinite(m[["RRP", "RAISE6SECRRP", "SCADAVALUE", "solar_mw"]].to_numpy()).all(), f"Nonfinite market signal: {w['name']}")
        current = set(actual.astype(str))
        require(not (current & prior), f"Previously processed timestamp overlap: {w['name']}")
        prior.update(current)
        q = load_json(folder / "quality.json")
        require(q["rows"] == 8064 and q["missing_intervals"] == 0 and q["duplicate_intervals"] == 0 and q["interpolation"] is False, f"Quality metadata invalid: {w['name']}")
        require(q["negative_scada_clipped"] == int((m.SCADAVALUE < 0).sum()), f"SCADA clip count mismatch: {w['name']}")
        close(m.solar_mw.to_numpy(), m.SCADAVALUE.clip(lower=0).to_numpy() * c["solar_capacity_mw"] / 102, f"Solar conversion mismatch: {w['name']}")
        manifest = load_json(folder / "manifest.json")
        require(len(manifest) >= 2, f"Source manifest missing tables: {w['name']}")
        for entry in manifest:
            p = ROOT / entry["file"]
            require(p.is_file() and p.stat().st_size == entry["bytes"] and sha(p) == entry["sha256"], f"Acquisition archive hash mismatch: {entry['file']}")


def verify_source_lock(spec):
    for name, expected in spec["source_hashes"].items():
        p = ROOT / name
        require(p.is_file() and sha(p) == expected, f"Execution source/data changed: {name}")


def verify_window(c, wi, w):
    folder = OUT / w["name"]
    market = pd.read_csv(ROOT / "data/expanded" / w["name"] / "market.csv")
    market.timestamp = pd.to_datetime(market.timestamp)
    start = (c["train_days"] + c["context_days"]) * 288
    train_end = c["train_days"] * 288
    test = market.iloc[start:].reset_index(drop=True)
    require(len(test) == 2016 and str(market.timestamp.iloc[start]) == w["test_start"] and str(market.timestamp.iloc[-1]) == w["test_end"], f"Test boundary mismatch: {w['name']}")
    model = JointForecaster(market, c)
    points = model.point_cube(market, start, len(market))
    saved = np.load(folder / "forecast_model.npz")
    close(saved["points"], points, f"Forecast cube mismatch: {w['name']}", atol=1e-10)
    close(saved["price_initial_weights"], model.initial_weights, f"Fit weights mismatch: {w['name']}", atol=1e-10)
    previous_q = market.RAISE6SECRRP.iloc[start-1:len(market)-1].to_numpy()
    close(saved["previous_q"], previous_q, f"Persistence alignment mismatch: {w['name']}", atol=0)
    fit = load_json(folder / "fit_metadata.json")
    require(fit["train_end_exclusive"] == train_end and fit["last_training_target"] == train_end-1 and fit["feature_last_training_origin"] < train_end and fit["test_start"] == start and fit["refit_on_context_or_test"] is False, f"Chronological fit metadata invalid: {w['name']}")
    terminal = float(market.RRP.iloc[:train_end].median())
    close(fit["terminal_aud_mwh"], terminal, f"Terminal mark mismatch: {w['name']}")
    cases = {"none": np.zeros(2016)}
    for seed in c["activation_seeds"]:
        rng = np.random.default_rng(np.random.SeedSequence([c["activation_seed_salt"], seed, wi]))
        cases[f"iid_{seed}"] = (rng.uniform(size=2016) < c["activation_probability"]).astype(float)
    saved_cases = pd.read_csv(folder / "activation_paths.csv")
    require(list(saved_cases.columns) == ["timestamp", *cases.keys()], f"Activation case columns mismatch: {w['name']}")
    require(np.array_equal(pd.to_datetime(saved_cases.timestamp).astype(str), test.timestamp.astype(str)), f"Activation timestamps mismatch: {w['name']}")
    for name, values in cases.items():
        close(saved_cases[name], values, f"Activation stream mismatch {w['name']} {name}", atol=0)

    solver = pd.read_csv(folder / "planning_solver.csv", float_precision="round_trip")
    require(solver.solve_id.is_unique and np.array_equal(solver.solve_id.to_numpy(), np.arange(len(solver))), f"Solver IDs invalid: {w['name']}")
    gap = np.abs(solver.primal_objective_aud - solver.dual_bound_aud)
    require(np.isfinite(gap).all() and (gap <= 1e-4 + 1e-6*np.abs(solver.primal_objective_aud)).all(), f"MILP certificate gap exceeds tolerance: {w['name']}")
    require(solver.success.astype(bool).all(), f"MILP success flag false: {w['name']}")
    for sr in solver.itertuples(index=False):
        offset = int(sr.decision_index) - start
        require(0 <= offset < 2016 and int(sr.horizon) == c["horizon"], f"Solver origin/horizon invalid: {w['name']} solve {sr.solve_id}")
        issue = points[offset].copy()
        if sr.variant == "persistence":
            issue[:, 1] = previous_q[offset]
        else:
            require(sr.variant == "original", f"Unknown solver forecast variant: {w['name']} solve {sr.solve_id}")
        close([sr.forecast_p, sr.forecast_q, sr.forecast_solar], issue[0], f"Issued forecast input mismatch: {w['name']} solve {sr.solve_id}", atol=1e-10)

    expected_aliases = {f"iid_{s}" for s in c["activation_seeds"]}
    aliases = pd.read_csv(folder / "aliases.csv")
    require(set(aliases.case) == expected_aliases and len(aliases) == 3, f"Energy-only aliases missing/extra: {w['name']}")
    canonical_tr = pd.read_csv(folder / "energy_only_none_trajectory.csv", float_precision="round_trip")
    canonical_q = pd.read_csv(folder / "energy_only_none_queries.csv", float_precision="round_trip")
    for row in aliases.itertuples():
        require(row.method == "energy_only" and row.source_case == "energy_only_none" and row.source_queries == "energy_only_none_queries.csv" and row.equivalence.startswith("Physical/cash/queries only"), f"Invalid alias declaration: {w['name']} {row.case}")
        alias_values = cases[row.case]
        require(np.any(alias_values), f"Seeded alias unexpectedly has no requests: {w['name']} {row.case}")
    actual_metrics = []
    seen_cache = {}
    first_solve_order = []
    used_solve_ids = set()
    counts = dict(solver_rows=len(solver), filter_rows=0, query_intervals=0,
        cache_hits=0, distinct_cache_keys=0)
    for method in c["methods"]:
        for case, activation in cases.items():
            if method == "energy_only" and case != "none":
                continue
            stem = f"{method}_{case}"
            tr = pd.read_csv(folder / f"{stem}_trajectory.csv", float_precision="round_trip")
            daily = pd.read_csv(folder / f"{stem}_daily.csv")
            queries = pd.read_csv(folder / f"{stem}_queries.csv", float_precision="round_trip")
            filters = pd.read_csv(folder / f"{stem}_filter.csv", float_precision="round_trip") if method == "fixed_mark" else None
            metric = load_json(folder / f"{stem}_metrics.json")
            require(len(tr) == len(queries) == 2016 and len(daily) == 7, f"Output row counts invalid: {w['name']} {stem}")
            counts["query_intervals"] += len(queries)
            counts["cache_hits"] += int(queries.cache_hit.astype(bool).sum())
            if filters is not None:
                require(len(filters) == 2016, f"Fixed-mark filter row count invalid: {w['name']} {stem}")
                counts["filter_rows"] += len(filters)
            qlimit = 4.0 if method in ("joint_nominal", "q_persistence") else 0.0
            variant = "persistence" if method == "q_persistence" else "original"
            expected_index = np.arange(start, start+2016)
            close(queries.decision_index, expected_index, f"Decision index mismatch: {w['name']} {stem}", atol=0)
            require((queries.reserve_limit == qlimit).all() and (queries.variant == variant).all(), f"Query settings mismatch: {w['name']} {stem}")
            require((queries.energy_hex == queries.energy_mwh.map(float).map(float.hex)).all(), f"SOC exact-key mismatch: {w['name']} {stem}")
            # Replay the exact physical and cash ledger from recorded controls.
            energy = float(c["battery"]["initial_mwh"])
            for j, row in enumerate(tr.itertuples(index=False)):
                # The planner's control is recoverable through the solve identity; fixed_mark replaces its reserve only.
                qi = queries.iloc[j]
                sr = solver.iloc[int(qi.solve_id)]
                base_control = np.array([sr[f"control_{k}"] for k in range(6)])
                key = (int(qi.decision_index), str(qi.energy_hex), float(qi.reserve_limit).hex(), str(qi.variant))
                repeated = key in seen_cache
                expected_id = seen_cache[key] if repeated else int(qi.solve_id)
                require(bool(qi.cache_hit) == repeated and int(qi.solve_id) == expected_id, f"Cache hit/identity mismatch: {w['name']} {stem} row{j}")
                if not repeated:
                    seen_cache[key] = int(qi.solve_id)
                    first_solve_order.append(int(qi.solve_id))
                used_solve_ids.add(int(qi.solve_id))
                require(int(sr.decision_index) == int(qi.decision_index) and sr.variant == variant and sr.reserve_limit == qlimit and sr.energy_hex == qi.energy_hex, f"Cache identity mismatch: {w['name']} {stem} row{j}")
                close(qi.energy_mwh, row.energy_before_mwh, f"Query state mismatch: {w['name']} {stem} row{j}")
                close(base_control[:3], [row.charge_mw, row.discharge_mw, row.curtail_fraction], f"Control identity mismatch: {w['name']} {stem} row{j}")
                close(base_control[3], row.energy_before_mwh + c["battery"]["eta_charge"]*row.charge_mw/12 - row.discharge_mw/(12*c["battery"]["eta_discharge"]), f"Planned next-energy identity mismatch: {w['name']} {stem} row{j}")
                if method == "fixed_mark":
                    fr = filters.iloc[j]
                    p, q, solar = points[j, 0]
                    grid = np.arange(21, dtype=float)
                    curve = terminal * (grid - 10)
                    reserve, gain, candidates = reenumerate_fixed_filter(Battery(**c["battery"]), energy, base_control, p, q, solar, c["activation_probability"], grid, curve)
                    close(fr.chosen_reserve_mw, reserve, f"Fixed-mark optimum mismatch: {w['name']} {stem} row{j}")
                    close(fr.predicted_gain_aud, gain, f"Fixed-mark gain mismatch: {w['name']} {stem} row{j}")
                    require(int(fr.candidate_count) == len(candidates), f"Fixed-mark candidate count mismatch: {w['name']} {stem} row{j}")
                    base_control[5] = reserve
                else:
                    base_control = base_control.copy()
                    close(row.enabled_reserve_mw, base_control[5], f"Reserve control mismatch: {w['name']} {stem} row{j}")
                p, q, solar = points[j, 0]
                if variant == "persistence":
                    q = previous_q[j]
                b = Battery(**c["battery"])
                price = float(market.RRP.iloc[start+j])
                observed_q = float(market.RAISE6SECRRP.iloc[start+j])
                solar_actual = float(market.solar_mw.iloc[start+j])
                act = float(activation[j])
                expected = execute_joint(b, energy, base_control, price, observed_q, solar_actual, act)
                independent = independently_deliver(b, energy, base_control, price, observed_q, solar_actual, act)
                require(str(pd.Timestamp(row.timestamp)) == str(market.timestamp.iloc[start+j]), f"Trajectory timestamp mismatch: {w['name']} {stem} row{j}")
                for field in ["energy_before_mwh", "energy_mwh", "charge_mw", "discharge_mw", "enabled_reserve_mw", "curtail_fraction", "curtailed_mw", "base_export_mw", "mean_export_mw", "peak_export_mw", "price", "reserve_price", "solar_mw", "activation_fraction", "activation_energy_mwh", "base_energy_cash_aud", "activation_energy_cash_aud", "capacity_cash_aud", "degradation_aud", "reward_aud", "no_activation_ledger_aud"]:
                    close(getattr(row, field), expected[field], f"Physics/cash mismatch {field}: {w['name']} {stem} row{j}")
                    close(getattr(row, field), independent[field], f"Independent equation mismatch {field}: {w['name']} {stem} row{j}")
                energy = expected["energy_mwh"]
            close(daily.cash_aud, tr.groupby(np.arange(len(tr))//288).reward_aud.sum().to_numpy(), f"Daily cash summary mismatch: {w['name']} {stem}")
            daily_mark = np.asarray([terminal*(tr.energy_mwh.iloc[(day+1)*288-1]-tr.energy_before_mwh.iloc[day*288]) for day in range(7)])
            daily_passive = np.asarray([((tr.price*np.minimum(tr.solar_mw, c["battery"]["connection_mw"]) / 12).iloc[day*288:(day+1)*288]).sum() for day in range(7)])
            close(daily.inventory_mark_aud, daily_mark, f"Daily inventory mark mismatch: {w['name']} {stem}")
            close(daily.passive_solar_aud, daily_passive, f"Daily passive benchmark mismatch: {w['name']} {stem}")
            close(daily.net_value_aud, daily.cash_aud.to_numpy()+daily.inventory_mark_aud.to_numpy(), f"Daily marked value mismatch: {w['name']} {stem}")
            close(daily.incremental_value_aud, daily.net_value_aud.to_numpy()-daily.passive_solar_aud.to_numpy(), f"Daily incremental value mismatch: {w['name']} {stem}")
            mark = terminal * (energy - c["battery"]["initial_mwh"])
            close(metric["net_value_aud"], tr.reward_aud.sum() + mark, f"Net marked value mismatch: {w['name']} {stem}")
            close(metric["cash_aud"], tr.reward_aud.sum(), f"Cash metric mismatch: {w['name']} {stem}")
            close(metric["inventory_mark_aud"], mark, f"Inventory mark metric mismatch: {w['name']} {stem}")
            close(metric["activation_mwh"], tr.activation_energy_mwh.sum(), f"Activation total mismatch: {w['name']} {stem}")
            require(metric["requested_full_intervals"] == int(activation.sum()), f"Requested activation count mismatch: {w['name']} {stem}")
            close(metric["capacity_cash_aud"], tr.capacity_cash_aud.sum(), f"Capacity cash mismatch: {w['name']} {stem}")
            close(metric["degradation_aud"], tr.degradation_aud.sum(), f"Wear summary mismatch: {w['name']} {stem}")
            close(metric["enabled_capacity_mw_h"], tr.enabled_reserve_mw.sum()/12, f"Enabled capacity total mismatch: {w['name']} {stem}")
            close(metric["worst_daily_incremental_aud"], daily.incremental_value_aud.min(), f"Worst-day metric mismatch: {w['name']} {stem}")
            close(metric["daily_cvar_loss_75_aud"], empirical_cvar(-daily.incremental_value_aud.to_numpy(), 0.75), f"Daily CVaR metric mismatch: {w['name']} {stem}")
            require(metric["days"] == 7 and metric["controller_intervals"] == 2016 and metric["activation_historical"] is False and metric["capacity_assumed_enabled"] is True, f"Interpretation metadata mismatch: {w['name']} {stem}")
            close(metric["planning_queries"], len(queries), f"Planning query count mismatch: {w['name']} {stem}", atol=0)
            close(metric["unique_new_solves"], int((~queries.cache_hit.astype(bool)).sum()), f"Unique solve count mismatch: {w['name']} {stem}", atol=0)
            actual_metrics.append(metric)
    require(len(actual_metrics) == 13, f"Expected 13 runs for {w['name']}, got {len(actual_metrics)}")
    require(first_solve_order == list(range(len(solver))) and used_solve_ids == set(range(len(solver))), f"Solver IDs not contiguous, first-used, and fully referenced: {w['name']}")
    counts["distinct_cache_keys"] = len(seen_cache)
    require(counts["distinct_cache_keys"] == len(solver), f"Distinct cache key count differs from solver row count: {w['name']}")
    # Alias means all three seeded energy-only logical cells resolve to the canonical output.
    require(len(canonical_tr) == 2016 and len(canonical_q) == 2016, f"Energy alias source invalid: {w['name']}")
    return actual_metrics, counts


def verify_aggregate(c, all_metrics, eligible_windows, unavailable_windows):
    actual = pd.DataFrame(all_metrics)
    primary = []
    secondary = []
    paired = {}
    zero_request = {}
    for w in eligible_windows:
        d = actual[actual.window == w["name"]].set_index(["method", "case"])
        diffs = [d.loc[("q_persistence", f"iid_{seed}"), "net_value_aud"] - d.loc[("joint_nominal", f"iid_{seed}"), "net_value_aud"] for seed in c["activation_seeds"]]
        primary.append(float(np.mean(diffs)))
        paired[w["name"]] = diffs
        zero_request[w["name"]] = float(d.loc[("q_persistence", "none"), "net_value_aud"] - d.loc[("joint_nominal", "none"), "net_value_aud"])
        for method in ["energy_only", "fixed_mark"]:
            for seed in c["activation_seeds"]:
                baseline_case = "none" if method == "energy_only" else f"iid_{seed}"
                secondary.append(d.loc[("q_persistence", f"iid_{seed}"), "net_value_aud"] - d.loc[(method, baseline_case), "net_value_aud"])
    rootmetrics = pd.read_csv(OUT / "metrics.csv")
    expected_runs = 13 * len(eligible_windows)
    expected_aliases = 3 * len(eligible_windows)
    expected_cells = 16 * len(eligible_windows)
    expected_intervals = 2016 * expected_runs
    require(len(rootmetrics) == expected_runs and len(all_metrics) == expected_runs, f"Aggregate run count mismatch: expected {expected_runs}")
    root_aliases = pd.read_csv(OUT / "aliases.csv")
    require(len(root_aliases) == expected_aliases, f"Aggregate alias count mismatch: expected {expected_aliases}")
    expected_alias_pairs = {(w["name"], f"iid_{s}") for w in eligible_windows for s in c["activation_seeds"]}
    require(set(zip(root_aliases.window, root_aliases.case)) == expected_alias_pairs, "Aggregate alias mappings mismatch")
    complete = load_json(OUT / "COMPLETE.json")
    expected_status = "complete" if not unavailable_windows else "complete_with_data_failure"
    require(complete["status"] == expected_status and complete["planned_windows"] == len(c["windows"]) and complete["completed_windows"] == len(eligible_windows) and complete["unavailable_windows"] == len(unavailable_windows), "Completion eligibility totals mismatch")
    require(complete["planned_logical_cells"] == 16*len(c["windows"]) and complete["unavailable_logical_cells"] == 16*len(unavailable_windows), "Planned/unavailable cell totals mismatch")
    require(complete["actual_runs"] == expected_runs and complete["aliases"] == expected_aliases and complete["logical_cells"] == expected_cells and complete["actual_intervals"] == expected_intervals, "Completion manifest totals mismatch")
    require(np.isfinite(primary + secondary).all(), "Nonfinite contrast")
    require(set(actual.window.unique()) == {w["name"] for w in eligible_windows}, "Aggregate includes a failed or omits an eligible window")
    for m in all_metrics:
        close(rootmetrics.loc[(rootmetrics.window == m["window"]) & (rootmetrics.method == m["method"]) & (rootmetrics.case == m["case"]), "net_value_aud"].iloc[0], m["net_value_aud"], "Aggregate metric CSV mismatch")
    return dict(window_means=primary, paired_seed_differences=paired,
        equal_window_mean=float(np.mean(primary)), median=float(np.median(primary)),
        minimum=float(np.min(primary)), maximum=float(np.max(primary)),
        positive_windows=int(np.sum(np.asarray(primary) > 0)),
        zero_request_differences=zero_request)


def main():
    require((OUT / "COMPLETE.json").exists(), "No completed run found")
    c = load_json(ROOT / "configs/reserve_validation.json")
    lock = load_json(OUT / "design_lock.json")
    verify_lock(c, lock)
    eligibility = load_json(OUT / "eligibility.json")
    require(eligibility["classified_before_model_fits"] is True and eligibility["config_sha256"] == lock["config_sha256"] and eligibility["design_lock_sha256"] == sha(OUT / "design_lock.json"), "Eligibility classification lacks pre-fit design linkage")
    require(eligibility["addendum_sha256"] == sha(ROOT / "docs/reserve_validation_data_addendum.md"), "Data-failure addendum hash mismatch")
    classified = {entry["window"]: entry for entry in eligibility["windows"]}
    require(set(classified) == {w["name"] for w in c["windows"]} and len(eligibility["windows"]) == len(c["windows"]), "Eligibility must classify every planned window exactly once")
    for i, w in enumerate(c["windows"]):
        entry = classified[w["name"]]
        require(entry["window_id"] == i and entry["status"] in ("eligible", "data_unavailable"), f"Invalid eligibility entry: {w['name']}")
        require(entry["status"] == "eligible" if (ROOT / "data/expanded" / w["name"] / "market.csv").exists() else entry["status"] == "data_unavailable", f"Eligibility does not match data presence: {w['name']}")
    verify_market_exclusion(c, lock)
    spec = load_json(OUT / "run_spec.json")
    verify_source_lock(spec)
    execution_lock = load_json(OUT / "execution_lock.json")
    require(sha(OUT / "run_spec.json") == execution_lock["spec_sha256"], "Execution spec hash mismatch")
    all_metrics = []
    eligible = []
    unavailable = []
    verification_counts = dict(solver_rows=0, filter_rows=0, query_intervals=0, cache_hits=0, distinct_cache_keys=0)
    for wi, w in enumerate(c["windows"]):
        if classified[w["name"]]["status"] == "eligible":
            eligible.append(w)
            metrics, counts = verify_window(c, wi, w)
            all_metrics.extend(metrics)
            for key in verification_counts:
                verification_counts[key] += counts[key]
        else:
            unavailable.append(w)
            require((ROOT / classified[w["name"]]["failure_path"]).is_file(), f"Eligibility failure evidence missing: {w['name']}")
            require(not (OUT / w["name"]).exists(), f"Outputs exist for unavailable window: {w['name']}")
    means = verify_aggregate(c, all_metrics, eligible, unavailable)
    lock_time = datetime.fromisoformat(execution_lock["frozen_at_utc"].replace("Z", "+00:00"))
    eligibility_time = datetime.fromisoformat(eligibility["created_at_utc"].replace("Z", "+00:00"))
    require(lock_time >= eligibility_time, "Execution source lock predates eligibility classification")
    summary = dict(status="passed", eligible_windows=len(eligible), failed_windows=len(unavailable),
        actual_runs=len(all_metrics), aliases=3*len(eligible), logical_cells=16*len(eligible),
        intervals=2016*len(all_metrics), source_hashes=spec["source_hashes"],
        design_lock_sha256=sha(OUT/"design_lock.json"), eligibility_sha256=sha(OUT/"eligibility.json"),
        run_spec_sha256=sha(OUT/"run_spec.json"), execution_lock_sha256=sha(OUT/"execution_lock.json"),
        verifier_sha256=sha(Path(__file__)), verification_counts=verification_counts,
        primary_contrast=means)
    (OUT/"verification.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        raise
