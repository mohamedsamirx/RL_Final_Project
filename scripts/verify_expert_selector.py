"""Independent integrity audit for the state-aware expert-selector development run."""
from pathlib import Path
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from expert_selector_core import EXPERTS, causal_context, greedy_choice
from solar_bidding.fcas import execute_joint
from solar_bidding.fcas_learning import JointForecaster
from solar_bidding.model import Battery
from solar_bidding.scenario import empirical_cvar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_selector"
START = 6048
DT = 1 / 12
TOL = 3e-7


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, atol=TOL, rtol=1e-9):
    if not np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), atol=atol, rtol=rtol, equal_nan=False):
        raise AssertionError(message)


def read_csv(path, exact=False):
    return pd.read_csv(path, float_precision="round_trip" if exact else None)


def load_block(block):
    frame = read_csv(ROOT / block["market"])
    frame.timestamp = pd.to_datetime(frame.timestamp)
    with np.load(ROOT / block["forecast"]) as z:
        points = z["points"].copy()
    terminal = float(frame.RRP.iloc[:4032].median())
    context, names = causal_context(frame, points, START, terminal)
    require(len(frame) == 8064 and points.shape == (2016, 72, 3) and len(context) == 2016, f"Invalid block dimensions: {block['name']}")
    return frame, points, terminal, context, names


def verify_cached_forecast(config, block):
    frame = read_csv(ROOT / block["market"])
    frame.timestamp = pd.to_datetime(frame.timestamp)
    with np.load(ROOT / block["forecast"]) as z:
        points = z["points"].copy()
        saved_weights = z["price_initial_weights"].copy()
    model = JointForecaster(frame, config)
    require(np.array_equal(model.initial_weights, saved_weights), f"Cached initial forecast weights differ from independent fit: {block['name']}")
    recreated = model.point_cube(frame, START, len(frame))
    require(np.array_equal(recreated, points), f"Cached forecast points differ from independent causal replay: {block['name']}")
    terminal = float(frame.RRP.iloc[:4032].median())
    context, _ = causal_context(frame, points, START, terminal)
    for offset in (0, 1, 12, 288, 1000, 2014):
        origin = START+offset
        changed = frame.copy()
        changed.loc[origin:, ["RRP", "RAISE6SECRRP", "solar_mw"]] = np.array([8765.0, 4321.0, 19.0])
        altered_context, _ = causal_context(changed, points[offset:offset+1], origin, terminal)
        require(np.array_equal(context[offset], altered_context[0]), f"Causal observation changes under current/future-signal perturbation: {block['name']} offset {offset}")
    return context


def independent_step(b, energy, control, price, reserve_price, solar, activation):
    """Recompute the executor ledger directly from the locked battery equations."""
    charge, discharge, fraction, _, _, reserve = map(float, control)
    charge, discharge, reserve = [0.0 if abs(v) < 1e-7 else v for v in (charge, discharge, reserve)]
    fraction = float(np.clip(fraction, 0, 1))
    nominal = energy + b.eta_charge * charge * DT - discharge * DT / b.eta_discharge
    curtailed = max(solar * fraction, solar + discharge - charge + reserve - b.connection_mw, 0.0)
    base_export = solar - curtailed + discharge - charge
    activation_mwh = reserve * activation * DT
    next_energy = float(np.clip(nominal - activation_mwh / b.eta_discharge, 0, b.capacity_mwh))
    base_cash = price * base_export * DT
    activation_cash = price * activation_mwh
    capacity_cash = reserve_price * reserve * DT
    wear = b.degradation_aud_mwh * ((charge + discharge) * DT + activation_mwh)
    return dict(energy_before_mwh=energy, energy_mwh=next_energy, charge_mw=charge,
        discharge_mw=discharge, enabled_reserve_mw=reserve, curtail_fraction=fraction,
        curtailed_mw=curtailed, base_export_mw=base_export,
        mean_export_mw=base_export + reserve * activation, peak_export_mw=base_export + reserve,
        price=price, reserve_price=reserve_price, solar_mw=solar,
        activation_fraction=activation, activation_energy_mwh=activation_mwh,
        base_energy_cash_aud=base_cash, activation_energy_cash_aud=activation_cash,
        capacity_cash_aud=capacity_cash, degradation_aud=wear,
        reward_aud=base_cash + activation_cash + capacity_cash - wear,
        no_activation_ledger_aud=base_cash + capacity_cash - b.degradation_aud_mwh * (charge + discharge) * DT)


def fixed_filter_independent(b, energy, control, p, q, solar, probability, terminal):
    """Vectorized exact piecewise-linear reserve enumeration, independent of the selector helper."""
    charge, discharge = [0.0 if abs(float(v)) < 1e-7 else float(v) for v in control[:2]]
    fraction = float(np.clip(control[2], 0, 1))
    nominal = energy + b.eta_charge * charge * DT - discharge * DT / b.eta_discharge
    if charge > 0:
        reserves = np.array([0.0])
    else:
        limit = max(0.0, min(4.0, b.power_mw - discharge, nominal * b.eta_discharge / DT))
        kink = b.connection_mw - solar * (1 - fraction) - discharge + charge
        knots = (nominal - np.arange(21, dtype=float)) * b.eta_discharge / DT
        reserves = np.unique(np.clip(np.r_[0.0, limit, kink, knots], 0.0, limit))
    base_curtail = max(solar * fraction, solar + discharge - charge - b.connection_mw, 0.0)
    reserve_curtail = np.maximum.reduce((np.full(len(reserves), solar * fraction),
        solar + discharge - charge + reserves - b.connection_mw, np.zeros(len(reserves))))
    export0 = solar - base_curtail + discharge - charge
    exportr = solar - reserve_curtail + discharge - charge
    idle_delta = p * (exportr - export0) * DT + q * reserves * DT
    e_full = np.clip(nominal - reserves * DT / b.eta_discharge, 0.0, b.capacity_mwh)
    curve = terminal * (np.arange(21, dtype=float) - 10)
    continuation = np.interp(e_full, np.arange(21), curve) - np.interp(nominal, np.arange(21), curve)
    full_delta = p * reserves * DT - b.degradation_aud_mwh * reserves * DT + continuation
    gains = idle_delta + probability * full_delta
    best = int(np.flatnonzero(gains >= gains.max() - 1e-9)[0])
    return float(reserves[best]), float(gains[best]), len(reserves)


def verify_solver_bank(solver, frame, points, terminal, battery, label):
    """Audit saved solver certificates, full forecast objective offsets and first-step constraints."""
    require(solver.solve_id.is_unique and np.array_equal(solver.solve_id.to_numpy(), np.arange(len(solver))), f"{label}: solve ids invalid")
    exact_energy_hex = solver.energy_mwh.map(float).map(float.hex).astype(str)
    require(exact_energy_hex.equals(solver.energy_hex.astype(str)), f"{label}: solver SOC hex mismatches exact SOC floats")
    require(solver.success.astype(bool).all() and (solver.status.to_numpy() == 0).all(), f"{label}: solver did not report success/status 0")
    primal = solver.primal_objective_aud.to_numpy(dtype=float)
    dual = solver.dual_bound_aud.to_numpy(dtype=float)
    abs_gap = np.abs(primal-dual)
    rel_gap = abs_gap/np.maximum(np.abs(primal), np.finfo(float).tiny)
    close(solver.absolute_gap_aud.to_numpy(), abs_gap, f"{label}: solver absolute gap field mismatch", atol=2e-12)
    close(solver.relative_gap.to_numpy(), rel_gap, f"{label}: solver relative gap field mismatch", atol=3e-12)
    require((rel_gap <= 1e-6+2e-12).all(), f"{label}: solver relative gap exceeds 1e-6")
    controls = solver[[f"control_{j}" for j in range(6)]].to_numpy(dtype=float)
    initial = solver.energy_mwh.to_numpy(dtype=float)
    limit = solver.reserve_limit.to_numpy(dtype=float)
    c, d, f, epost, mode, r = controls.T
    nominal = initial + battery.eta_charge*c*DT-d*DT/battery.eta_discharge
    require((np.abs(epost-nominal) <= TOL).all(), f"{label}: first-action SOC recurrence mismatch")
    require(((c >= -TOL) & (d >= -TOL) & (r >= -TOL)).all(), f"{label}: negative first-action charge/discharge/reserve")
    require((np.minimum(np.abs(mode), np.abs(mode-1)) <= TOL).all(), f"{label}: first-action mode is not binary")
    require(((f >= -TOL) & (f <= 1+TOL)).all(), f"{label}: curtailment fraction out of bounds")
    require(((nominal >= -TOL) & (nominal <= battery.capacity_mwh+TOL)).all(), f"{label}: nominal SOC out of bounds")
    require((c <= battery.power_mw*mode+TOL).all(), f"{label}: charging-mode power constraint failed")
    require((d+r <= battery.power_mw*(1-mode)+TOL).all(), f"{label}: discharging/reserve mode power constraint failed")
    require((r <= limit+TOL).all(), f"{label}: reserve limit failed")
    require((nominal-r*DT/battery.eta_discharge >= -TOL).all(), f"{label}: first action lacks full interval reserve energy")
    return_errors = []
    for index, row in enumerate(solver.itertuples(index=False)):
        offset = int(row.decision_index)-START
        require(0 <= offset < len(points) and int(row.horizon) == 72, f"{label}: solver origin/horizon invalid")
        issue = points[offset].copy()
        if row.variant == "persistence":
            q_prev = float(frame.RAISE6SECRRP.iloc[int(row.decision_index)-1])
            issue[:, 1] = q_prev
        else:
            require(row.variant == "original", f"{label}: unknown forecast variant")
        close([row.forecast_p,row.forecast_q,row.forecast_solar], issue[0], f"{label}: first issued forecast mismatch")
        solar_now = float(issue[0,2])
        peak = solar_now*(1-f[index])+d[index]-c[index]+r[index]
        base = solar_now*(1-f[index])+d[index]-c[index]
        require(peak <= battery.connection_mw+TOL and base >= -battery.connection_mw-TOL, f"{label}: first-action connection feasibility failed")
        constant = float(np.sum(issue[:,0]*(issue[:,2]-np.minimum(issue[:,2],battery.connection_mw)))*DT-terminal*initial[index])
        return_errors.append(float(row.predicted_return_aud)+float(row.primal_objective_aud)-constant)
    close(return_errors, np.zeros(len(return_errors)), f"{label}: predicted return/primal/constant identity mismatch", atol=4e-7)
    return dict(rows=len(solver), max_absolute_gap_aud=float(abs_gap.max(initial=0)),
        max_relative_gap=float(rel_gap.max(initial=0)), rows_at_gap_limit=int(np.sum(rel_gap >= 1e-6*(1-1e-12))))


def summarize_trajectory(tr, terminal, battery):
    daily = []
    for offset in range(0, len(tr), 288):
        part = tr.iloc[offset:offset+288]
        cash = float(part.reward_aud.sum())
        mark = terminal * (float(part.energy_mwh.iloc[-1])-float(part.energy_before_mwh.iloc[0]))
        passive = float((part.price*np.minimum(part.solar_mw, battery.connection_mw)*DT).sum())
        daily.append(dict(start=str(part.timestamp.iloc[0]), cash_aud=cash, inventory_mark_aud=mark,
            passive_solar_aud=passive, net_value_aud=cash+mark, incremental_value_aud=cash+mark-passive))
    daily = pd.DataFrame(daily)
    result = dict(net_value_aud=float(daily.net_value_aud.sum()), cash_aud=float(tr.reward_aud.sum()),
        inventory_mark_aud=terminal*(float(tr.energy_mwh.iloc[-1])-battery.initial_mwh),
        final_energy_mwh=float(tr.energy_mwh.iloc[-1]), capacity_cash_aud=float(tr.capacity_cash_aud.sum()),
        activation_cash_aud=float(tr.activation_energy_cash_aud.sum()), activation_mwh=float(tr.activation_energy_mwh.sum()),
        degradation_aud=float(tr.degradation_aud.sum()), enabled_capacity_mw_h=float(tr.enabled_reserve_mw.sum()/12),
        worst_daily_incremental_aud=float(daily.incremental_value_aud.min()),
        daily_cvar_loss_75_aud=empirical_cvar(-daily.incremental_value_aud.to_numpy(), .75), intervals=len(tr))
    return daily, result


def compare_summary(record, expected, label):
    for key, value in expected.items():
        if isinstance(value, (int, np.integer)):
            require(int(record[key]) == int(value), f"{label}: summary count mismatch {key}")
        elif isinstance(value, (float, np.floating)):
            close(record[key], value, f"{label}: summary mismatch {key}", atol=4e-7)


def verify_recorded_trajectory(frame, market_start, trajectory, query, solver, battery, activation, variant, label, fixed_filter=False, points=None, terminal=None, probability=1/96):
    require(len(trajectory) == len(query) == len(activation), f"{label}: row count mismatch")
    energy = battery.initial_mwh
    for j, (tr, qr) in enumerate(zip(trajectory.itertuples(index=False), query.itertuples(index=False))):
        absolute = market_start+j
        require(int(qr.decision_index) == absolute, f"{label}: query index mismatch at {j}")
        require(float(qr.energy_mwh).hex() == str(qr.energy_hex), f"{label}: exact SOC key mismatch at {j}")
        close(qr.energy_mwh, energy, f"{label}: query SOC mismatch at {j}", atol=0)
        sr = solver.iloc[int(qr.solve_id)]
        action = np.asarray([sr[f"control_{k}"] for k in range(6)], dtype=float)
        if str(qr.expert) == "fixed_mark":
            require(fixed_filter and points is not None and terminal is not None, f"{label}: fixed-mark filter evidence missing")
            offset = absolute-START
            reserve, gain, candidate_count = fixed_filter_independent(battery, energy, action, *points[offset, 0], probability, terminal)
            close(qr.chosen_reserve_mw, reserve, f"{label}: fixed-mark reserve choice mismatch at {j}")
            close(qr.predicted_gain_aud, gain, f"{label}: fixed-mark gain mismatch at {j}")
            require(int(qr.candidate_count) == candidate_count, f"{label}: fixed-mark candidate count mismatch at {j}")
            action[5] = reserve
        p, q, solar = map(float, frame[["RRP", "RAISE6SECRRP", "solar_mw"]].iloc[absolute])
        expected = execute_joint(battery, energy, action, p, q, solar, float(activation[j]))
        independent = independent_step(battery, energy, action, p, q, solar, float(activation[j]))
        require(str(pd.Timestamp(tr.timestamp)) == str(frame.timestamp.iloc[absolute]), f"{label}: trajectory timestamp mismatch at {j}")
        for field in independent:
            close(getattr(tr, field), expected[field], f"{label}: executor replay mismatch {field} at {j}")
            close(getattr(tr, field), independent[field], f"{label}: independent ledger mismatch {field} at {j}")
        energy = expected["energy_mwh"]


def verify_sampling_and_states(config, block, window_id, counters):
    folder = OUT / "training" / block["name"]
    frame, points, terminal, context, names = load_block(block)
    sample = read_csv(folder / "sampling.csv", exact=True)
    actual = frame.iloc[START:START + 2015]
    rare = (np.abs(actual.RRP.to_numpy()) >= config["rare_absolute_energy_price"]) | (actual.RAISE6SECRRP.to_numpy() >= config["rare_reserve_price"])
    probability = np.where(rare, 1.0, config["origin_probability"])
    draw = np.random.default_rng(np.random.SeedSequence([config["sampling_seed"], window_id])).uniform(size=2015)
    included = draw < probability
    require(len(sample) == 2015, f"Sampling table length mismatch: {block['name']}")
    close(sample.offset, np.arange(2015), f"Sampling offsets mismatch: {block['name']}", atol=0)
    close(sample.decision_index, START + np.arange(2015), f"Sampling decision indices mismatch: {block['name']}", atol=0)
    require(np.array_equal(sample.rare.astype(bool), rare), f"Rare strata mismatch: {block['name']}")
    close(sample.inclusion_probability, probability, f"Sampling propensities mismatch: {block['name']}", atol=0)
    close(sample.uniform_draw, draw, f"Sampling draws mismatch: {block['name']}", atol=0)
    require(np.array_equal(sample.included.astype(bool), included), f"Sampling inclusion mismatch: {block['name']}")

    with np.load(folder / "dataset.npz") as z:
        data = {key: z[key].copy() for key in z.files}
    state_offsets = np.repeat(np.flatnonzero(included), len(config["energy_grid_mwh"]))
    energy_grid = np.asarray(config["energy_grid_mwh"], dtype=float)
    states = len(state_offsets)
    require(data["X"].shape == (states, 1 + context.shape[1]), f"State feature shape mismatch: {block['name']}")
    expected_energy = np.tile(energy_grid, int(included.sum()))
    expected_origin = START + state_offsets
    close(data["energy"], expected_energy, f"State energy grid/order mismatch: {block['name']}", atol=0)
    close(data["origin"], expected_origin, f"Sampled origin order mismatch: {block['name']}", atol=0)
    close(data["window_id"], np.full(states, window_id), f"Window id mismatch: {block['name']}", atol=0)
    expected_x = np.column_stack([expected_energy / config["battery"]["capacity_mwh"], context[state_offsets]])
    close(data["X"], expected_x, f"Causal training features mismatch: {block['name']}", atol=0)
    close(data["next_context"], context[state_offsets + 1], f"Next causal context mismatch: {block['name']}", atol=0)
    close(data["weight"], 1.0 / probability[state_offsets], f"Inverse-propensity weights mismatch: {block['name']}", atol=0)
    require(data["next_soc"].shape == (states, 4, 2) and data["reward"].shape == (states, 4, 2), f"Branch shape mismatch: {block['name']}")
    latest = int(data["origin"].max())
    require(latest <= START + 2014 and latest + 1 < len(frame), f"Training transition extends beyond sampled window: {block['name']}")
    require(frame.timestamp.iloc[latest + 1] < pd.Timestamp("2025-07-01", tz=frame.timestamp.iloc[-1].tz), f"Training next context reaches July outcomes: {block['name']}")
    feature_info = json.loads((folder / "features.json").read_text())
    require(feature_info["names"] == ["soc_fraction", *names], f"Feature name contract mismatch: {block['name']}")
    close(feature_info["terminal_aud_mwh"], terminal, f"Training median mark mismatch: {block['name']}")
    require(feature_info["maximum_next_context_timestamp"] == str(frame.timestamp.iloc[latest + 1]), f"Recorded next-context exposure mismatch: {block['name']}")
    require(feature_info["maximum_reward_timestamp"] == str(frame.timestamp.iloc[latest]), f"Recorded reward exposure mismatch: {block['name']}")

    counters["states"] += states
    counters["sampled_origins"] += int(included.sum())
    counters["transitions"] += states * 4
    counters["branch_outcomes"] += states * 4 * 2
    return frame, points, terminal, context, data, sample


def verify_training_queries(config, block, frame, points, terminal, data, window_id, counters):
    folder = OUT / "training" / block["name"]
    solver = read_csv(folder / "planning_solver.csv", exact=True)
    queries = read_csv(folder / "teacher_queries.csv", exact=True)
    require(solver.solve_id.is_unique and np.array_equal(solver.solve_id.to_numpy(), np.arange(len(solver))), f"Teacher solver ids invalid: {block['name']}")
    solver_cert = verify_solver_bank(solver, frame, points, terminal, Battery(**config["battery"]), f"teacher {block['name']}")
    expected_queries = len(data["X"]) * 4
    require(len(queries) == expected_queries, f"Teacher query count mismatch: {block['name']}")
    require(queries.state_id.to_numpy().tolist() == np.repeat(np.arange(len(data["X"])), 4).tolist(), f"Teacher state/expert order mismatch: {block['name']}")
    query_cache, first_ids, used_ids = {}, [], set()
    expert_index = {expert: i for i, expert in enumerate(EXPERTS)}
    battery = Battery(**config["battery"])
    base_points = np.asarray(points)
    start = START
    previous_q = frame.RAISE6SECRRP.iloc[start-1:len(frame)-1].to_numpy()
    for row_i, q in enumerate(queries.itertuples(index=False)):
        state = int(q.state_id)
        expert = str(q.expert)
        ei = expert_index[expert]
        t = int(data["origin"][state])
        energy = float(data["energy"][state])
        require(int(q.decision_index) == t, f"Teacher origin mismatch: {block['name']} state {state}")
        require(float(q.energy_mwh).hex() == q.energy_hex, f"Teacher exact SOC key mismatch: {block['name']} row {row_i}")
        close(q.energy_mwh, energy, f"Teacher SOC mismatch: {block['name']} row {row_i}", atol=0)
        limit = 4.0 if expert in ("joint_nominal", "q_persistence") else 0.0
        variant = "persistence" if expert == "q_persistence" else "original"
        key = (t, str(q.energy_hex), float(limit).hex(), variant)
        hit = key in query_cache
        expected_id = query_cache[key] if hit else int(q.solve_id)
        require(bool(q.cache_hit) == hit and int(q.solve_id) == expected_id, f"Teacher cache hit/identity mismatch: {block['name']} row {row_i}")
        if not hit:
            query_cache[key] = int(q.solve_id)
            first_ids.append(int(q.solve_id))
        used_ids.add(int(q.solve_id))
        sr = solver.iloc[int(q.solve_id)]
        require(int(sr.decision_index) == t and sr.energy_hex == q.energy_hex and sr.variant == variant and float(sr.reserve_limit) == limit, f"Teacher solver key mismatch: {block['name']} row {row_i}")
        offset = t - start
        issue = base_points[offset].copy()
        if variant == "persistence":
            issue[:, 1] = previous_q[offset]
        close(sr[["forecast_p", "forecast_q", "forecast_solar"]].to_numpy(dtype=float), issue[0], f"Teacher issue input mismatch: {block['name']} solve {q.solve_id}")
        base_control = np.asarray([sr[f"control_{j}"] for j in range(6)], dtype=float)
        saved_action = data["controls"][state, ei]
        if expert == "fixed_mark":
            reserve, gain, candidates = fixed_filter_independent(battery, energy, base_control, *issue[0], config["activation_probability"], terminal)
            close(q.chosen_reserve_mw, reserve, f"Teacher fixed-mark reserve mismatch: {block['name']} row {row_i}")
            close(q.predicted_gain_aud, gain, f"Teacher fixed-mark gain mismatch: {block['name']} row {row_i}")
            require(int(q.candidate_count) == candidates, f"Teacher fixed-mark candidate count mismatch: {block['name']} row {row_i}")
            base_control[5] = reserve
        close(saved_action, base_control, f"Saved same-state teacher action mismatch: {block['name']} row {row_i}")
        p, qprice, solar = map(float, frame[["RRP", "RAISE6SECRRP", "solar_mw"]].iloc[t])
        for branch_i, activation in enumerate((0.0, 1.0)):
            expected = execute_joint(battery, energy, base_control, p, qprice, solar, activation)
            independent = independent_step(battery, energy, base_control, p, qprice, solar, activation)
            close(data["next_soc"][state, ei, branch_i], expected["energy_mwh"], f"Teacher branch SOC mismatch: {block['name']} state {state} expert {expert} branch {branch_i}")
            close(data["next_soc"][state, ei, branch_i], independent["energy_mwh"], f"Independent teacher SOC mismatch: {block['name']} state {state} expert {expert} branch {branch_i}")
            shaped = (expected["reward_aud"] - p * min(solar, battery.connection_mw) * DT + terminal * (expected["energy_mwh"] - energy)) / config["reward_scale_aud"]
            close(data["reward"][state, ei, branch_i], shaped, f"Teacher shaped reward mismatch: {block['name']} state {state} expert {expert} branch {branch_i}")
            close(data["reward"][state, ei, branch_i], (independent["reward_aud"] - p * min(solar, battery.connection_mw) * DT + terminal * (independent["energy_mwh"] - energy)) / config["reward_scale_aud"], f"Independent teacher cash/shaping mismatch: {block['name']} state {state} expert {expert} branch {branch_i}")
    if block["missing_persistence_iid"]:
        require(first_ids == list(range(len(first_ids))) and used_ids == set(range(len(first_ids))), f"Teacher solver first-use IDs invalid before generated baselines: {block['name']}")
    else:
        require(first_ids == list(range(len(solver))) and used_ids == set(range(len(solver))), f"Teacher solver ids not contiguous/fully referenced: {block['name']}")
    counters["teacher_queries"] += len(queries)
    counters["teacher_solver_rows"] += len(solver)
    counters["solver_rows"] += solver_cert["rows"]
    counters["max_relative_gap"] = max(counters["max_relative_gap"], solver_cert["max_relative_gap"])
    return query_cache, first_ids, used_ids


def verify_training_baselines(config, block, frame, points, terminal, paths, counters, cache_state):
    folder = OUT / "training" / block["name"]
    table = read_csv(folder / "baseline_scores.csv", exact=True)
    require(len(table) == 16, f"Training baseline score row count mismatch: {block['name']}")
    battery = Battery(**config["battery"])
    solver = read_csv(folder / "planning_solver.csv", exact=True)
    query_cache, first_ids, used = cache_state
    for expert in EXPERTS:
        for case in paths.columns[1:]:
            record = table[(table.expert == expert) & (table.case == case)]
            require(len(record) == 1, f"Training baseline row missing/duplicated: {block['name']} {expert} {case}")
            record = record.iloc[0]
            if expert == "energy_only" and case != "none":
                require(record.execution == "physical_alias" and str(record.source).endswith("energy_only_none_trajectory.csv"), f"Energy-only baseline alias invalid: {block['name']} {case}")
            if expert == "q_persistence" and block["missing_persistence_iid"] and case != "none":
                trajectory = read_csv(folder / f"{expert}_{case}_trajectory.csv", exact=True)
                queries = read_csv(folder / f"{expert}_{case}_queries.csv", exact=True)
                verify_recorded_trajectory(frame, START, trajectory, queries, solver, battery,
                    paths[case].to_numpy(), "persistence", f"{block['name']} {expert} {case}")
                for qr in queries.itertuples(index=False):
                    key = (int(qr.decision_index), str(qr.energy_hex), float(4.).hex(), "persistence")
                    hit = key in query_cache
                    require(bool(qr.cache_hit) == hit, f"Generated baseline cache-hit mismatch: {block['name']} {case}")
                    expected_id = query_cache[key] if hit else int(qr.solve_id)
                    require(int(qr.solve_id) == expected_id, f"Generated baseline cache identity mismatch: {block['name']} {case}")
                    if not hit:
                        query_cache[key] = int(qr.solve_id)
                        first_ids.append(int(qr.solve_id))
                    used.add(int(qr.solve_id))
                    sr = solver.iloc[int(qr.solve_id)]
                    require(int(sr.decision_index) == int(qr.decision_index) and sr.energy_hex == qr.energy_hex and sr.variant == "persistence" and float(sr.reserve_limit) == 4., f"Generated baseline solve key mismatch: {block['name']} {case}")
                require(record.execution == "new_training_baseline" and str(record.source).endswith(f"{expert}_{case}_trajectory.csv"), f"Generated baseline provenance invalid: {block['name']} {case}")
            else:
                source = ROOT / str(record.source)
                require(source.is_file(), f"Training baseline source missing: {record.source}")
                trajectory = read_csv(source, exact=True)
                if expert == "energy_only" and case != "none":
                    canonical = ROOT / block["baseline_dir"] / "energy_only_none_trajectory.csv"
                    require(source == canonical, f"Energy-only alias source mismatch: {block['name']} {case}")
                    canonical_frame = read_csv(canonical, exact=True)
                    require(trajectory.equals(canonical_frame), f"Energy-only physical alias differs from canonical trajectory: {block['name']} {case}")
                _, result = summarize_trajectory(trajectory, terminal, battery)
                require(record.execution == ("physical_alias" if expert == "energy_only" and case != "none" else "existing"), f"Existing baseline execution label mismatch: {block['name']} {expert} {case}")
            _, result = summarize_trajectory(trajectory, terminal, battery)
            compare_summary(record, result, f"{block['name']} {expert} {case}")
    if block["missing_persistence_iid"]:
        require(first_ids == list(range(len(solver))) and used == set(range(len(solver))), f"Generated baseline leaves teacher solver rows unused/untracked: {block['name']}")
    else:
        require(not len(solver) or len(solver) == int(json.loads((folder/"COMPLETE.json").read_text())["unique_solves"]), f"Teacher solver count mismatch: {block['name']}")
    counters["training_baseline_rows"] += len(table)
    complete = json.loads((folder / "COMPLETE.json").read_text())
    with np.load(folder / "dataset.npz") as z:
        states = len(z["X"])
        origins = len(np.unique(z["origin"]))
    require(complete["states"] == states and complete["sampled_origins"] == origins, f"Training completion state counts mismatch: {block['name']}")
    require(complete["teacher_queries"] == states*4 and complete["teacher_transitions"] == states*8 and complete["unique_solves"] == len(solver), f"Training completion transition/solver counts mismatch: {block['name']}")
    require(complete["new_training_baseline_runs"] == (3 if block["missing_persistence_iid"] else 0), f"Generated baseline completion count mismatch: {block['name']}")


def verify_best_constant(config, baseline_tables):
    scores = pd.concat(baseline_tables, ignore_index=True)
    require(set(scores.window.unique()) == {block["name"] for block in config["train_windows"]}, "Training constant includes non-training windows")
    values = scores[scores.case != "none"].groupby(["window", "expert"]).net_value_aud.mean().groupby("expert").mean().reindex(EXPERTS)
    best = EXPERTS[int(np.flatnonzero(values.to_numpy() >= values.max()-1e-9)[0])]
    saved = json.loads((OUT / "best_constant.json").read_text())
    require(saved["selected"] == best and saved["validation_used"] is False, "Training-selected constant or its provenance is wrong")
    close([saved["training_iid_mean_values_aud"][expert] for expert in EXPERTS], values.to_numpy(), "Training constant values mismatch")
    return best, values


def verify_validation(config, best_constant, counters):
    block = config["validation"]
    frame, points, terminal, context, _ = load_block(block)
    battery = Battery(**config["battery"])
    paths = read_csv(ROOT / block["activation_path"])
    require(len(paths) == 2016 and paths.columns.tolist() == ["timestamp", "none", *[f"iid_{s}" for s in config["activation_seeds"]]], "July request case schema mismatch")
    require(np.array_equal(paths.timestamp.astype(str), frame.timestamp.iloc[START:].astype(str)), "July request path timestamps mismatch")
    baseline_table = read_csv(OUT / "validation_baselines.csv", exact=True)
    require(len(baseline_table) == 16, "Validation fixed-expert table must contain four experts by four cases")
    for expert in EXPERTS:
        for case in paths.columns[1:]:
            row = baseline_table[(baseline_table.expert == expert) & (baseline_table.case == case)]
            require(len(row) == 1, f"Missing fixed validation baseline: {expert} {case}")
            row = row.iloc[0]
            source_case = "none" if expert == "energy_only" else case
            expected_source = ROOT / block["baseline_dir"] / f"{expert}_{source_case}_trajectory.csv"
            require(str(expected_source.relative_to(ROOT)) == row.source and expected_source.is_file(), f"Fixed validation baseline provenance mismatch: {expert} {case}")
            source_tr = read_csv(expected_source, exact=True)
            _, result = summarize_trajectory(source_tr, terminal, battery)
            compare_summary(row, result, f"fixed validation {expert} {case}")
    solver_path = OUT / "validation" / "planning_solver.csv"
    solver = read_csv(solver_path, exact=True)
    require(solver.solve_id.is_unique and np.array_equal(solver.solve_id.to_numpy(), np.arange(len(solver))), "Validation solver IDs not unique contiguous")
    solver_cert = verify_solver_bank(solver, frame, points, terminal, battery, "July validation")
    cache, first_ids, used_ids = {}, [], set()
    metrics = read_csv(OUT / "validation_metrics.csv", exact=True)
    expected_runs = {(variant, seed, case) for variant in config["learner_variants"] for seed in config["learner_seeds"] for case in paths.columns[1:]}
    require(len(metrics) == 36 and set(zip(metrics.variant, metrics.seed, metrics.case)) == expected_runs, "Validation metric cell set mismatch")
    for variant in config["learner_variants"]:
        for seed in config["learner_seeds"]:
            model = joblib.load(OUT / "models" / f"{variant}_{seed}.joblib")
            for case in paths.columns[1:]:
                stem = f"{variant}_{seed}_{case}"
                folder = OUT / "validation"
                trajectory = read_csv(folder / f"{stem}_trajectory.csv", exact=True)
                daily = read_csv(folder / f"{stem}_daily.csv", exact=True)
                query = read_csv(folder / f"{stem}_queries.csv", exact=True)
                choices = read_csv(folder / f"{stem}_choices.csv", exact=True)
                activation = paths[case].to_numpy(dtype=float)
                require(len(trajectory) == len(query) == len(choices) == 2016 and len(daily) == 7, f"Validation trajectory lengths invalid: {stem}")
                states = np.column_stack([choices.energy_mwh.to_numpy(dtype=float)/config["battery"]["capacity_mwh"], context])
                model_input = states[:, 1:] if variant == "no_soc" else states
                score_matrix = model.predict(model_input)
                expected_expert = [EXPERTS[greedy_choice(score)] for score in score_matrix]
                sorted_scores = np.sort(score_matrix, axis=1)
                expected_gap = sorted_scores[:, -1] - sorted_scores[:, -2]
                require(choices.expert.tolist() == expected_expert, f"Saved policy choices differ from independently rescored greedy decisions: {stem}")
                close(choices[[f"q_{k}" for k in range(4)]].to_numpy(), score_matrix, f"Saved policy scores mismatch: {stem}", atol=2e-9)
                close(choices.score_gap.to_numpy(), expected_gap, f"Saved score-gap mismatch: {stem}")
                close(choices.decision_index.to_numpy(), START+np.arange(2016), f"Choice decision indices mismatch: {stem}", atol=0)
                require(query.expert.tolist() == expected_expert, f"Query expert choices differ from policy decisions: {stem}")
                close(choices.energy_mwh.to_numpy(), query.energy_mwh.to_numpy(), f"Choice and query SOC mismatch: {stem}", atol=0)
                for j, qr in enumerate(query.itertuples(index=False)):
                    energy = float(qr.energy_mwh)
                    require(energy.hex() == str(qr.energy_hex), f"Validation exact SOC key mismatch: {stem} row {j}")
                    limit = 4.0 if qr.expert in ("joint_nominal", "q_persistence") else 0.0
                    forecast_variant = "persistence" if qr.expert == "q_persistence" else "original"
                    key = (int(qr.decision_index), str(qr.energy_hex), float(limit).hex(), forecast_variant)
                    hit = key in cache
                    expected_id = cache[key] if hit else int(qr.solve_id)
                    require(bool(qr.cache_hit) == hit and int(qr.solve_id) == expected_id, f"Validation planner cache identity mismatch: {stem} row {j}")
                    if not hit:
                        cache[key] = int(qr.solve_id)
                        first_ids.append(int(qr.solve_id))
                    used_ids.add(int(qr.solve_id))
                    sr = solver.iloc[int(qr.solve_id)]
                    require(int(sr.decision_index) == int(qr.decision_index) and sr.energy_hex == qr.energy_hex and sr.variant == forecast_variant and float(sr.reserve_limit) == limit, f"Validation solve key mismatch: {stem} row {j}")
                verify_recorded_trajectory(frame, START, trajectory, query, solver, battery,
                    activation, "persistence" if variant else "original", f"validation {stem}",
                    fixed_filter=True, points=points, terminal=terminal, probability=config["activation_probability"])
                expected_daily, expected_metric = summarize_trajectory(trajectory, terminal, battery)
                close(daily[["cash_aud", "inventory_mark_aud", "passive_solar_aud", "net_value_aud", "incremental_value_aud"]].to_numpy(), expected_daily[["cash_aud", "inventory_mark_aud", "passive_solar_aud", "net_value_aud", "incremental_value_aud"]].to_numpy(), f"Validation daily summary mismatch: {stem}")
                metric = metrics[(metrics.variant == variant) & (metrics.seed == seed) & (metrics.case == case)]
                require(len(metric) == 1, f"Validation metric row missing: {stem}")
                compare_summary(metric.iloc[0], expected_metric, f"validation {stem}")
                require(int(metric.iloc[0].requested_full_intervals) == int(activation.sum()), f"Validation request count mismatch: {stem}")
                require(int(metric.iloc[0].switches) == sum(a != b for a,b in zip(expected_expert[1:],expected_expert[:-1])), f"Validation switching count mismatch: {stem}")
                require(int(metric.iloc[0].new_solves) == int((~query.cache_hit.astype(bool)).sum()), f"Validation new-solve count mismatch: {stem}")
                counters["validation_intervals"] += len(trajectory)
                counters["validation_choices"] += len(choices)
                counters["validation_query_rows"] += len(query)
    require(first_ids == list(range(len(solver))) and used_ids == set(range(len(solver))), "Validation planner solve IDs are not first-use ordered or fully referenced")
    counters["validation_solve_rows"] += len(solver)
    counters["solver_rows"] += solver_cert["rows"]
    counters["max_relative_gap"] = max(counters["max_relative_gap"], solver_cert["max_relative_gap"])
    return metrics, baseline_table


def verify_gate(config, best_constant, metrics, baseline_table, training_constant_values):
    iid = metrics[metrics.case != "none"].groupby(["variant", "seed"]).mean(numeric_only=True)
    baseline = baseline_table[baseline_table.case != "none"].groupby("expert").mean(numeric_only=True).reindex(EXPERTS)
    fqi_value = iid.loc["fqi"].net_value_aud
    paired_myopic = fqi_value - iid.loc["myopic"].net_value_aud
    paired_no_soc = fqi_value - iid.loc["no_soc"].net_value_aud
    criteria = dict(
        median_fqi_exceeds_every_fixed=bool(float(fqi_value.median()) > float(baseline.net_value_aud.max())),
        median_paired_minus_myopic_positive=bool(float(paired_myopic.median()) > 0),
        median_paired_minus_no_soc_positive=bool(float(paired_no_soc.median()) > 0),
        at_least_two_seeds_exceed_train_constant=bool((fqi_value > baseline.loc[best_constant, "net_value_aud"]).sum() >= 2),
        median_daily_cvar_no_worse_than_train_constant=bool(float(iid.loc["fqi"].daily_cvar_loss_75_aud.median()) <= float(baseline.loc[best_constant, "daily_cvar_loss_75_aud"])))
    saved = json.loads((OUT / "decision.json").read_text())
    require(saved["best_training_constant"] == best_constant and saved["criteria"] == criteria and saved["promote"] is all(criteria.values()), "Saved validation promotion decision does not match recomputation")
    require(saved["validation_role"] == "Previously observed July reused for development; not a fresh test" and saved["fresh_test_acquired"] is False, "Validation/fresh-test interpretation mismatch")
    require(saved["fresh_window"] == config["fresh_test"], "Conditional fresh test differs from frozen config")
    complete = json.loads((OUT / "COMPLETE.json").read_text())
    expected_status = "validation_passed_fresh_pending" if all(criteria.values()) else "development_failed_gate_fresh_unacquired"
    require(complete["status"] == expected_status and complete["conditional_test_acquired"] is False, "Completion status does not follow the predeclared gate")
    require(complete["new_validation_runs"] == 36 and complete["new_validation_intervals"] == 36*2016 and complete["new_training_baseline_runs"] == 6 and complete["new_training_baseline_intervals"] == 6*2016, "Validation completion counts mismatch")
    # The August test remains unacquired in this development stage.
    fresh = config["fresh_test"]
    require(not (ROOT / "data/expanded" / fresh["name"] / "market.csv").exists(), "Conditional August test market was acquired")
    return criteria


def main():
    config = json.loads((ROOT / "configs/expert_selector.json").read_text())
    lock = json.loads((OUT / "design_lock.json").read_text())
    eligibility = json.loads((OUT / "eligibility.json").read_text()) if (OUT / "eligibility.json").exists() else {}
    spec, execution_lock = check_sources(config, lock, eligibility)
    require(config["experts"] == EXPERTS and config["discount"] == 1.0 and config["fqi_iterations"] == 24, "Frozen expert/FQI settings differ from verifier contract")
    require(len(config["train_windows"]) == 4 and config["validation"]["name"] == "reserve_validation_2025_07", "Training/validation window roles changed")
    old_timestamps = set()
    for item in lock["processed_exposure"]:
        p = ROOT / item["path"]
        raw = read_csv(p, exact=True)
        if "timestamp" in raw:
            old_timestamps.update(pd.to_datetime(raw.timestamp).astype(str))
    fresh = config["fresh_test"]
    fresh_all = pd.date_range(pd.Timestamp(fresh["start"]) + pd.Timedelta(minutes=5), periods=fresh["days"]*288, freq="5min", tz="Etc/GMT-10")
    fresh_test = fresh_all[-7*288:]
    require(not (set(fresh_all.astype(str)) & old_timestamps), "Conditional fresh test window overlaps a prior processed timestamp")
    require(str(fresh_test[0]) == fresh["test_start"] and str(fresh_test[-1]) == fresh["test_end"], "Conditional fresh test timestamps mismatch frozen config")
    require((OUT / "COMPLETE.json").exists(), "Expert-selector run is not complete")
    completion = json.loads((OUT / "COMPLETE.json").read_text())
    require(completion["conditional_test_acquired"] is False, "Conditional test was acquired before audit/go-no-go")
    lock_time = pd.Timestamp(execution_lock["frozen_at_utc"])
    design_time = pd.Timestamp(lock["frozen_at_utc"])
    require(lock_time >= design_time, "Execution source lock predates design lock")
    counters = dict(states=0, sampled_origins=0, transitions=0, branch_outcomes=0,
        teacher_queries=0, teacher_solver_rows=0, training_baseline_rows=0,
        bellman_fits=0, bellman_targets=0, validation_intervals=0,
        validation_choices=0, validation_query_rows=0, validation_solve_rows=0,
        solver_rows=0,max_relative_gap=0.0)
    block_data, baseline_tables = [], []
    for window_id, block in enumerate(config["train_windows"]):
        verify_cached_forecast(config, block)
        frame, points, terminal, context, data, sample = verify_sampling_and_states(config, block, window_id, counters)
        cache_state = verify_training_queries(config, block, frame, points, terminal, data, window_id, counters)
        paths = read_csv(ROOT / block["activation_path"])
        require(np.array_equal(paths.timestamp.astype(str), frame.timestamp.iloc[START:].astype(str)), f"Training request-path timestamps mismatch: {block['name']}")
        verify_training_baselines(config, block, frame, points, terminal, paths, counters, cache_state)
        baseline_tables.append(read_csv(OUT / "training" / block["name"] / "baseline_scores.csv", exact=True))
        block_data.append(data)
    aggregate_scores = pd.concat(baseline_tables, ignore_index=True)
    recorded_scores = read_csv(OUT / "training_baseline_scores.csv", exact=True)
    require(aggregate_scores.columns.tolist() == recorded_scores.columns.tolist() and len(aggregate_scores) == len(recorded_scores), "Aggregate training baseline schema/row count differs from block records")
    string_columns = aggregate_scores.select_dtypes(include="object").columns
    require(all(aggregate_scores[column].equals(recorded_scores[column]) for column in string_columns), "Aggregate training baseline labels/provenance differ from block records")
    numeric_columns = aggregate_scores.select_dtypes(include=np.number).columns
    aggregate_numeric = aggregate_scores[numeric_columns].to_numpy(dtype=float)
    recorded_numeric = recorded_scores[numeric_columns].to_numpy(dtype=float)
    require(np.array_equal(np.isnan(aggregate_numeric), np.isnan(recorded_numeric)), "Aggregate baseline missing-value masks differ from block records")
    finite = np.isfinite(aggregate_numeric) & np.isfinite(recorded_numeric)
    require(np.all(np.isfinite(aggregate_numeric) == np.isfinite(recorded_numeric)), "Aggregate baseline finite-value masks differ from block records")
    require(np.allclose(aggregate_numeric[finite], recorded_numeric[finite], atol=1e-9, rtol=0), "Aggregate training baseline numeric values differ from block records")
    best_constant, training_constant_values = verify_best_constant(config, baseline_tables)
    verify_fqi(config, block_data, counters)
    verify_cached_forecast(config, config["validation"])
    validation_metrics, validation_baselines = verify_validation(config, best_constant, counters)
    criteria = verify_gate(config, best_constant, validation_metrics, validation_baselines, training_constant_values)
    require(completion["status"] == ("validation_passed_fresh_pending" if all(criteria.values()) else "development_failed_gate_fresh_unacquired"), "Final completion gate status mismatch")
    model_lock = json.loads((OUT / "model_lock.json").read_text())
    model_lock_time = pd.Timestamp(model_lock["frozen_at_utc"])
    decision_time = pd.Timestamp(json.loads((OUT / "decision.json").read_text()).get("decided_at_utc", model_lock["frozen_at_utc"]))
    require(model_lock_time >= lock_time and decision_time >= model_lock_time, "Model or decision lock chronology invalid")
    result = dict(status="passed", train_windows=[block["name"] for block in config["train_windows"]],
        validation_window=config["validation"]["name"], validation_role="observed development validation; not a fresh test",
        best_training_constant=best_constant, promotion_criteria=criteria, conditional_test_acquired=False,
        counters=counters, source_hashes=spec["source_hashes"], config_sha256=sha(ROOT/"configs/expert_selector.json"),
        protocol_sha256=sha(ROOT/"docs/expert_selector_protocol.md"), design_lock_sha256=sha(OUT/"design_lock.json"),
        run_spec_sha256=sha(OUT/"run_spec.json"), execution_lock_sha256=sha(OUT/"execution_lock.json"),
        model_lock_sha256=sha(OUT/"model_lock.json"), verifier_sha256=sha(Path(__file__)))
    (OUT / "verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


def check_sources(config, lock, eligibility):
    require(sha(ROOT / "configs/expert_selector.json") == lock["config_sha256"], "Config differs from design lock")
    require(sha(ROOT / "docs/expert_selector_protocol.md") == lock["protocol_sha256"], "Protocol differs from design lock")
    for item in lock["processed_exposure"]:
        path = ROOT / item["path"]
        require(path.is_file() and sha(path) == item["sha256"], f"Pre-existing processed data changed: {item['path']}")
    require(lock.get("conditional_test_acquired") is False, "Conditional fresh-test signal was acquired under this run lock")
    for item in lock.get("raw_inventory", []):
        path = ROOT / item["file"]
        require(path.is_file() and path.stat().st_size == item["bytes"], f"Pre-existing raw archive changed: {item['file']}")
    if eligibility:
        require(eligibility.get("classified_before_model_fits") is True, "Eligibility record was not frozen before fit")
    spec = json.loads((OUT / "run_spec.json").read_text())
    for relative, expected in spec["source_hashes"].items():
        path = ROOT / relative
        require(path.is_file() and sha(path) == expected, f"Frozen run input/source changed: {relative}")
    execution_lock = json.loads((OUT / "execution_lock.json").read_text())
    require(sha(OUT / "run_spec.json") == execution_lock["spec_sha256"], "Execution source lock mismatch")
    return spec, execution_lock


def array_hash(values):
    array = np.ascontiguousarray(values, dtype=np.float64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def verify_fqi(config, window_data, counters):
    merged_path = OUT / "training_data.npz"
    with np.load(merged_path) as z:
        merged = {key: z[key].copy() for key in z.files}
    expected = {key: np.concatenate([entry[key] for entry in window_data], axis=0) for key in window_data[0]}
    require(set(merged) == set(expected), "Combined FQI training data keys mismatch")
    for key in expected:
        require(np.array_equal(merged[key], expected[key]), f"Combined training array differs from block datasets: {key}")
    model_lock = json.loads((OUT / "model_lock.json").read_text())
    require(model_lock["dataset_sha256"] == sha(merged_path), "Model lock training dataset hash mismatch")
    best_constant_path = OUT / "best_constant.json"
    require(model_lock["best_constant_sha256"] == sha(best_constant_path), "Best-constant file hash mismatch")
    for relative, expected_hash in model_lock["model_hashes"].items():
        require((ROOT / relative).is_file() and sha(ROOT / relative) == expected_hash, f"Model artifact hash mismatch: {relative}")

    n = len(merged["X"])
    context = merged["next_context"]
    next_context = np.broadcast_to(context[:, None, None, :], (n, 4, 2, context.shape[1]))
    next_state = np.concatenate([merged["next_soc"][:, :, :, None] / config["battery"]["capacity_mwh"], next_context], axis=-1).reshape(n*8, -1)
    weight = merged["weight"]
    for seed in config["learner_seeds"]:
        probe_path = OUT / "models" / f"probes_{seed}.npz"
        with np.load(probe_path) as z:
            probe = z["indices"].astype(int)
            saved_probes = {key: z[key].copy() for key in ("fqi", "myopic", "no_soc")}
        require(len(probe) == 64 and np.array_equal(probe, np.linspace(0, n-1, 64, dtype=int)), f"Probe indices mismatch for seed {seed}")
        first_full_model = None
        for variant, drop_soc in (("fqi", False), ("no_soc", True)):
            x = merged["X"][:, 1:] if drop_soc else merged["X"]
            future_x = next_state[:, 1:] if drop_soc else next_state
            trace_path = OUT / "models" / f"{variant}_{seed}_trace.csv"
            trace = read_csv(trace_path, exact=True)
            require(len(trace) == config["fqi_iterations"] and trace.iteration.tolist() == list(range(1, config["fqi_iterations"]+1)), f"FQI trace iteration count/order mismatch: {variant} seed {seed}")
            model = None
            for iteration in range(config["fqi_iterations"]):
                if model is None:
                    next_max = np.zeros((n, 4, 2), dtype=float)
                else:
                    next_max = model.predict(future_x).max(axis=1).reshape(n, 4, 2)
                target = (1-config["activation_probability"]) * (merged["reward"][:, :, 0] + next_max[:, :, 0]) + config["activation_probability"] * (merged["reward"][:, :, 1] + next_max[:, :, 1])
                model = ExtraTreesRegressor(**config["forest"], random_state=seed)
                model.fit(x, target, sample_weight=weight)
                prediction = model.predict(x)
                row = trace.iloc[iteration]
                require(row.targets_sha256 == array_hash(target), f"Bellman target digest mismatch: {variant} seed {seed} iteration {iteration+1}")
                require(row.next_max_sha256 == array_hash(next_max), f"Bellman continuation digest mismatch: {variant} seed {seed} iteration {iteration+1}")
                require(row.prediction_sha256 == array_hash(prediction), f"Bellman fitted prediction digest mismatch: {variant} seed {seed} iteration {iteration+1}")
                close([row.target_min, row.target_max, row.prediction_min, row.prediction_max], [target.min(), target.max(), prediction.min(), prediction.max()], f"Bellman trace numeric range mismatch: {variant} seed {seed} iteration {iteration+1}", atol=2e-9)
                mse = float(np.average(np.square(prediction-target).mean(axis=1), weights=weight))
                close(row.weighted_fit_mse, mse, f"Bellman weighted MSE mismatch: {variant} seed {seed} iteration {iteration+1}", atol=2e-10)
                if iteration == 0 and variant == "fqi":
                    first_full_model = model
            artifact = joblib.load(OUT / "models" / f"{variant}_{seed}.joblib")
            close(artifact.predict(x[probe]), model.predict(x[probe]), f"Retrained final model differs from artifact: {variant} seed {seed}", atol=1e-10)
            probe_key = variant if variant == "fqi" else "no_soc"
            close(saved_probes[probe_key], model.predict(x[probe]), f"Saved probe predictions mismatch: {variant} seed {seed}", atol=1e-10)
            counters["bellman_fits"] += config["fqi_iterations"]
            counters["bellman_targets"] += config["fqi_iterations"] * n
        myopic = joblib.load(OUT / "models" / f"myopic_{seed}.joblib")
        first_trace = read_csv(OUT / "models" / f"fqi_{seed}_trace.csv", exact=True).iloc[0]
        close(myopic.predict(merged["X"][probe]), first_full_model.predict(merged["X"][probe]), f"Myopic model is not the exact first FQI update: seed {seed}", atol=1e-10)
        # Confirm the shared first update has the Q0=0 branch expectation.
        target0 = (1-config["activation_probability"])*merged["reward"][:, :, 0] + config["activation_probability"]*merged["reward"][:, :, 1]
        require(first_trace.targets_sha256 == array_hash(target0), f"First FQI update target mismatch: seed {seed}")
        with np.load(probe_path) as z:
            close(z["myopic"], myopic.predict(merged["X"][probe]), f"Myopic probe mismatch: seed {seed}", atol=1e-10)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        raise
