"""Independent audit of the fixed-policy training-tail diagnostic.

Checks frozen sources, the original stratified training grid, all first-action
branches, every memoized suffix node, exact planner-cache first uses, and every
per-state ranking.  This is a within-project reconstruction, not external
replication.  It never fits or promotes a learner and never opens August.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sys
import traceback

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import verify_expert_selector as upstream  # noqa: E402
from expert_selector_core import EXPERTS, observations  # noqa: E402
from policy_tail_core import winner_set  # noqa: E402
from run_expert_selector import load_block  # noqa: E402
from solar_bidding.model import Battery  # noqa: E402
from training_tail_core import origin_table, summarize_origins, weighted_mean  # noqa: E402

OUT = ROOT / "reports/training_tail"
REF = ROOT / "reports/expert_selector"
ADV = ROOT / "reports/advantage_selector"
START = 6048
PI = 1 / 96
MAX_OFFSET = 1992
TOL = 1e-6
ABS_TOL = 8e-7
REL_TOL = 1e-9


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def close(a, b, message, atol=ABS_TOL, rtol=REL_TOL):
    if not np.allclose(
        np.asarray(a, float),
        np.asarray(b, float),
        atol=atol,
        rtol=rtol,
        equal_nan=False,
    ):
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def independent_cash(b, energy, action, market, activation):
    """Reconstruct delivery, cash and wear without calling the simulator."""
    c, d, f, _, _, reserve = map(float, action)
    c = 0.0 if abs(c) < 1e-7 else c
    d = 0.0 if abs(d) < 1e-7 else d
    reserve = 0.0 if abs(reserve) < 1e-7 else reserve
    f = float(np.clip(f, 0, 1))
    nominal = energy + b.eta_charge * c / 12 - d / (12 * b.eta_discharge)
    curtailed = max(
        float(market.solar_mw) * f,
        float(market.solar_mw) + d - c + reserve - b.connection_mw,
        0.0,
    )
    base = float(market.solar_mw) - curtailed + d - c
    activation_mwh = reserve * float(activation) / 12
    endpoint = float(np.clip(nominal - activation_mwh / b.eta_discharge, 0, b.capacity_mwh))
    base_cash = float(market.RRP) * base / 12
    activation_cash = float(market.RRP) * activation_mwh
    capacity_cash = float(market.RAISE6SECRRP) * reserve / 12
    degradation = b.degradation_aud_mwh * ((c + d) / 12 + activation_mwh)
    reward = base_cash + activation_cash + capacity_cash - degradation
    return dict(
        nominal=nominal,
        endpoint=endpoint,
        curtailed=curtailed,
        base=base,
        activation_mwh=activation_mwh,
        base_cash=base_cash,
        activation_cash=activation_cash,
        capacity_cash=capacity_cash,
        degradation=degradation,
        reward=reward,
    )


def check_sources(config):
    spec = json.loads((OUT / "spec.json").read_text())
    lock = json.loads((OUT / "execution_lock.json").read_text())
    require(digest(OUT / "spec.json") == lock["spec_sha256"], "Execution-lock digest mismatch")
    for rel, expected in spec["sources"].items():
        path = ROOT / rel
        require(path.is_file(), f"Frozen source missing: {rel}")
        require(digest(path) == expected, f"Frozen source changed: {rel}")
    require("training" in spec["scope"].lower(), "Scope does not name training weeks")
    require("no fitting" in spec["scope"].lower(), "Scope does not exclude fitting")
    require("august" in spec["scope"].lower(), "Scope does not preserve August")
    require(spec["horizon"] == 24 and spec["prefix"] == 12, "Horizon lock changed")
    require(spec["request_path"] == 1701, "Request-path lock changed")
    require(spec["current_branch_probability"] == PI, "Activation probability changed")
    require(spec["max_offset"] == MAX_OFFSET, "Eligibility offset changed")
    require(tuple(spec["experts"]) == tuple(EXPERTS), "Expert library changed")
    require(spec["tie_tolerance_aud"] == TOL, "Tie tolerance changed")
    require(spec["material_shortfall_aud"] == 1.0, "Material threshold changed")
    require("not visited" in spec["source_sampling"], "State-population scope changed")
    require("conditioned" in spec["future_requests"], "Future-path scope changed")
    for report_path in (REF / "verification.json", ADV / "verification.json"):
        report = json.loads(report_path.read_text())
        require(report["status"] == "passed", f"Prerequisite audit not passed: {report_path}")
    complete = json.loads((OUT / "COMPLETE.json").read_text())
    require(complete["status"] == "complete", "Producer completion status mismatch")
    require(complete["August_accessed"] is False, "August was accessed")
    require(complete["learner_fit"] is False, "A learner was fitted")
    require(tuple(complete["weeks"]) == tuple(b["name"] for b in config["train_windows"]),
            "Completed week list mismatch")
    return spec, complete


def check_eligibility(config):
    """Reconstruct the included origins and the exact nine-SOC design grid."""
    weeks = {}
    origins_total = states_total = rare_total = energy_spike_total = reserve_high_total = 0
    for window_id, block in enumerate(config["train_windows"]):
        name = block["name"]
        source = REF / "training" / name
        frame, points, previous_q, terminal, paths, context, _ = load_block(block)
        sample = read_csv(source / "sampling.csv")
        with np.load(source / "dataset.npz") as z:
            origin = z["origin"].copy()
            energy = z["energy"].copy()
            controls = z["controls"].copy()
            weights = z["weight"].copy()
            features = z["X"].copy()
        actual = frame.iloc[START : START + 2015]
        rare = (np.abs(actual.RRP.to_numpy()) >= config["rare_absolute_energy_price"]) | (
            actual.RAISE6SECRRP.to_numpy() >= config["rare_reserve_price"]
        )
        probability = np.where(rare, 1.0, config["origin_probability"])
        draws = np.random.default_rng(
            np.random.SeedSequence([config["sampling_seed"], window_id])
        ).uniform(size=2015)
        included = draws < probability
        require(len(sample) == 2015, f"Sampling length mismatch: {name}")
        close(sample.offset, np.arange(2015), f"Sampling offsets mismatch: {name}", atol=0, rtol=0)
        close(
            sample.decision_index,
            START + np.arange(2015),
            f"Sampling indices mismatch: {name}",
            atol=0,
            rtol=0,
        )
        require(np.array_equal(sample.rare.to_numpy(bool), rare), f"Rare strata mismatch: {name}")
        close(sample.inclusion_probability, probability, f"Propensities mismatch: {name}", atol=0, rtol=0)
        close(sample.uniform_draw, draws, f"Sampling draws mismatch: {name}", atol=0, rtol=0)
        require(np.array_equal(sample.included.to_numpy(bool), included), f"Inclusion mismatch: {name}")
        eligible_offsets = np.flatnonzero(included & (np.arange(2015) <= MAX_OFFSET))
        eligible_t = START + eligible_offsets
        n = len(eligible_t)
        require(len(origin) == 9 * int(included.sum()), f"Dataset origin count mismatch: {name}")
        require(len(origin) == len(energy) == len(weights) == len(features) == len(controls),
                f"Dataset row count mismatch: {name}")
        require(np.array_equal(origin[: 9 * n], np.repeat(eligible_t, 9)),
                f"Dataset eligible-origin order mismatch: {name}")
        require(np.array_equal(
            origin[9 * n :], np.repeat(START + np.flatnonzero(included)[len(eligible_offsets):], 9)
        ), f"Dataset ineligible-origin suffix mismatch: {name}")
        grid = np.asarray(config["energy_grid_mwh"], float)
        require(np.allclose(energy[: 9 * n].reshape(n, 9), np.tile(grid, (n, 1)), atol=0, rtol=0),
                f"Dataset SOC grid mismatch: {name}")
        expected_weight = np.repeat(1.0 / probability[eligible_offsets], 9)
        close(weights[: 9 * n], expected_weight, f"Dataset inverse weights mismatch: {name}", atol=0, rtol=0)
        expected_x = np.vstack(
            [observations(context[int(t) - START], e)[0] for t, e in zip(origin[: 9 * n], energy[: 9 * n])]
        )
        close(features[: 9 * n], expected_x, f"Dataset observations mismatch: {name}", atol=1e-12, rtol=0)
        require(np.isfinite(controls[: 9 * n]).all(), f"Nonfinite saved controls: {name}")
        states = read_csv(OUT / name / "state_scores.csv")
        candidates = read_csv(OUT / name / "candidates.csv")
        branches = read_csv(OUT / name / "branches.csv")
        require(len(states) == 9 * n, f"State-score row count mismatch: {name}")
        require(len(candidates) == 36 * n, f"Candidate row count mismatch: {name}")
        require(len(branches) == 72 * n, f"Branch row count mismatch: {name}")
        require(states.state_id.tolist() == list(range(9 * n)), f"State IDs not contiguous: {name}")
        require(np.array_equal(states.decision_index.to_numpy(int), origin[: 9 * n]),
                f"State origin mapping mismatch: {name}")
        require(np.allclose(states.energy_mwh, energy[: 9 * n], atol=0, rtol=0),
                f"State SOC mapping mismatch: {name}")
        require(np.array_equal(states.rare.to_numpy(bool), np.repeat(rare[eligible_offsets], 9)),
                f"State rare flag mismatch: {name}")
        week = dict(
            name=name,
            frame=frame,
            points=points,
            terminal=terminal,
            paths=paths,
            origin=origin[: 9 * n],
            energy=energy[: 9 * n],
            controls=controls[: 9 * n],
            weight=weights[: 9 * n],
            features=features[: 9 * n],
            states=states,
            candidates=candidates,
            branches=branches,
        )
        weeks[name] = week
        origins_total += n
        states_total += 9 * n
        rare_total += int(rare[eligible_offsets].sum())
        energy_spike_total += int(
            (np.abs(actual.RRP.to_numpy()) >= 1000)[eligible_offsets].sum()
        )
        reserve_high_total += int(
            (actual.RAISE6SECRRP.to_numpy() >= 100)[eligible_offsets].sum()
        )
    require(origins_total == 769, f"Expected 769 eligible origins, found {origins_total}")
    require(states_total == 6921, f"Expected 6921 states, found {states_total}")
    require(rare_total == 69, f"Expected 69 rare origins, found {rare_total}")
    require(energy_spike_total == 67, f"Expected 67 energy-spike origins, found {energy_spike_total}")
    require(reserve_high_total == 3, f"Expected 3 reserve-high origins, found {reserve_high_total}")
    return weeks, dict(
        eligible_origins=origins_total,
        states=states_total,
        rare_origins=rare_total,
        energy_spike_origins=energy_spike_total,
        reserve_high_origins=reserve_high_total,
        states_per_origin=9,
    )


def check_solver_bank(week, battery):
    name = week["name"]
    source = REF / "training" / name
    solver = read_csv(OUT / name / "solver.csv")
    bank = read_csv(source / "planning_solver.csv")
    require(len(solver) >= len(bank), f"Solver table shorter than input bank: {name}")
    for column in bank.columns:
        if pd.api.types.is_numeric_dtype(bank[column]):
            close(solver.iloc[: len(bank)][column], bank[column], f"Bank prefix changed: {name}/{column}", atol=1e-12, rtol=0)
        else:
            require(
                solver.iloc[: len(bank)][column].astype(str).tolist()
                == bank[column].astype(str).tolist(),
                f"Bank prefix changed: {name}/{column}",
            )
    require(np.array_equal(solver.solve_id.to_numpy(), np.arange(len(solver))),
            f"Solver IDs not consecutive: {name}")
    require((solver.iloc[len(bank) :].source.astype(str) == "new_policy_tail_solver").all(),
            f"New solver provenance mismatch: {name}")
    cert = upstream.verify_solver_bank(
        solver, week["frame"], week["points"], week["terminal"], battery,
        f"training-tail solver bank {name}",
    )
    keys = [
        (int(r.decision_index), float(r.energy_mwh).hex(), float(r.reserve_limit).hex(), str(r.variant))
        for r in solver.itertuples(index=False)
    ]
    require(len(keys) == len(set(keys)), f"Duplicate exact planner key: {name}")
    steps = read_csv(OUT / name / "tail_steps.csv")
    used = set(steps.solver_id.astype(int))
    new_ids = set(solver.loc[len(bank) :, "solve_id"].astype(int))
    require(new_ids <= used, f"Unreferenced new solver record: {name}")
    week["solver"] = solver
    week["bank_rows"] = len(bank)
    week["steps"] = steps
    return cert, len(bank)


def tail_chain(tail_id, step_by_id, frame, paths, battery, solver):
    chain, seen = [], set()
    current = int(tail_id)
    while current >= 0:
        require(current in step_by_id and current not in seen, f"Missing/cyclic suffix link at {current}")
        seen.add(current)
        row = step_by_id[current]
        chain.append(row)
        child = int(row.child_tail_id)
        if child >= 0:
            require(child < current, f"Suffix children must precede parents: {current}->{child}")
        current = child
    for i, row in enumerate(chain):
        t = int(row.decision_index)
        require(int(row.offset) == t - START and str(row.timestamp) == str(frame.timestamp.iloc[t]),
                f"Tail date mapping mismatch at {row.tail_id}")
        require(int(row.horizon_endpoint_index) >= t, f"Tail endpoint precedes origin at {row.tail_id}")
        require(int(row.activation_seed) == 1701, f"Tail request path is not 1701 at {row.tail_id}")
        if i + 1 < len(chain):
            child = chain[i + 1]
            require(
                int(child.decision_index) == t + 1
                and int(child.activation_seed) == int(row.activation_seed)
                and int(child.horizon_endpoint_index) == int(row.horizon_endpoint_index),
                f"Suffix temporal/path link mismatch at {row.tail_id}",
            )
            close(
                child.energy_before_mwh,
                independent_cash(
                    battery,
                    float(row.energy_before_mwh),
                    np.asarray([row.charge_mw, row.discharge_mw, 0.0, 0.0, 0.0, row.enabled_reserve_mw]),
                    frame.iloc[t],
                    float(row.activation_fraction),
                )["endpoint"],
                f"Suffix SOC link mismatch at {row.tail_id}",
            )
        else:
            require(int(row.child_tail_id) == -1, "Suffix chain did not terminate")
    return chain


def check_tail_steps(week, battery):
    name = week["name"]
    steps = week["steps"]
    solver = week["solver"]
    frame, paths = week["frame"], week["paths"]
    require(len(steps) > 0 and steps.tail_id.is_unique, f"Tail IDs empty/duplicated: {name}")
    require(steps.tail_id.astype(int).tolist() == list(range(len(steps))),
            f"Tail IDs not contiguous: {name}")
    step_by_id = {int(r.tail_id): r for r in steps.itertuples(index=False)}
    keys = steps.cache_key.astype(str).tolist()
    require(len(keys) == len(set(keys)), f"Duplicate memoized suffix key: {name}")
    reconstructed = {}
    for tid, row in step_by_id.items():
        t, off, seed = int(row.decision_index), int(row.offset), int(row.activation_seed)
        e = float(row.energy_before_mwh)
        require(row.energy_hex == e.hex(), f"Tail SOC hex mismatch: {name}/{tid}")
        expected_key = "|".join(
            map(str, (t, e.hex(), seed, int(row.horizon_endpoint_index), "joint_nominal", "original"))
        )
        require(row.cache_key == expected_key, f"Tail memo key mismatch: {name}/{tid}")
        require(int(row.solver_id) < len(solver), f"Tail solver ID out of range: {name}/{tid}")
        s = solver.iloc[int(row.solver_id)]
        require(
            int(s.decision_index) == t
            and float(s.energy_mwh).hex() == e.hex()
            and float(s.reserve_limit) == 4.0
            and str(s.variant) == "original",
            f"Tail step lacks exact joint/original solver query: {name}/{tid}",
        )
        alpha = float(paths["iid_1701"].iloc[off])
        close(row.activation_fraction, alpha, f"Tail activation/path mismatch: {name}/{tid}", atol=0, rtol=0)
        market = frame.iloc[t]
        close(
            [row.price, row.reserve_price, row.solar_mw],
            [market.RRP, market.RAISE6SECRRP, market.solar_mw],
            f"Tail market input mismatch: {name}/{tid}",
            atol=0,
            rtol=0,
        )
        control = np.asarray([s[f"control_{j}"] for j in range(6)], float)
        for column, value in (
            ("charge_mw", control[0]),
            ("discharge_mw", control[1]),
            ("enabled_reserve_mw", control[5]),
        ):
            close(getattr(row, column), value, f"Tail control differs from solver: {name}/{tid}/{column}")
        cash = independent_cash(battery, e, control, market, alpha)
        for column, key in (
            ("cash_aud", "reward"),
            ("base_energy_cash_aud", "base_cash"),
            ("activation_energy_cash_aud", "activation_cash"),
            ("capacity_cash_aud", "capacity_cash"),
            ("degradation_aud", "degradation"),
            ("curtailed_mw", "curtailed"),
            ("base_export_mw", "base"),
        ):
            close(getattr(row, column), cash[key], f"Tail cash/physics mismatch: {name}/{tid}/{column}")
        child_id = int(row.child_tail_id)
        if child_id < 0:
            child_cash, endpoint, intervals = 0.0, cash["endpoint"], 0
        else:
            child = step_by_id[child_id]
            child_cash = float(child.tail_cash_to_end_aud)
            endpoint = float(child.endpoint_soc_mwh)
            intervals = int(child.tail_intervals)
        close(row.tail_cash_to_end_aud, cash["reward"] + child_cash,
              f"Tail suffix cash recursion mismatch: {name}/{tid}")
        close(row.endpoint_soc_mwh, endpoint, f"Tail suffix endpoint recursion mismatch: {name}/{tid}")
        require(int(row.tail_intervals) == intervals + 1,
                f"Tail suffix interval recursion mismatch: {name}/{tid}")
        chain = tail_chain(tid, step_by_id, frame, paths, battery, solver)
        prefix = chain[:11]
        prefix_cash = sum(float(x.cash_aud) for x in prefix)
        last = prefix[-1]
        last_s = solver.iloc[int(last.solver_id)]
        last_action = np.asarray([last_s[f"control_{j}"] for j in range(6)], float)
        prefix_soc = independent_cash(
            battery,
            float(last.energy_before_mwh),
            last_action,
            frame.iloc[int(last.decision_index)],
            float(last.activation_fraction),
        )["endpoint"]
        close(row.cash_first11_aud, prefix_cash, f"Tail first-11 cash mismatch: {name}/{tid}")
        close(row.soc_after_first11_mwh, prefix_soc, f"Tail first-11 SOC mismatch: {name}/{tid}")
        reconstructed[tid] = chain
    return step_by_id, reconstructed


def check_cache_events(week):
    name = week["name"]
    branches = week["branches"]
    step_by_id = week["step_by_id"]
    chains = week["chains"]
    solver = week["solver"]
    bank_rows = week["bank_rows"]
    memo_seen = set()
    planner_cache = {}
    for r in solver.iloc[:bank_rows].itertuples(index=False):
        key = (int(r.decision_index), float(r.energy_mwh).hex(), float(r.reserve_limit).hex(), str(r.variant))
        require(key not in planner_cache, f"Duplicate planner-bank key: {name}")
        planner_cache[key] = int(r.solve_id)
    next_id = bank_rows
    first_tail_rows = set()
    require(
        branches.state_id.to_numpy(int).tolist()
        == np.sort(branches.state_id.to_numpy(int)).tolist(),
        f"Branch rows are not in state order: {name}",
    )
    for branch in branches.itertuples(index=False):
        tid = int(branch.tail_id)
        chain = chains[tid]
        root = chain[0]
        rootkey = str(root.cache_key)
        was_memoized = rootkey in memo_seen
        require(bool(branch.tail_cache_hit) == was_memoized,
                f"Suffix-cache hit flag mismatch: {name}/{branch.state_id}/{branch.expert}")
        if not was_memoized:
            for step in chain:
                cachekey = str(step.cache_key)
                if cachekey in memo_seen:
                    break
                if int(step.tail_id) in first_tail_rows:
                    raise AssertionError(f"Tail result created twice: {name}/{step.tail_id}")
                first_tail_rows.add(int(step.tail_id))
                childkey = None
                if int(step.child_tail_id) >= 0:
                    childkey = str(step_by_id[int(step.child_tail_id)].cache_key)
                expect_child_hit = bool(childkey in memo_seen) if childkey is not None else False
                require(bool(step.child_suffix_cache_hit) == expect_child_hit,
                        f"Child suffix-cache hit mismatch: {name}/{step.tail_id}")
                planner_key = (
                    int(step.decision_index),
                    float(step.energy_before_mwh).hex(),
                    float(4.0).hex(),
                    "original",
                )
                exists = planner_key in planner_cache
                expected_solver = planner_cache[planner_key] if exists else next_id
                require(int(step.solver_id) == expected_solver,
                        f"Planner first-use sequence mismatch: {name}/{step.tail_id}")
                require(bool(step.solver_cache_hit) == exists,
                        f"Planner exact-key hit flag mismatch: {name}/{step.tail_id}")
                source = (
                    "frozen_v5_solver_bank"
                    if expected_solver < bank_rows
                    else "new_tail_solver_cache"
                    if exists
                    else "new_policy_tail_solver"
                )
                require(str(step.solver_cache_source) == source,
                        f"Planner cache-source mismatch: {name}/{step.tail_id}")
                if exists:
                    require(planner_cache[planner_key] == int(step.solver_id),
                            f"Cached solver identity changed: {name}/{step.tail_id}")
                else:
                    planner_cache[planner_key] = next_id
                    next_id += 1
            memo_seen.update(str(x.cache_key) for x in chain)
    require(first_tail_rows == set(step_by_id),
            f"Some unique suffix rows were never first-created: {name}")
    require(next_id == len(solver), f"New solver rows missing/extra: {name}")
    root_hits = int(branches.tail_cache_hit.sum())
    child_hits = sum(bool(row.child_suffix_cache_hit) for row in step_by_id.values())
    return dict(
        unique_suffixes=len(memo_seen),
        branch_root_memo_hits=root_hits,
        recursive_child_memo_hits=child_hits,
        total_memo_hits=root_hits + child_hits,
        planner_cache_keys=len(planner_cache),
        new_solver_first_uses=next_id - bank_rows,
    )


def check_branch_scores(week, battery):
    name = week["name"]
    candidates = week["candidates"]
    branches = week["branches"]
    step_by_id = week["step_by_id"]
    chains = week["chains"]
    frame = week["frame"]
    terminal = week["terminal"]
    origin = week["origin"]
    energy = week["energy"]
    controls = week["controls"]
    cand_map = {(int(r.state_id), str(r.expert)): r for r in candidates.itertuples(index=False)}
    branch_map = {
        (int(r.state_id), str(r.expert), float(r.activation)): r
        for r in branches.itertuples(index=False)
    }
    require(set(cand_map) == {(i, e) for i in range(len(origin)) for e in EXPERTS},
            f"Candidate identity set mismatch: {name}")
    require(set(branch_map) == {(i, e, a) for i in range(len(origin)) for e in EXPERTS for a in (0.0, 1.0)},
            f"Branch identity set mismatch: {name}")
    for idx in range(len(origin)):
        t = int(origin[idx])
        e0 = float(energy[idx])
        market = frame.iloc[t]
        scores = []
        for expert in EXPERTS:
            action = controls[idx, EXPERTS.index(expert)]
            branch_values = {}
            for alpha in (0.0, 1.0):
                row = branch_map[(idx, expert, alpha)]
                first = independent_cash(battery, e0, action, market, alpha)
                close(row.activation, alpha, f"Branch activation mismatch: {name}/{idx}/{expert}")
                close(row.first_cash_aud, first["reward"], f"First cash mismatch: {name}/{idx}/{expert}")
                close(row.first_next_soc_mwh, first["endpoint"], f"First SOC mismatch: {name}/{idx}/{expert}")
                tid = int(row.tail_id)
                chain = chains[tid]
                require(
                    int(chain[0].decision_index) == t + 1
                    and int(chain[-1].decision_index) == t + 23
                    and int(chain[0].activation_seed) == 1701,
                    f"Tail chain dates/path mismatch: {name}/{idx}/{expert}",
                )
                tail_cash = sum(float(x.cash_aud) for x in chain)
                endpoint = float(step_by_id[tid].endpoint_soc_mwh)
                prefix = chain[:11]
                prefix_cash = sum(float(x.cash_aud) for x in prefix)
                prefix_end = float(step_by_id[tid].soc_after_first11_mwh)
                m1 = first["reward"] + terminal * (first["endpoint"] - e0)
                q24 = first["reward"] + tail_cash + terminal * (endpoint - e0)
                q12 = first["reward"] + prefix_cash + terminal * (prefix_end - e0)
                close(row.M1, m1, f"Branch M1 mismatch: {name}/{idx}/{expert}")
                close(row.Q24, q24, f"Branch Q24 mismatch: {name}/{idx}/{expert}")
                close(row.Q12, q12, f"Branch Q12 mismatch: {name}/{idx}/{expert}")
                branch_values[alpha] = (m1, q24, q12)
            no, call = branch_values[0.0], branch_values[1.0]
            expected = (
                (1 - PI) * np.asarray(no) + PI * np.asarray(call)
            )
            cand = cand_map[(idx, expert)]
            close(cand.M1, expected[0], f"Candidate M1 mismatch: {name}/{idx}/{expert}")
            close(cand.Q24, expected[1], f"Candidate Q24 mismatch: {name}/{idx}/{expert}")
            close(cand.Q12, expected[2], f"Candidate Q12 mismatch: {name}/{idx}/{expert}")
            scores.append(expected)
        week.setdefault("expected_scores", {})[idx] = np.asarray(scores)
    return True


def check_rankings(week):
    name = week["name"]
    states = week["states"]
    candidates = week["candidates"]
    features = week["features"]
    controls = week["controls"]
    config = week["config"]
    predictions = {}
    for seed in config["learner_seeds"]:
        for kind, path in (
            ("fqi", REF / "models" / f"fqi_{seed}.joblib"),
            ("adv", ADV / "models" / f"adv_fqi_{seed}.joblib"),
        ):
            predictions[(kind, seed)] = joblib.load(path).predict(features).argmax(axis=1)
    cand_map = {(int(r.state_id), str(r.expert)): r for r in candidates.itertuples(index=False)}
    for row in states.itertuples(index=False):
        idx = int(row.state_id)
        cand = [cand_map[(idx, e)] for e in EXPERTS]
        m = np.asarray([float(x.M1) for x in cand])
        q24 = np.asarray([float(x.Q24) for x in cand])
        q12 = np.asarray([float(x.Q12) for x in cand])
        marks = winner_set(m)
        tails = winner_set(q24)
        prefix = winner_set(q12)
        mark_disjoint = not bool(set(marks) & set(tails))
        prefix_disjoint = not bool(set(prefix) & set(tails))
        shortfall = float(q24.max() - max(float(q24[i]) for i in marks))
        correction = q24 - m
        require(bool(row.disjoint) == mark_disjoint, f"Disjoint flag mismatch: {name}/{idx}")
        require(bool(row.material) == bool(shortfall > 1.0), f"Material flag mismatch: {name}/{idx}")
        require(bool(row.prefix_disjoint) == prefix_disjoint, f"Prefix-disjoint flag mismatch: {name}/{idx}")
        close(row.shortfall_aud, shortfall, f"Shortfall mismatch: {name}/{idx}")
        close(row.joint_gap_aud, float(q24.max() - q24[1]), f"Joint-gap mismatch: {name}/{idx}")
        close(row.correction_span_aud, float(np.ptp(correction)), f"Correction-span mismatch: {name}/{idx}")
        require(str(row.mark_winners) == ";".join(EXPERTS[i] for i in marks),
                f"Mark winner set mismatch: {name}/{idx}")
        require(str(row.tail_winners) == ";".join(EXPERTS[i] for i in tails),
                f"Tail winner set mismatch: {name}/{idx}")
        physical = controls[idx][:, [0, 1, 2, 5]]
        distinct = any(not np.allclose(physical[0], a, atol=1e-7, rtol=0) for a in physical[1:])
        require(bool(row.distinct_controls) == distinct, f"Distinct-control flag mismatch: {name}/{idx}")
        for (kind, seed), choice in predictions.items():
            gap = float(q24.max() - q24[int(choice[idx])])
            close(getattr(row, f"{kind}_{seed}_gap_aud"), gap,
                  f"Learner in-sample gap mismatch: {name}/{idx}/{kind}/{seed}")
    return dict(fqi_gap_columns=sum(1 for c in states.columns if c.startswith("fqi_")),
                adv_gap_columns=sum(1 for c in states.columns if c.startswith("adv_")))


def check_aggregates(weeks):
    states = pd.concat(
        [w["states"].assign(week=name) for name, w in weeks.items()], ignore_index=True
    )
    origins = origin_table(states)
    presence = summarize_origins(origins).set_index("property")
    by_week = []
    for name, week in weeks.items():
        part = states[states.week == name]
        origin_part = origins[origins.week == name]
        by_week.append(
            dict(
                week=name,
                origins=int(len(origin_part)),
                states=int(len(part)),
                rare_origins=int(origin_part.rare.sum()),
                energy_spike_origins=int(origin_part.energy_spike.sum()),
                material_origins=int(origin_part.any_material.sum()),
                disjoint_origins=int(origin_part.any_disjoint.sum()),
                material_states=int(part.material.sum()),
                raw_mean_shortfall_aud=float(part.shortfall_aud.mean()),
                weighted_mean_shortfall_aud=weighted_mean(part.shortfall_aud, part.weight),
            )
        )
    summary = dict(
        states=len(states),
        origins=int(len(origins)),
        week_count=len(weeks),
        rare_origins=int(origins.rare.sum()),
        energy_spike_origins=int(origins.energy_spike.sum()),
        material_origins=int(origins.any_material.sum()),
        material_origin_fraction_raw=float(presence.loc["any_material", "origin_fraction"]),
        material_origin_fraction_weighted=float(presence.loc["any_material", "weighted_fraction"]),
        material_state_occurrences=int(states.material.sum()),
        disjoint_origins=int(origins.any_disjoint.sum()),
        disjoint_origin_fraction_raw=float(presence.loc["any_disjoint", "origin_fraction"]),
        disjoint_origin_fraction_weighted=float(presence.loc["any_disjoint", "weighted_fraction"]),
        disjoint_state_occurrences=int(states.disjoint.sum()),
        raw_mean_shortfall_aud=float(states.shortfall_aud.mean()),
        weighted_mean_shortfall_aud=weighted_mean(states.shortfall_aud, states.weight),
        raw_median_shortfall_aud=float(states.shortfall_aud.median()),
        max_shortfall_aud=float(states.shortfall_aud.max()),
        raw_mean_correction_span_aud=float(states.correction_span_aud.mean()),
        weighted_mean_correction_span_aud=weighted_mean(states.correction_span_aud, states.weight),
        nonflat_correction_states=int((states.correction_span_aud > TOL).sum()),
        by_week=by_week,
    )
    return summary, origins


def main():
    run_spec = json.loads((REF / "run_spec.json").read_text())
    config = run_spec["config"]
    spec, complete = check_sources(config)
    weeks, eligibility = check_eligibility(config)
    battery = Battery(**config["battery"])
    solver_certs = {}
    cache_counts = {}
    for name, week in weeks.items():
        week["config"] = config
        solver_certs[name], bank_rows = check_solver_bank(week, battery)
        step_by_id, chains = check_tail_steps(week, battery)
        week["step_by_id"] = step_by_id
        week["chains"] = chains
        cache_counts[name] = check_cache_events(week)
        check_branch_scores(week, battery)
        check_rankings(week)
        week_complete = json.loads((OUT / name / "COMPLETE.json").read_text())
        require(int(week_complete["states"]) == len(week["states"]), f"Completion state count mismatch: {name}")
        require(int(week_complete["branches"]) == len(week["branches"]), f"Completion branch count mismatch: {name}")
        require(int(week_complete["tail_steps"]) == len(week["steps"]), f"Completion tail count mismatch: {name}")
        require(int(week_complete["suffix_hits"]) == cache_counts[name]["total_memo_hits"],
                f"Completion memo-hit count mismatch: {name}")
        require(int(week_complete["original_solver_rows"]) == bank_rows,
                f"Completion bank count mismatch: {name}")
        require(int(week_complete["solver_rows"]) == len(week["solver"]),
                f"Completion solver count mismatch: {name}")
    summary, origins = check_aggregates(weeks)
    strata_path = OUT / "analysis" / "strata_summary.csv"
    if strata_path.exists():
        saved_strata = read_csv(strata_path).set_index("stratum")
        states_all = pd.concat(
            [w["states"].assign(week=name) for name, w in weeks.items()], ignore_index=True
        )
        states_all["low_soc"] = states_all.energy_mwh <= 1.0
        states_all["high_soc"] = states_all.energy_mwh >= 19.0
        expected_strata = {
            "all_origins": states_all,
            "rare_price_origin": states_all[states_all.rare],
            "nonrare_price_origin": states_all[~states_all.rare],
            "energy_spike_origin": states_all[states_all.energy_spike],
            "low_soc_le_1_mwh": states_all[states_all.low_soc],
            "high_soc_ge_19_mwh": states_all[states_all.high_soc],
            "distinct_first_controls": states_all[states_all.distinct_controls],
        }
        for name, state_part in expected_strata.items():
            row = saved_strata.loc[name]
            origin_part = origins.merge(
                state_part[["week", "decision_index"]].drop_duplicates(),
                on=["week", "decision_index"],
                how="inner",
            )
            require(int(row["origins"]) == len(origin_part),
                    f"Analysis stratum origin count mismatch: {name}")
            require(int(row["state_occurrences"]) == len(state_part),
                    f"Analysis stratum state count mismatch: {name}")
            if len(origin_part):
                expected_frac = float(
                    origin_part.loc[origin_part.any_material, "weight"].sum()
                    / origin_part.weight.sum()
                )
                close(
                    row["weighted_material_origin_fraction"],
                    expected_frac,
                    f"Analysis stratum origin-material fraction mismatch: {name}",
                )
            expected_state_frac = weighted_mean(
                state_part.material.astype(float), state_part.weight
            )
            close(
                row["state_material_fraction_weighted"],
                expected_state_frac,
                f"Analysis stratum state-material fraction mismatch: {name}",
            )
            close(
                row["weighted_mean_shortfall_aud"],
                weighted_mean(state_part.shortfall_aud, state_part.weight),
                f"Analysis stratum shortfall mismatch: {name}",
            )
    summary_path = OUT / "analysis" / "summary.json"
    if summary_path.exists():
        saved = json.loads(summary_path.read_text())
        for key in (
            "states", "origins", "week_count", "rare_origins", "energy_spike_origins",
            "material_origins", "material_state_occurrences", "disjoint_origins",
            "disjoint_state_occurrences", "raw_mean_shortfall_aud",
            "weighted_mean_shortfall_aud", "raw_mean_correction_span_aud",
            "weighted_mean_correction_span_aud",
        ):
            close(saved[key], summary[key], f"Analysis summary mismatch: {key}", atol=1e-9, rtol=1e-12)
        require(saved["material_origin_fraction_raw"] == summary["material_origin_fraction_raw"],
                "Analysis raw material-origin fraction mismatch")
        close(saved["material_origin_fraction_weighted"], summary["material_origin_fraction_weighted"],
              "Analysis weighted material-origin fraction mismatch")
        require(saved["disjoint_origins"] == summary["disjoint_origins"],
                "Analysis disjoint-origin count mismatch")
        close(saved["disjoint_origin_fraction_weighted"], summary["disjoint_origin_fraction_weighted"],
              "Analysis weighted disjoint fraction mismatch")
    total_steps = sum(len(w["steps"]) for w in weeks.values())
    total_solver = sum(len(w["solver"]) for w in weeks.values())
    total_bank = sum(w["bank_rows"] for w in weeks.values())
    require(summary["states"] == 6921 and summary["origins"] == 769,
            "Audited population count mismatch")
    report = dict(
        status="passed",
        verifier_sha256=digest(__file__),
        checks=[
            "frozen_sources_and_upstream_audit_scope",
            "original_stratified_origin_sample_and_nine_soc_grid",
            "complete_solver_certificates_and_bank_prefix",
            "exact_planner_cache_first_use_sequences",
            "all_branch_cash_physics_and_suffix_recursion",
            "candidate_expectation_and_marked_Q24_Q12",
            "winner_sets_rank_gaps_and_in_sample_learner_gaps",
            "origin_inverse_probability_weighted_aggregates",
        ],
        eligibility=eligibility,
        counts=dict(
            states=summary["states"],
            origins=summary["origins"],
            weeks=summary["week_count"],
            candidate_rows=sum(len(w["candidates"]) for w in weeks.values()),
            branch_rows=sum(len(w["branches"]) for w in weeks.values()),
            suffix_nodes=total_steps,
            solver_rows=total_solver,
            original_solver_prefix_rows=total_bank,
            new_tail_solver_rows=total_solver - total_bank,
        ),
        solver_certificates=solver_certs,
        cache_accounting=cache_counts,
        key_results=summary,
        source_hashes_verified=len(spec["sources"]),
        limitations=[
            "reused training-grid origins, not states visited by any policy",
            "nine fixed SOC values per origin are not nine independent events",
            "future requests follow saved IID path 1701, not its distribution",
            "fixed joint_nominal continuation is not an optimal Q or upper bound",
            "learner gaps are in-sample at the training states used to fit the models",
            "no August data, learner fitting, promotion, or statistical market inference",
        ],
    )
    report["numerical_output_sha256"] = {
        str(path.relative_to(OUT)): digest(path)
        for path in sorted(OUT.rglob("*"))
        if path.is_file() and path.name not in {"verification.json", "audit.log", "audit_failure_01.log"}
        and path.suffix in {".csv", ".json"}
        and "analysis" not in path.parts
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "audit.log").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        failure = OUT / "audit_failure_01.log"
        if OUT.exists() and not failure.exists():
            failure.write_text(traceback.format_exc())
        raise
