"""Frozen post-hoc expert opportunity diagnostic on the observed July week."""
from pathlib import Path
import hashlib
import json
import time
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

from expert_selector_core import EXPERTS, observations, expert_action, shaped_reward, greedy_choice
from run_expert_selector import load_block
from reserve_validation_core import Planner
from solar_bidding.fcas import execute_joint
from solar_bidding.model import Battery
from expert_opportunity_core import (
    deterministic_sample_offsets, first_representative_groups, pairwise_equivalence,
    branch_expected, shaped_marked_value, branch_continued_score, chosen_gap,
    top_gap_concentration, summarize_strata, PHYSICAL_TOLERANCE,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_opportunity"
REF = ROOT / "reports/expert_selector"
ADV = ROOT / "reports/advantage_selector"
START = 6048
SCALE = 100.0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def configured_sources(c, validation):
    market_path = ROOT / validation["market"]
    forecast_path = ROOT / validation["forecast"]
    activation_path = ROOT / validation["activation_path"]
    sources = [
        Path(__file__), ROOT / "scripts/expert_opportunity_core.py",
        ROOT / "docs/expert_opportunity_protocol.md", ROOT / "GPT_Notes/v5.md",
        ROOT / "configs/expert_selector.json", ROOT / "configs/advantage_selector.json",
        ROOT / "scripts/expert_selector_core.py", ROOT / "scripts/advantage_selector_core.py",
        ROOT / "scripts/run_expert_selector.py", ROOT / "scripts/run_advantage_selector.py",
        ROOT / "scripts/reserve_validation_core.py", ROOT / "scripts/inventory_value_core.py",
        ROOT / "scripts/run_confirmatory.py", ROOT / "scripts/verify_expert_selector.py",
        ROOT / "scripts/verify_advantage_selector.py", REF / "COMPLETE.json",
        REF / "run_spec.json", REF / "verification.json", REF / "model_lock.json",
        REF / "validation/planning_solver.csv", REF / "training_data.npz",
        REF / "best_constant.json", ADV / "COMPLETE.json", ADV / "run_spec.json",
        ADV / "verification.json", ADV / "model_lock.json",
        market_path, forecast_path, activation_path,
    ]
    sources.extend(sorted((ROOT / "src/solar_bidding").glob("*.py")))
    for seed in c["learner_seeds"]:
        sources.extend([REF / "models" / f"fqi_{seed}.joblib",
                        ADV / "models" / f"adv_fqi_{seed}.joblib"])
        for activation_seed in c["activation_seeds"]:
            stem = f"fqi_{seed}_iid_{activation_seed}"
            sources.extend([REF / "validation" / f"{stem}_trajectory.csv",
                            REF / "validation" / f"{stem}_choices.csv",
                            REF / "validation" / f"{stem}_queries.csv"])
    baseline_dir = ROOT / validation["baseline_dir"]
    for method in EXPERTS:
        for activation_seed in c["activation_seeds"]:
            filename = "energy_only_none_trajectory.csv" if method == "energy_only" else \
                f"{method}_iid_{activation_seed}_trajectory.csv"
            sources.append(baseline_dir / filename)
    return sorted(set(sources))


def freeze_spec(c, validation):
    sources = configured_sources(c, validation)
    missing = [str(p) for p in sources if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen diagnostic inputs: " + ", ".join(missing))
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    spec = dict(
        scope="Post-outcome diagnostic only; no fitting, selection, promotion, or August data",
        frozen_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        protocol="docs/expert_opportunity_protocol.md",
        validation_window=validation["name"],
        states=("Saved July FQI rollouts: seeds 42,43,44 x activation paths 1701,1702,1703"),
        sampling_rule=dict(stop_exclusive=2015, stride=12, rare_abs_energy_price_aud=1000.0,
                           rare_reserve_price_aud=100.0,
                           rare_rule="abs(current RRP)>=1000 OR current RAISE6SECRRP>=100",
                           activation_paths=list(c["activation_seeds"]),
                           trajectory_seeds=list(c["learner_seeds"]),
                           deduplicate_state_records=False, reuse_exact_solver_cache=True,
                           sample_weight=1.0, inverse_probability_weighting=False),
        experts=list(EXPERTS), physical_equality_tolerance=PHYSICAL_TOLERANCE,
        activation_probability=c["activation_probability"],
        terminal_mark_source="median July RRP in the first 4032 rows",
        continuation="Same-seed saved FQI/advantage model; one extra backup, approximate 25-step sensitivity",
        replay="Three request-revealing greedy hindsight replays, one per saved IID activation path",
        source_hashes=hashes,
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         pandas=pd.__version__, scikit_learn=sklearn.__version__),
    )
    write_json(OUT / "spec.json", spec)
    write_json(OUT / "execution_lock.json", dict(
        frozen_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        spec_sha256=digest(OUT / "spec.json")))
    return spec


def load_frozen_solver_bank(path, planner):
    bank = pd.read_csv(path, float_precision="round_trip")
    if not np.array_equal(bank.solve_id.to_numpy(), np.arange(len(bank))):
        raise ValueError("Frozen planner solve IDs are not consecutive")
    planner.rows = bank.to_dict("records")
    for row in planner.rows:
        e = float(row["energy_mwh"])
        if row["energy_hex"] != e.hex():
            raise ValueError("Frozen planner SOC hex mismatch")
        key = (int(row["decision_index"]), float(e).hex(),
               float(row["reserve_limit"]).hex(), row["variant"])
        action = np.asarray([row[f"control_{j}"] for j in range(6)], dtype=float)
        if key in planner.cache:
            raise ValueError("Duplicate exact planner cache key")
        planner.cache[key] = (action, int(row["solve_id"]))
    planner.frozen_bank_size = len(bank)
    return bank


def query_expert(planner, t, energy, expert, terminal, probability):
    limit = 0.0 if expert in ("energy_only", "fixed_mark") else 4.0
    variant = "persistence" if expert == "q_persistence" else "original"
    key = (int(t), float(energy).hex(), float(limit).hex(), variant)
    existed = key in planner.cache
    action, solve_id, hit, info = expert_action(planner, int(t), float(energy), expert,
                                                 terminal, probability)
    source = "frozen_validation_bank" if existed and solve_id < getattr(planner, "frozen_bank_size", 0) else \
        "new_solver_cache" if hit else "new_solver"
    if not hit:
        planner.rows[-1]["source"] = "new_solver"
    return action, solve_id, bool(hit), source, info


def output_context(prefix, vector):
    return {f"{prefix}_{i:02d}": float(value) for i, value in enumerate(vector)}


def execute_candidate(b, energy, action, market_row, activation, terminal, passive_cash):
    executed = execute_joint(b, float(energy), action, float(market_row.RRP),
                             float(market_row.RAISE6SECRRP), float(market_row.solar_mw),
                             float(activation))
    marked, shaped = shaped_marked_value(
        executed["reward_aud"], passive_cash, energy, executed["energy_mwh"], terminal, SCALE)
    return executed, marked, shaped


def prediction_vector(model, context, energy):
    state = observations(context, float(energy))
    return np.asarray(model.predict(state)[0], dtype=float)


def current_physical_signatures(proposal_rows):
    by_expert = {row["expert"]: row for row in proposal_rows}
    proposals = np.asarray([[by_expert[e][name] for name in
                             ("charge_mw", "discharge_mw", "curtail_fraction", "reserve_mw")]
                            for e in EXPERTS], dtype=float)
    executed = np.asarray([[by_expert[e][name] for name in
                            ("charge_mw", "discharge_mw", "branch_none_curtailed_mw",
                             "reserve_mw", "branch_none_base_export_mw",
                             "branch_none_next_soc_mwh", "branch_call_next_soc_mwh")]
                           for e in EXPERTS], dtype=float)
    return proposals, executed


def add_state_scores(sample, proposals, fqi_choice, adv_choice, fqi_current, adv_current):
    expected = np.asarray([r["expected_pi_marked_value_aud"] for r in proposals])
    realized = np.asarray([r["realized_marked_value_aud"] for r in proposals])
    fqi_aug = np.asarray([r["fqi_expected_continued_score_aud"] for r in proposals])
    adv_aug = np.asarray([r["adv_expected_continued_score_aud"] for r in proposals])
    prop_signatures, physical_signatures = current_physical_signatures(proposals)
    prop_groups, _ = first_representative_groups(prop_signatures)
    physical_groups, _ = first_representative_groups(physical_signatures)
    row = dict(sample_id=sample["sample_id"], state_id=sample["state_id"],
               trajectory_id=sample["trajectory_id"], trajectory_seed=sample["trajectory_seed"],
               activation_seed=sample["activation_seed"], offset=sample["offset"],
               decision_index=sample["decision_index"], timestamp=sample["timestamp"],
               energy_mwh=sample["energy_mwh"], reference_expert=fqi_choice,
               advantage_selected_expert=EXPERTS[adv_choice],
               actual_activation_fraction=sample["actual_activation_fraction"],
               proposal_control_class_count=int(len(np.unique(prop_groups))),
               executed_physical_class_count=int(len(np.unique(physical_groups))),
               low_soc=bool(sample["energy_mwh"] <= 1.0),
               high_soc=bool(sample["energy_mwh"] >= 19.0),
               energy_spike=bool(abs(sample["actual_p"]) >= 1000.0),
               reserve_price_high=bool(sample["actual_q"] >= 100.0),
               selected_reserve=bool(sample["fqi_selected_reserve_mw"] > PHYSICAL_TOLERANCE),
               expected_best_expert=EXPERTS[int(np.argmax(expected))],
               realized_best_expert=EXPERTS[int(np.argmax(realized))],
               q_expected_best_expert=EXPERTS[int(np.argmax(fqi_aug))],
               adv_expected_best_expert=EXPERTS[int(np.argmax(adv_aug))],
               expected_gap_to_old_fqi_selected_aud=chosen_gap(expected, EXPERTS.index(fqi_choice)),
               expected_gap_to_adv_selected_aud=chosen_gap(expected, adv_choice),
               realized_gap_to_old_fqi_selected_aud=chosen_gap(realized, EXPERTS.index(fqi_choice)),
               realized_gap_to_adv_selected_aud=chosen_gap(realized, adv_choice),
               expected_best_minus_joint_aud=float(expected.max() - expected[1]),
               realized_best_minus_joint_aud=float(realized.max() - realized[1]),
               expected_library_span_aud=float(expected.max() - expected.min()),
               realized_library_span_aud=float(realized.max() - realized.min()),
               q_expected_gap_to_old_fqi_selected_aud=chosen_gap(fqi_aug, EXPERTS.index(fqi_choice)),
               q_expected_gap_to_adv_selected_aud=chosen_gap(fqi_aug, adv_choice),
               q_expected_best_minus_joint_aud=float(fqi_aug.max() - fqi_aug[1]),
               q_expected_library_span_aud=float(fqi_aug.max() - fqi_aug.min()),
               adv_expected_gap_to_old_fqi_selected_aud=chosen_gap(adv_aug, EXPERTS.index(fqi_choice)),
               adv_expected_gap_to_adv_selected_aud=chosen_gap(adv_aug, adv_choice),
               adv_expected_best_minus_joint_aud=float(adv_aug.max() - adv_aug[1]),
               adv_expected_library_span_aud=float(adv_aug.max() - adv_aug.min()),
               old_fqi_prediction_gap_aud=float((fqi_current.max()-fqi_current[EXPERTS.index(fqi_choice)])*SCALE),
               advantage_prediction_gap_aud=float((adv_current.max()-adv_current[adv_choice])*SCALE),
               sample_weight=1.0, weighting="unweighted sampled-state description")
    for j, expert in enumerate(EXPERTS):
        row[f"fqi_current_score_{expert}_scaled"] = float(fqi_current[j])
        row[f"adv_current_score_{expert}_scaled"] = float(adv_current[j])
    return row, prop_groups, physical_groups


def state_action_diagnostic(frame, points, context, paths, terminal, c, b,
                            fqi_models, adv_models, planner, out_folder):
    rows = []
    state_rows = []
    equivalence_rows = []
    sampling_rows = []
    sample_paths = []
    all_q = []
    state_id = 0
    offsets, reasons = deterministic_sample_offsets(
        frame.RRP.iloc[START:START+2015].to_numpy(),
        frame.RAISE6SECRRP.iloc[START:START+2015].to_numpy(),
        stop=2015, stride=12,
        energy_threshold=c["rare_absolute_energy_price"],
        reserve_threshold=c["rare_reserve_price"])
    for seed in c["learner_seeds"]:
        for activation_seed in c["activation_seeds"]:
            trajectory_id = f"fqi_{seed}_iid_{activation_seed}"
            tr = pd.read_csv(REF / "validation" / f"{trajectory_id}_trajectory.csv",
                             float_precision="round_trip")
            choices = pd.read_csv(REF / "validation" / f"{trajectory_id}_choices.csv",
                                  float_precision="round_trip")
            activation = paths[f"iid_{activation_seed}"].to_numpy(float)
            np.testing.assert_allclose(tr.activation_fraction, activation, atol=1e-12, rtol=0)
            if len(tr) != len(frame)-START or len(choices) != len(tr):
                raise ValueError("Saved July FQI trajectory length mismatch")
            for offset in offsets:
                t = START + offset
                timestamp = str(frame.timestamp.iloc[t])
                old_choice = str(choices.expert.iloc[offset])
                if old_choice not in EXPERTS:
                    raise ValueError("Unknown expert label in saved FQI choices")
                energy = float(tr.energy_before_mwh.iloc[offset])
                if str(tr.timestamp.iloc[offset]) != timestamp:
                    raise ValueError("Trajectory timestamp mismatch")
                if abs(float(choices.energy_mwh.iloc[offset])-energy) > 1e-8:
                    raise ValueError("Trajectory SOC disagrees with saved choice log")
                actual_activation = float(activation[offset])
                next_context = context[offset+1]
                current_fqi = prediction_vector(fqi_models[seed], context[offset], energy)
                current_adv = prediction_vector(adv_models[seed], context[offset], energy)
                np.testing.assert_allclose(current_fqi, choices[[f"q_{j}" for j in range(4)]].iloc[offset].to_numpy(float),
                                           atol=2e-5, rtol=1e-8)
                adv_choice = greedy_choice(current_adv)
                sample_id = f"{trajectory_id}_offset_{offset:04d}"
                sample = dict(sample_id=sample_id, state_id=state_id, trajectory_id=trajectory_id,
                              trajectory_seed=int(seed), activation_seed=int(activation_seed),
                              offset=int(offset), decision_index=int(t), timestamp=timestamp,
                              energy_mwh=energy, reference_expert=old_choice,
                              actual_activation_fraction=actual_activation,
                              actual_p=float(frame.RRP.iloc[t]), actual_q=float(frame.RAISE6SECRRP.iloc[t]),
                              actual_solar=float(frame.solar_mw.iloc[t]),
                              fqi_selected_reserve_mw=float(tr.enabled_reserve_mw.iloc[offset]),
                              sample_weight=1.0, selection_reason=";".join(reasons[offset]),
                              nominal_inclusion_weight=1.0)
                sample_paths.append(sample)
                sampling_rows.append(dict(sample_id=sample_id, state_id=state_id,
                    trajectory_id=trajectory_id, trajectory_seed=int(seed),
                    activation_seed=int(activation_seed), offset=int(offset), decision_index=int(t),
                    timestamp=timestamp, rare_energy_price=bool(abs(sample["actual_p"])>=c["rare_absolute_energy_price"]),
                    rare_reserve_price=bool(sample["actual_q"]>=c["rare_reserve_price"]),
                    stride_included=bool(offset%12==0), selection_reason=sample["selection_reason"],
                    sample_weight=1.0, weighting="unweighted diagnostic sample"))
                market_row = frame.iloc[t]
                passive = float(sample["actual_p"] * min(sample["actual_solar"], b.connection_mw) / 12.0)
                proposal_rows = []
                for expert in EXPERTS:
                    action, solve_id, cache_hit, cache_source, action_info = query_expert(
                        planner, t, energy, expert, terminal, c["activation_probability"])
                    rows_by_branch = []
                    for alpha in (0.0, 1.0):
                        exec_row, marked, shaped = execute_candidate(
                            b, energy, action, market_row, alpha, terminal, passive)
                        rows_by_branch.append((exec_row, marked, shaped))
                    actual_exec, actual_marked, actual_shaped = execute_candidate(
                        b, energy, action, market_row, actual_activation, terminal, passive)
                    none, call = rows_by_branch
                    expected_marked = float(branch_expected(none[1], call[1], c["activation_probability"]))
                    expected_shaped = float(branch_expected(none[2], call[2], c["activation_probability"]))
                    next_no = prediction_vector(fqi_models[seed], next_context, none[0]["energy_mwh"])
                    next_call = prediction_vector(fqi_models[seed], next_context, call[0]["energy_mwh"])
                    adv_next_no = prediction_vector(adv_models[seed], next_context, none[0]["energy_mwh"])
                    adv_next_call = prediction_vector(adv_models[seed], next_context, call[0]["energy_mwh"])
                    actual_next = prediction_vector(fqi_models[seed], next_context, actual_exec["energy_mwh"])
                    adv_actual_next = prediction_vector(adv_models[seed], next_context, actual_exec["energy_mwh"])
                    fqi_expected_cont = float(branch_continued_score(
                        none[2], np.max(next_no), call[2], np.max(next_call), c["activation_probability"]) * SCALE)
                    adv_expected_cont = float(branch_continued_score(
                        none[2], np.max(adv_next_no), call[2], np.max(adv_next_call), c["activation_probability"]) * SCALE)
                    fqi_realized_cont = float((actual_shaped + np.max(actual_next)) * SCALE)
                    adv_realized_cont = float((actual_shaped + np.max(adv_actual_next)) * SCALE)
                    row = dict(sample_id=sample_id, state_id=state_id, trajectory_id=trajectory_id,
                        trajectory_seed=int(seed), activation_seed=int(activation_seed),
                        model_seed=int(seed), offset=int(offset), decision_index=int(t), timestamp=timestamp,
                        energy_mwh=energy, reference_expert=old_choice,
                        advantage_selected_expert=EXPERTS[adv_choice],
                        actual_activation_fraction=actual_activation, expert=expert,
                        solver_id=int(solve_id), planner_cache_hit=bool(cache_hit),
                        planner_cache_source=cache_source,
                        charge_mw=float(action[0]), discharge_mw=float(action[1]),
                        curtail_fraction=float(action[2]), nominal_post_energy_mwh=float(action[3]),
                        operating_mode=float(action[4]), reserve_mw=float(action[5]),
                        realized_reward_aud=float(actual_exec["reward_aud"]),
                        realized_marked_value_aud=float(actual_marked),
                        realized_shaped_marked_value_aud=float(actual_shaped*SCALE),
                        branch_none_cash_aud=float(none[0]["reward_aud"]),
                        branch_none_next_soc_mwh=float(none[0]["energy_mwh"]),
                        branch_none_marked_value_aud=float(none[1]),
                        branch_none_shaped_reward_scaled=float(none[2]),
                        branch_none_curtailed_mw=float(none[0]["curtailed_mw"]),
                        branch_none_base_export_mw=float(none[0]["base_export_mw"]),
                        branch_call_cash_aud=float(call[0]["reward_aud"]),
                        branch_call_next_soc_mwh=float(call[0]["energy_mwh"]),
                        branch_call_marked_value_aud=float(call[1]),
                        branch_call_shaped_reward_scaled=float(call[2]),
                        branch_call_curtailed_mw=float(call[0]["curtailed_mw"]),
                        branch_call_base_export_mw=float(call[0]["base_export_mw"]),
                        expected_pi_marked_value_aud=expected_marked,
                        expected_pi_shaped_value_aud=expected_shaped*SCALE,
                        fqi_expected_continued_score_aud=fqi_expected_cont,
                        adv_expected_continued_score_aud=adv_expected_cont,
                        fqi_realized_continuation_score_aud=fqi_realized_cont,
                        adv_realized_continuation_score_aud=adv_realized_cont,
                        fqi_next_no_call_max_scaled=float(np.max(next_no)),
                        fqi_next_full_call_max_scaled=float(np.max(next_call)),
                        fqi_next_realized_max_scaled=float(np.max(actual_next)),
                        adv_next_no_call_max_scaled=float(np.max(adv_next_no)),
                        adv_next_full_call_max_scaled=float(np.max(adv_next_call)),
                        adv_next_realized_max_scaled=float(np.max(adv_actual_next)),
                        actual_p=sample["actual_p"], actual_q=sample["actual_q"],
                        actual_solar=sample["actual_solar"], passive_solar_cash_aud=passive,
                        sample_weight=1.0)
                    row.update(action_info)
                    for j in range(len(EXPERTS)):
                        row[f"fqi_current_score_{EXPERTS[j]}_scaled"] = float(current_fqi[j])
                        row[f"adv_current_score_{EXPERTS[j]}_scaled"] = float(current_adv[j])
                        row[f"fqi_next_no_call_{EXPERTS[j]}_scaled"] = float(next_no[j])
                        row[f"fqi_next_full_call_{EXPERTS[j]}_scaled"] = float(next_call[j])
                        row[f"adv_next_no_call_{EXPERTS[j]}_scaled"] = float(adv_next_no[j])
                        row[f"adv_next_full_call_{EXPERTS[j]}_scaled"] = float(adv_next_call[j])
                    row.update(output_context("next_context", next_context))
                    proposal_rows.append(row)
                    rows.append(row)
                gap_row, prop_classes, physical_classes = add_state_scores(
                    sample, proposal_rows, old_choice, adv_choice, current_fqi, current_adv)
                state_rows.append(gap_row)
                prop_signatures, executed_signatures = current_physical_signatures(proposal_rows)
                equivalence_rows.extend(pairwise_equivalence(sample_id, EXPERTS, prop_signatures, "proposal_controls"))
                physical_pairs = pairwise_equivalence(sample_id, EXPERTS, executed_signatures, "executed_physical")
                equivalence_rows.extend(physical_pairs)
                for i, expert in enumerate(EXPERTS):
                    proposal_rows[i]["proposal_control_class"] = int(prop_classes[i])
                    proposal_rows[i]["executed_physical_class"] = int(physical_classes[i])
                # The list already holds the dict objects; updated class labels persist.
                state_id += 1
                if state_id % 250 == 0:
                    print("SAMPLED_STATES", state_id, "of", len(c["learner_seeds"])*len(c["activation_seeds"])*len(offsets), flush=True)
    return sampling_rows, rows, state_rows, equivalence_rows, offsets, reasons


def summarize_trajectory(tr, terminal, battery, policy, seed, source):
    cash = float(tr.reward_aud.sum())
    final_soc = float(tr.energy_mwh.iloc[-1])
    mark = float(terminal * (final_soc - battery.initial_mwh))
    passive = float((tr.price * np.minimum(tr.solar_mw, battery.connection_mw) / 12).sum())
    switches = int(tr.selected_expert.ne(tr.selected_expert.shift()).sum()-1) if "selected_expert" in tr else 0
    return dict(activation_seed=int(seed), policy=policy, source_file=str(source),
        intervals=len(tr), cash_aud=cash, inventory_mark_aud=mark, marked_value_aud=cash+mark,
        passive_solar_aud=passive, incremental_marked_value_aud=cash+mark-passive,
        final_soc_mwh=final_soc, capacity_cash_aud=float(tr.capacity_cash_aud.sum()),
        activation_cash_aud=float(tr.activation_energy_cash_aud.sum()),
        activation_mwh=float(tr.activation_energy_mwh.sum()),
        degradation_aud=float(tr.degradation_aud.sum()),
        enabled_capacity_mw_h=float(tr.enabled_reserve_mw.sum()/12), expert_switches=switches)


def hindsight_replays(frame, points, previous_q, context, paths, terminal, c, battery, planner, output):
    rows, summaries = [], []
    for activation_seed in c["activation_seeds"]:
        activation = paths[f"iid_{activation_seed}"].to_numpy(float)
        energy = battery.initial_mwh
        trajectory, choices = [], []
        for offset, t in enumerate(range(START, len(frame))):
            market_row = frame.iloc[t]
            passive = float(float(market_row.RRP) * min(float(market_row.solar_mw), battery.connection_mw) / 12)
            candidates = []
            for expert in EXPERTS:
                action, solve_id, hit, source, action_info = query_expert(
                    planner, t, energy, expert, terminal, c["activation_probability"])
                executed, marked, shaped = execute_candidate(
                    battery, energy, action, market_row, float(activation[offset]), terminal, passive)
                candidates.append(dict(expert=expert, action=action, solve_id=solve_id,
                    cache_hit=hit, cache_source=source, execution=executed,
                    action_info=action_info, realized_marked_value=marked,
                    realized_shaped_value=shaped*SCALE))
            best = int(np.argmax([x["realized_marked_value"] for x in candidates]))
            chosen = candidates[best]
            row = dict(timestamp=str(frame.timestamp.iloc[t]), offset=offset, decision_index=t,
                activation_seed=int(activation_seed), energy_before_mwh=energy,
                selected_expert=chosen["expert"], actual_activation_fraction=float(activation[offset]),
                selected_solver_id=int(chosen["solve_id"]), planner_cache_source=chosen["cache_source"])
            for j, expert in enumerate(EXPERTS):
                row[f"score_{expert}_realized_marked_aud"] = float(candidates[j]["realized_marked_value"])
                row[f"solver_id_{expert}"] = int(candidates[j]["solve_id"])
                row[f"cache_hit_{expert}"] = bool(candidates[j]["cache_hit"])
                row[f"cache_source_{expert}"] = candidates[j]["cache_source"]
                for control_index, control_name in enumerate(("charge", "discharge", "curtail_fraction",
                                                               "post_energy", "mode", "reserve")):
                    row[f"control_{control_name}_{expert}"] = float(candidates[j]["action"][control_index])
                for info_name, info_value in candidates[j]["action_info"].items():
                    row[f"{info_name}_{expert}"] = info_value
            chosen_execution = chosen["execution"]
            chosen_execution.update(timestamp=str(frame.timestamp.iloc[t]), offset=offset,
                decision_index=t, selected_expert=chosen["expert"],
                selected_solver_id=int(chosen["solve_id"]),
                actual_activation_fraction=float(activation[offset]))
            trajectory.append(chosen_execution)
            choices.append(row)
            energy = float(chosen_execution["energy_mwh"])
            if offset and offset % 500 == 0:
                print("HINDSIGHT_REPLAY", activation_seed, offset, len(frame)-START, flush=True)
        tr = pd.DataFrame(trajectory)
        choice_df = pd.DataFrame(choices)
        stem = f"hindsight_greedy_iid_{activation_seed}"
        tr.to_csv(output / f"{stem}_trajectory.csv", index=False)
        choice_df.to_csv(output / f"{stem}_choices.csv", index=False)
        summaries.append(summarize_trajectory(tr, terminal, battery, "hindsight_greedy", activation_seed,
                                              output / f"{stem}_trajectory.csv"))
        for expert in EXPERTS:
            validation = c["validation"]
            baseline_dir = ROOT / validation["baseline_dir"]
            filename = "energy_only_none_trajectory.csv" if expert == "energy_only" else \
                f"{expert}_iid_{activation_seed}_trajectory.csv"
            path = baseline_dir / filename
            fixed = pd.read_csv(path, float_precision="round_trip")
            summaries.append(summarize_trajectory(fixed, terminal, battery, expert, activation_seed,
                                                  path.relative_to(ROOT)))
    return pd.DataFrame(summaries)


def summarize_tables(state_gaps, proposals, c, output):
    gap_metrics = ["expected_gap_to_old_fqi_selected_aud", "expected_gap_to_adv_selected_aud",
        "realized_gap_to_old_fqi_selected_aud", "realized_gap_to_adv_selected_aud",
        "expected_best_minus_joint_aud", "realized_best_minus_joint_aud",
        "q_expected_gap_to_old_fqi_selected_aud", "q_expected_gap_to_adv_selected_aud",
        "adv_expected_gap_to_old_fqi_selected_aud", "adv_expected_gap_to_adv_selected_aud"]
    strata = summarize_strata(state_gaps, gap_metrics)
    strata.to_csv(output / "strata_summary.csv", index=False)
    concentrations = []
    for metric in ("expected_gap_to_old_fqi_selected_aud", "expected_gap_to_adv_selected_aud",
                   "expected_best_minus_joint_aud", "realized_gap_to_old_fqi_selected_aud",
                   "q_expected_gap_to_old_fqi_selected_aud"):
        for row in top_gap_concentration(state_gaps[metric].to_numpy(float)):
            concentrations.append(dict(metric=metric, **row))
    concentration_df = pd.DataFrame(concentrations)
    concentration_df.to_csv(output / "gap_concentration.csv", index=False)
    state = state_gaps.copy()
    path_metrics = ["expected_gap_to_old_fqi_selected_aud", "expected_gap_to_adv_selected_aud",
                    "expected_best_minus_joint_aud", "realized_gap_to_old_fqi_selected_aud",
                    "q_expected_gap_to_old_fqi_selected_aud", "adv_expected_gap_to_adv_selected_aud"]
    path_summary = state.groupby(["trajectory_seed", "activation_seed"], as_index=False).agg(
        state_count=("state_id", "count"), proposal_disagreement_fraction=("proposal_control_class_count", lambda x: float(np.mean(np.asarray(x)>1)),),
        executed_disagreement_fraction=("executed_physical_class_count", lambda x: float(np.mean(np.asarray(x)>1)),),
        **{m:(m,"mean") for m in path_metrics})
    path_summary.to_csv(output / "path_summary.csv", index=False)
    offset_summary = state.groupby("offset", as_index=False).agg(
        path_state_count=("state_id", "count"), mean_energy_mwh=("energy_mwh", "mean"),
        expected_gap_to_old_fqi_selected_aud=("expected_gap_to_old_fqi_selected_aud", "mean"),
        expected_best_minus_joint_aud=("expected_best_minus_joint_aud", "mean"),
        expected_gap_to_adv_selected_aud=("expected_gap_to_adv_selected_aud", "mean"))
    offset_summary.to_csv(output / "offset_summary.csv", index=False)
    prop = proposals
    summary = dict(
        status="diagnostic_outputs_written_not_yet_independently_verified",
        diagnostic_states=int(len(state)), expert_proposals=int(len(prop)),
        iid_paths=list(c["activation_seeds"]), trajectory_seeds=list(c["learner_seeds"]),
        sample_weight="unit; no inverse-probability weighting",
        proposal_disagreement_fraction=float((state.proposal_control_class_count>1).mean()),
        executed_physical_disagreement_fraction=float((state.executed_physical_class_count>1).mean()),
        primary_expected_pi_gap_mean_aud=float(state.expected_gap_to_old_fqi_selected_aud.mean()),
        primary_expected_pi_gap_median_aud=float(state.expected_gap_to_old_fqi_selected_aud.median()),
        primary_expected_pi_gap_p90_aud=float(state.expected_gap_to_old_fqi_selected_aud.quantile(.9)),
        primary_expected_pi_gap_to_advantage_mean_aud=float(state.expected_gap_to_adv_selected_aud.mean()),
        realized_request_gap_mean_aud=float(state.realized_gap_to_old_fqi_selected_aud.mean()),
        realized_request_gap_median_aud=float(state.realized_gap_to_old_fqi_selected_aud.median()),
        expected_pi_best_minus_joint_mean_aud=float(state.expected_best_minus_joint_aud.mean()),
        q_expected_continuation_gap_mean_aud=float(state.q_expected_gap_to_old_fqi_selected_aud.mean()),
        adv_expected_continuation_gap_mean_aud=float(state.adv_expected_gap_to_adv_selected_aud.mean()),
        top_gap_concentration=concentration_df.to_dict(orient="records"),
        boundaries=["one-step marked gaps are not sequential regret or recoverable weekly value",
                    "frozen value continuation is an approximate extra backup, not true Q",
                    "greedy replay uses realized current request and prices; not deployable or a weekly upper bound",
                    "no August evaluation, learner fitting, IPW, or statistical generalization claim"],
    )
    for label, mask in (
        ("states_with_proposal_control_disagreement", state.proposal_control_class_count > 1),
        ("states_with_executed_physical_disagreement", state.executed_physical_class_count > 1),
    ):
        subset = state.loc[mask]
        summary[f"{label}_count"] = int(len(subset))
        summary[f"{label}_expected_gap_mean_aud"] = float(subset.expected_gap_to_old_fqi_selected_aud.mean()) if len(subset) else 0.0
        summary[f"{label}_best_minus_joint_mean_aud"] = float(subset.expected_best_minus_joint_aud.mean()) if len(subset) else 0.0
    return summary


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("Existing opportunity artifacts preserved; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    c = json.loads((REF / "run_spec.json").read_text())["config"]
    validation = c["validation"]
    spec = freeze_spec(c, validation)
    frame, points, previous_q, terminal, paths, context, context_names = load_block(validation)
    battery = Battery(**c["battery"])
    planner = Planner(battery, points, previous_q, START, terminal)
    bank = load_frozen_solver_bank(REF / "validation/planning_solver.csv", planner)
    fqi_models = {seed: joblib.load(REF / "models" / f"fqi_{seed}.joblib") for seed in c["learner_seeds"]}
    adv_models = {seed: joblib.load(ADV / "models" / f"adv_fqi_{seed}.joblib") for seed in c["learner_seeds"]}
    sampling, proposal_rows, gap_rows, equivalence_rows, offsets, reasons = state_action_diagnostic(
        frame, points, context, paths, terminal, c, battery, fqi_models, adv_models, planner, OUT)
    pd.DataFrame(sampling).to_csv(OUT / "sampling.csv", index=False)
    proposals = pd.DataFrame(proposal_rows)
    gaps = pd.DataFrame(gap_rows)
    equivalence = pd.DataFrame(equivalence_rows)
    proposals.to_csv(OUT / "proposals.csv", index=False)
    gaps.to_csv(OUT / "state_gaps.csv", index=False)
    equivalence.to_csv(OUT / "action_equivalence.csv", index=False)
    replay_summary = hindsight_replays(frame, points, previous_q, context, paths, terminal,
                                       c, battery, planner, OUT)
    replay_summary.to_csv(OUT / "replay_summary.csv", index=False)
    planning = pd.DataFrame(planner.rows)
    if "source" not in planning:
        planning["source"] = "frozen_validation_bank"
    planning["source"] = planning["source"].fillna("frozen_validation_bank")
    planning.to_csv(OUT / "planning_solver.csv", index=False)
    summary = summarize_tables(gaps, proposals, c, OUT)
    summary["sampled_offsets_per_trajectory"] = len(offsets)
    summary["old_solver_bank_rows_reused"] = int((planning.source == "frozen_validation_bank").sum())
    summary["new_solver_rows"] = int((planning.source == "new_solver").sum())
    summary["replay_rows"] = int(len(replay_summary))
    write_json(OUT / "summary.json", summary)
    complete = dict(status="complete", states=len(gaps), proposals=len(proposals),
        pairwise_equivalence_rows=len(equivalence), sample_records=len(sampling),
        closed_loop_replays=3, replay_intervals=int(3*(len(frame)-START)),
        saved_planner_bank_rows=len(bank), planner_rows=len(planning),
        new_solver_rows=int((planning.source == "new_solver").sum()),
        source_hashes=len(spec["source_hashes"]), August_accessed=False, learner_fit=False)
    write_json(OUT / "COMPLETE.json", complete)
    print(json.dumps(complete, indent=2))


if __name__ == "__main__":
    main()
