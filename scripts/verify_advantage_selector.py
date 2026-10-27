"""Independent audit of value/advantage refinement and tree-budget controls."""
from pathlib import Path
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from advantage_selector_core import TwoStreamQ
from expert_selector_core import EXPERTS, greedy_choice
from run_expert_selector import load_block
import verify_expert_selector as previous_audit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/advantage_selector"
REF = ROOT / "reports/expert_selector"
START = 6048
TOL = previous_audit.TOL


def require(condition, message):
    previous_audit.require(condition, message)


def close(actual, expected, message, atol=TOL, rtol=1e-9):
    previous_audit.close(actual, expected, message, atol=atol, rtol=rtol)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path, exact=False):
    return previous_audit.read_csv(path, exact=exact)


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).tobytes()).hexdigest()


def independent_q_prediction(model, x):
    value = np.asarray(model.first.predict(x), dtype=float)
    second = np.asarray(model.second.predict(x), dtype=float)
    if model.kind == "advantage":
        require(second.ndim == 2 and second.shape[1] == 4, "Advantage stream must emit four actions")
        return value[:, None] + second - second.mean(axis=1, keepdims=True)
    require(model.kind == "absolute_split" and value.ndim == 2 and value.shape[1] == 4 and second.shape == value.shape,
        "Absolute split streams must both emit four actions")
    return (value + second) / 2


def fit_streams(x, target, weights, config, seed, kind):
    params = dict(config["forest"], n_estimators=config["stream_trees"])
    left = ExtraTreesRegressor(**params, random_state=seed)
    right = ExtraTreesRegressor(**params, random_state=seed + config["stream_seed_offset"])
    if kind == "advantage":
        value = target.mean(axis=1)
        advantage = target - value[:, None]
        left.fit(x, value, sample_weight=weights)
        right.fit(x, advantage, sample_weight=weights)
    else:
        left.fit(x, target, sample_weight=weights)
        right.fit(x, target, sample_weight=weights)
    return TwoStreamQ(left, right, kind)


def error_metrics(prediction, target, weight):
    error = prediction - target
    common = error.mean(axis=1)
    centered = error - common[:, None]
    total = float(np.average(np.square(error).mean(axis=1), weights=weight))
    value = float(np.average(np.square(common), weights=weight))
    advantage = float(np.average(np.square(centered).mean(axis=1), weights=weight))
    pairwise_gap = 2 * advantage
    require(abs(total - value - advantage) <= 2e-10, "Weighted common/advantage SSE decomposition does not sum to full error")
    return dict(weighted_fit_mse=total, common_fit_mse=value,
        advantage_fit_mse=advantage, pairwise_gap_fit_mse=pairwise_gap)


def check_forest(estimator, expected_seed, expected_outputs, config, label):
    require(estimator.n_estimators == config["stream_trees"], f"{label}: stream tree budget mismatch")
    require(estimator.random_state == expected_seed, f"{label}: stream random seed mismatch")
    require(estimator.max_depth == config["forest"]["max_depth"] and estimator.min_samples_leaf == config["forest"]["min_samples_leaf"], f"{label}: stream complexity settings mismatch")
    require(estimator.n_jobs == config["forest"]["n_jobs"], f"{label}: stream parallelism setting mismatch")
    require(int(estimator.n_outputs_) == expected_outputs, f"{label}: stream output dimension mismatch")


def verify_refits(config, counters):
    dataset_path = REF / "training_data.npz"
    with np.load(dataset_path) as z:
        data = {key: z[key].copy() for key in z.files}
    require(sha(dataset_path) == json.loads((OUT / "design_lock.json").read_text())["source_dataset_sha256"], "Old training dataset hash mismatch")
    n = len(data["X"])
    require(n == 6957, "Reused training state count differs from verified prior run")
    next_context = np.broadcast_to(data["next_context"][:, None, None, :], (n, 4, 2, data["next_context"].shape[1]))
    next_x_full = np.concatenate([data["next_soc"][:, :, :, None] / config["battery"]["capacity_mwh"], next_context], axis=-1).reshape(n*8, -1)
    weights = data["weight"]
    probe = np.linspace(0, n-1, 64, dtype=int)
    first_predictions = {}
    split_diagnostic = {}
    old_trace_by_seed = {}
    for seed in config["learner_seeds"]:
        old_trace_by_seed[seed] = read_csv(REF / "models" / f"fqi_{seed}_trace.csv", exact=True)
        for variant, kind, no_soc in (("adv_fqi", "advantage", False), ("adv_no_soc", "advantage", True), ("absolute_split", "absolute_split", False)):
            x = data["X"][:, 1:] if no_soc else data["X"]
            future_x = next_x_full[:, 1:] if no_soc else next_x_full
            trace = read_csv(OUT / "models" / f"{variant}_{seed}_trace.csv", exact=True)
            require(len(trace) == config["fqi_iterations"] and trace.iteration.tolist() == list(range(1, config["fqi_iterations"] + 1)), f"{variant} seed {seed}: incomplete trace")
            model = None
            for iteration in range(config["fqi_iterations"]):
                maximum = np.zeros((n, 4, 2)) if model is None else model.predict(future_x).max(axis=1).reshape(n, 4, 2)
                target = (1-config["activation_probability"]) * (data["reward"][:, :, 0] + maximum[:, :, 0]) + config["activation_probability"] * (data["reward"][:, :, 1] + maximum[:, :, 1])
                value_target = target.mean(axis=1)
                advantage_target = target - value_target[:, None]
                centering_roundoff = np.finfo(float).eps * max(1.0, float(np.abs(target).max())) * 4
                close(advantage_target.mean(axis=1), np.zeros(n), f"{variant} seed {seed} iteration {iteration+1}: centered target has nonzero action mean", atol=centering_roundoff, rtol=0)
                if iteration == 0:
                    common_shift = 0.25*np.sin(np.arange(n, dtype=float))
                    shifted_target = target + common_shift[:, None]
                    shifted_value = shifted_target.mean(axis=1)
                    shifted_advantage = shifted_target - shifted_value[:, None]
                    close(shifted_value, value_target+common_shift, f"{variant} seed {seed}: common target shift did not translate V target", atol=2e-13, rtol=0)
                    close(shifted_advantage, advantage_target, f"{variant} seed {seed}: common target shift changed centered advantage targets", atol=2e-13, rtol=0)
                    counters["centered_shift_invariance_checks"] += 1
                model = fit_streams(x, target, weights, config, seed, kind)
                prediction = independent_q_prediction(model, x)
                row = trace.iloc[iteration]
                expected_hashes = dict(targets_sha256=array_hash(target), value_target_sha256=array_hash(value_target),
                    advantage_target_sha256=array_hash(advantage_target), next_max_sha256=array_hash(maximum),
                    prediction_sha256=array_hash(prediction))
                for name, digest in expected_hashes.items():
                    require(row[name] == digest, f"{variant} seed {seed} iteration {iteration+1}: {name} mismatch")
                close([row.target_min, row.target_max], [target.min(), target.max()], f"{variant} seed {seed} iteration {iteration+1}: target range mismatch", atol=2e-9)
                metrics = error_metrics(prediction, target, weights)
                close([row[name] for name in metrics], list(metrics.values()), f"{variant} seed {seed} iteration {iteration+1}: weighted error decomposition mismatch", atol=2e-10)
                if iteration == 0:
                    first_predictions[(variant, seed)] = prediction[probe]
                    if variant == "absolute_split":
                        split_diagnostic.setdefault(seed, {})
                        split_diagnostic[seed].update(target=target.copy(), prediction=prediction.copy(), metrics=metrics.copy())
                    if variant == "adv_fqi":
                        split_diagnostic.setdefault(seed, {})["adv_first_prediction"] = prediction.copy()
                if variant == "adv_fqi" and iteration == 0:
                    require(row.targets_sha256 == old_trace_by_seed[seed].iloc[0].targets_sha256, f"Advantage and old absolute FQI first target differ for seed {seed}")
                # Verify the matched 32+32 stream budget, seed pair and output shapes.
                check_forest(model.first, seed, 1 if kind == "advantage" else 4, config, f"{variant} seed {seed} iteration {iteration+1} stream0")
                check_forest(model.second, seed+config["stream_seed_offset"], 4, config, f"{variant} seed {seed} iteration {iteration+1} stream1")
                counters["refit_iterations"] += 1
                counters["bellman_target_rows"] += n
            path = OUT / "models" / f"{variant}_{seed}.joblib"
            saved = joblib.load(path)
            require(isinstance(saved, TwoStreamQ) and saved.kind == kind, f"Saved {variant} seed {seed} wrapper kind mismatch")
            close(independent_q_prediction(saved, x[probe]), independent_q_prediction(model, x[probe]), f"Saved {variant} seed {seed} model differs from deterministic refit", atol=1e-10)
            check_forest(saved.first, seed, 1 if kind == "advantage" else 4, config, f"saved {variant} seed {seed} stream0")
            check_forest(saved.second, seed+config["stream_seed_offset"], 4, config, f"saved {variant} seed {seed} stream1")
            counters["scored_models_refit"] += 1

        myopic_path = OUT / "models" / f"adv_myopic_{seed}.joblib"
        myopic = joblib.load(myopic_path)
        require(isinstance(myopic, TwoStreamQ) and myopic.kind == "advantage", f"Myopic artifact type mismatch for seed {seed}")
        close(independent_q_prediction(myopic, data["X"][probe]), first_predictions[("adv_fqi", seed)], f"Myopic model is not the first advantage update for seed {seed}", atol=1e-10)
        check_forest(myopic.first, seed, 1, config, f"myopic seed {seed} value stream")
        check_forest(myopic.second, seed+config["stream_seed_offset"], 4, config, f"myopic seed {seed} advantage stream")
        split_first = joblib.load(OUT / "models" / f"absolute_split_first_{seed}.joblib")
        require(isinstance(split_first, TwoStreamQ) and split_first.kind == "absolute_split", f"Absolute split first-update diagnostic type mismatch for seed {seed}")
        close(independent_q_prediction(split_first, data["X"][probe]), first_predictions[("absolute_split", seed)], f"Absolute split first-update model mismatch for seed {seed}", atol=1e-10)
        check_forest(split_first.first, seed, 4, config, f"absolute split first seed {seed} stream0")
        check_forest(split_first.second, seed+config["stream_seed_offset"], 4, config, f"absolute split first seed {seed} stream1")
        old_first = old_trace_by_seed[seed].iloc[0]
        require(read_csv(OUT / "models" / f"adv_fqi_{seed}_trace.csv", exact=True).iloc[0].targets_sha256 == old_first.targets_sha256, f"First-update advantage target differs from old FQI target for seed {seed}")
        require(read_csv(OUT / "models" / f"absolute_split_{seed}_trace.csv", exact=True).iloc[0].targets_sha256 == old_first.targets_sha256, f"First-update absolute-split target differs from old FQI target for seed {seed}")
        counters["myopic_models"] += 1
        counters["absolute_split_diagnostics"] += 1

    same_target = split_diagnostic
    for seed, item in same_target.items():
        adv = item["adv_first_prediction"]
        absolute = item["prediction"]
        target = item["target"]
        metrics_adv = error_metrics(adv, target, weights)
        metrics_abs = item["metrics"]
        counters["first_update_adv_common_mse_sum"] += metrics_adv["common_fit_mse"]
        counters["first_update_adv_advantage_mse_sum"] += metrics_adv["advantage_fit_mse"]
        counters["first_update_absolute_mse_sum"] += metrics_abs["weighted_fit_mse"]
        # Common-target diagnostic only: later iterations have separately fitted targets.
        require(np.isfinite(absolute).all(), f"Absolute split diagnostic predictions nonfinite for seed {seed}")
    counters["first_update_diagnostic_seeds"] = len(same_target)
    return data, first_predictions


def check_artifact_locks(config, lock):
    require(sha(ROOT / "configs/advantage_selector.json") == lock["config_sha256"], "Advantage config differs from design lock")
    require(sha(ROOT / "docs/advantage_selector_protocol.md") == lock["protocol_sha256"], "Advantage protocol differs from design lock")
    require(sha(REF / "training_data.npz") == lock["source_dataset_sha256"], "Reused training data changed")
    require(sha(REF / "model_lock.json") == lock["source_model_lock_sha256"], "Prior model lock changed")
    previous = json.loads((REF / "verification.json").read_text())
    require(previous["status"] == "passed", "Prior selector verification was not passed")
    old_complete = json.loads((REF / "COMPLETE.json").read_text())
    require(old_complete["status"] == "development_failed_gate_fresh_unacquired" and old_complete["conditional_test_acquired"] is False, "Prior development run is not the verified unpromoted reference")
    previous_lock = json.loads((REF / "design_lock.json").read_text())
    for item in lock["processed_exposure"]:
        path = ROOT / item["path"]
        require(path.is_file() and sha(path) == item["sha256"], f"Prior processed exposure changed: {item['path']}")
    spec = json.loads((OUT / "run_spec.json").read_text())
    for relative, digest in spec["source_hashes"].items():
        path = ROOT / relative
        require(path.is_file() and sha(path) == digest, f"Frozen advantage input/source changed: {relative}")
    execution = json.loads((OUT / "execution_lock.json").read_text())
    require(sha(OUT / "run_spec.json") == execution["spec_sha256"], "Advantage execution source lock mismatch")
    model_lock = json.loads((OUT / "model_lock.json").read_text())
    for relative, digest in model_lock["model_hashes"].items():
        path = ROOT / relative
        require(path.is_file() and sha(path) == digest, f"Advantage model artifact hash mismatch: {relative}")
    require(previous["run_spec_sha256"] == sha(REF / "run_spec.json"), "Prior expert-selector verification references another run spec")
    require(previous["model_lock_sha256"] == sha(REF / "model_lock.json"), "Prior expert-selector verification references another model lock")
    require(previous_lock.get("conditional_test_acquired") is False, "Prior conditional test is marked acquired")
    return previous, spec, execution, model_lock, previous_lock


def training_choice_agreement(config, counters):
    with np.load(REF / "training_data.npz") as z:
        data = {key: z[key].copy() for key in z.files}
    selected = {}
    for seed in config["learner_seeds"]:
        model = joblib.load(OUT / "models" / f"adv_fqi_{seed}.joblib")
        scores = independent_q_prediction(model, data["X"])
        selected[seed] = np.asarray([greedy_choice(row) for row in scores], dtype=int)
    pairs = {}
    for i, seed_a in enumerate(config["learner_seeds"]):
        for seed_b in config["learner_seeds"][i+1:]:
            a, b = selected[seed_a], selected[seed_b]
            action_a = data["controls"][np.arange(len(a)), a]
            action_b = data["controls"][np.arange(len(b)), b]
            pairs[f"{seed_a}_vs_{seed_b}"] = dict(label_agreement=float(np.mean(a == b)),
                teacher_control_agreement=float(np.all(np.isclose(action_a, action_b, atol=1e-7, rtol=0), axis=1).mean()))
    counters["training_states_for_seed_agreement"] = len(data["X"])
    return pairs


def verify_validation(config, counters):
    block = config["validation"]
    frame, points, previous_q, terminal, paths, context, _ = load_block(block)
    battery = previous_audit.Battery(**config["battery"])
    expected_cases = ["none", *[f"iid_{seed}" for seed in config["activation_seeds"]]]
    require(paths.columns[1:].tolist() == expected_cases, "July activation case order/schema mismatch")
    require(np.array_equal(paths.timestamp.astype(str), frame.timestamp.iloc[START:].astype(str)), "July activation timestamps differ from frozen source")
    validation_dir = OUT / "validation"
    solver = read_csv(validation_dir / "planning_solver.csv", exact=True)
    solver_cert = previous_audit.verify_solver_bank(solver, frame, points, terminal, battery, "advantage July validation")
    metrics = read_csv(OUT / "validation_metrics.csv", exact=True)
    expected_rows = {(variant, seed, case) for variant in config["learner_variants"] for seed in config["learner_seeds"] for case in expected_cases}
    require(len(metrics) == 48 and set(zip(metrics.variant, metrics.seed, metrics.case)) == expected_rows, "Advantage validation cell set mismatch")
    old_metrics = read_csv(REF / "validation_metrics.csv", exact=True)
    fixed = read_csv(REF / "validation_baselines.csv", exact=True)
    old_run = read_csv(REF / "validation_metrics.csv", exact=True)
    require(len(old_run) == 36 and len(fixed) == 16, "Old July comparison tables have unexpected size")
    # Recompute old fixed-expert summaries from their pre-existing trajectories;
    # earlier validation files remain part of the locked reference package.
    for expert in EXPERTS:
        for case in expected_cases:
            row = fixed[(fixed.expert == expert) & (fixed.case == case)]
            require(len(row) == 1, f"Old fixed validation row missing: {expert} {case}")
            source_case = "none" if expert == "energy_only" else case
            source = ROOT / str(row.iloc[0].source)
            require(source.is_file() and source.name == f"{expert}_{source_case}_trajectory.csv", f"Old fixed validation source mismatch: {expert} {case}")
            _, summary = previous_audit.summarize_trajectory(read_csv(source, exact=True), terminal, battery)
            previous_audit.compare_summary(row.iloc[0], summary, f"old fixed validation {expert} {case}")

    cache, first_ids, used_ids = {}, [], set()
    for variant in config["learner_variants"]:
        for seed in config["learner_seeds"]:
            model = joblib.load(OUT / "models" / f"{variant}_{seed}.joblib")
            for case in expected_cases:
                stem = f"{variant}_{seed}_{case}"
                trajectory = read_csv(validation_dir / f"{stem}_trajectory.csv", exact=True)
                daily = read_csv(validation_dir / f"{stem}_daily.csv", exact=True)
                queries = read_csv(validation_dir / f"{stem}_queries.csv", exact=True)
                choices = read_csv(validation_dir / f"{stem}_choices.csv", exact=True)
                activation = paths[case].to_numpy(dtype=float)
                require(len(trajectory) == len(queries) == len(choices) == 2016 and len(daily) == 7, f"Validation trajectory/choice lengths invalid: {stem}")
                x = np.column_stack([choices.energy_mwh.to_numpy(dtype=float)/config["battery"]["capacity_mwh"], context])
                if variant == "adv_no_soc":
                    x = x[:, 1:]
                scores = independent_q_prediction(model, x)
                selected = [greedy_choice(row) for row in scores]
                expected_experts = [EXPERTS[i] for i in selected]
                require(choices.expert.tolist() == expected_experts and queries.expert.tolist() == expected_experts, f"Policy expert selection mismatch: {stem}")
                close(choices[[f"q_{i}" for i in range(4)]].to_numpy(dtype=float), scores, f"Recorded Q scores mismatch: {stem}", atol=2e-9)
                sorted_scores = np.sort(scores, axis=1)
                close(choices.score_gap.to_numpy(dtype=float), sorted_scores[:, -1]-sorted_scores[:, -2], f"Score gaps mismatch: {stem}")
                close(choices.decision_index.to_numpy(), START+np.arange(2016), f"Choice time indices mismatch: {stem}", atol=0)
                close(choices.energy_mwh.to_numpy(), queries.energy_mwh.to_numpy(), f"Choice and query SOC mismatch: {stem}", atol=0)
                for j, qr in enumerate(queries.itertuples(index=False)):
                    require(float(qr.energy_mwh).hex() == str(qr.energy_hex), f"Exact SOC hex mismatch: {stem} row {j}")
                    limit = 4.0 if qr.expert in ("joint_nominal", "q_persistence") else 0.0
                    forecast_variant = "persistence" if qr.expert == "q_persistence" else "original"
                    key = (int(qr.decision_index), str(qr.energy_hex), float(limit).hex(), forecast_variant)
                    cache_hit = key in cache
                    expected_id = cache[key] if cache_hit else int(qr.solve_id)
                    require(bool(qr.cache_hit) == cache_hit and int(qr.solve_id) == expected_id, f"Validation cache identity mismatch: {stem} row {j}")
                    if not cache_hit:
                        cache[key] = int(qr.solve_id)
                        first_ids.append(int(qr.solve_id))
                    used_ids.add(int(qr.solve_id))
                    solver_row = solver.iloc[int(qr.solve_id)]
                    require(int(solver_row.decision_index) == int(qr.decision_index) and solver_row.energy_hex == qr.energy_hex and solver_row.variant == forecast_variant and float(solver_row.reserve_limit) == limit, f"Validation solver key mismatch: {stem} row {j}")
                previous_audit.verify_recorded_trajectory(frame, START, trajectory, queries, solver, battery,
                    activation, "persistence", f"advantage validation {stem}", fixed_filter=True,
                    points=points, terminal=terminal, probability=config["activation_probability"])
                expected_daily, summary = previous_audit.summarize_trajectory(trajectory, terminal, battery)
                daily_cols = ["cash_aud", "inventory_mark_aud", "passive_solar_aud", "net_value_aud", "incremental_value_aud"]
                close(daily[daily_cols].to_numpy(), expected_daily[daily_cols].to_numpy(), f"Daily summary mismatch: {stem}")
                row = metrics[(metrics.variant == variant) & (metrics.seed == seed) & (metrics.case == case)]
                require(len(row) == 1, f"Validation metric missing: {stem}")
                previous_audit.compare_summary(row.iloc[0], summary, f"advantage validation {stem}")
                require(int(row.iloc[0].requested_full_intervals) == int(activation.sum()), f"Activation request count mismatch: {stem}")
                require(int(row.iloc[0].switches) == sum(a != b for a,b in zip(expected_experts[1:], expected_experts[:-1])), f"Switch count mismatch: {stem}")
                require(int(row.iloc[0].new_solves) == int((~queries.cache_hit.astype(bool)).sum()), f"New solve count mismatch: {stem}")
                counters["validation_trajectories"] += 1
                counters["validation_intervals"] += len(trajectory)
                counters["validation_choices"] += len(choices)
    require(first_ids == list(range(len(solver))) and used_ids == set(range(len(solver))), "Validation solver identities are not fully referenced in first-use order")
    counters["validation_solver_rows"] += len(solver)
    counters["max_validation_relative_gap"] = solver_cert["max_relative_gap"]
    return metrics, fixed, old_metrics


def verify_gate(config, metrics, fixed, old_metrics):
    iid = metrics[metrics.case != "none"].groupby(["variant", "seed"]).mean(numeric_only=True)
    old = old_metrics[old_metrics.case != "none"].groupby(["variant", "seed"]).mean(numeric_only=True)
    fixed_mean = fixed[fixed.case != "none"].groupby("expert").mean(numeric_only=True)
    constant = json.loads((REF / "best_constant.json").read_text())
    require(constant["validation_used"] is False, "Old training-selected constant used validation")
    adv = iid.loc["adv_fqi"].net_value_aud
    pairs = {
        "old_fqi": adv - old.loc["fqi"].net_value_aud,
        "absolute_split": adv - iid.loc["absolute_split"].net_value_aud,
        "adv_myopic": adv - iid.loc["adv_myopic"].net_value_aud,
        "adv_no_soc": adv - iid.loc["adv_no_soc"].net_value_aud,
    }
    criteria = dict(
        median_adv_exceeds_every_fixed=bool(float(adv.median()) > float(fixed_mean.net_value_aud.max())),
        median_paired_minus_old_fqi_positive=bool(float(pairs["old_fqi"].median()) > 0),
        median_paired_minus_absolute_split_positive=bool(float(pairs["absolute_split"].median()) > 0),
        median_paired_minus_adv_myopic_positive=bool(float(pairs["adv_myopic"].median()) > 0),
        median_paired_minus_adv_no_soc_positive=bool(float(pairs["adv_no_soc"].median()) > 0),
        at_least_two_seeds_exceed_train_constant=bool((adv > fixed_mean.loc[constant["selected"], "net_value_aud"]).sum() >= 2),
        median_daily_cvar_no_worse_than_constant=bool(float(iid.loc["adv_fqi"].daily_cvar_loss_75_aud.median()) <= float(fixed_mean.loc[constant["selected"], "daily_cvar_loss_75_aud"])))
    decision = json.loads((OUT / "decision.json").read_text())
    require(decision["criteria"] == criteria and decision["promote"] is all(criteria.values()), "Saved advantage decision disagrees with recomputed seven-condition gate")
    require(decision["best_training_constant"] == constant["selected"] and decision["conditional_test_acquired"] is False, "Decision constant or conditional-test state mismatch")
    require(decision["validation_role"] == "Second development use of observed July; not a fresh test", "Validation interpretation mismatch")
    complete = json.loads((OUT / "COMPLETE.json").read_text())
    status = "development_passed_fresh_pending" if all(criteria.values()) else "development_failed_gate_fresh_unacquired"
    require(complete["status"] == status and complete["conditional_test_acquired"] is False, "Completion status disagrees with gate")
    require(complete["new_validation_runs"] == 48 and complete["new_validation_intervals"] == 48*2016, "Advantage validation counts mismatch")
    require(not (ROOT / "data/expanded" / config["fresh_test"]["name"] / "market.csv").exists(), "Conditional August test data was acquired")
    return criteria, pairs, fixed_mean, iid, old


def main():
    config = json.loads((ROOT / "configs/advantage_selector.json").read_text())
    lock = json.loads((OUT / "design_lock.json").read_text())
    previous, spec, execution, model_lock, _ = check_artifact_locks(config, lock)
    require(config["experts"] == EXPERTS and config["learner_variants"] == ["adv_fqi", "adv_myopic", "adv_no_soc", "absolute_split"], "Advantage learner family order/settings changed")
    require(config["fqi_iterations"] == 24 and config["stream_trees"] == 32 and 2*config["stream_trees"] == config["forest"]["n_estimators"] == 64, "Tree budget/FQI settings changed")
    require(lock["conditional_test_acquired"] is False, "Conditional test is already marked acquired in design lock")
    require(sha(REF / "verification.json") == spec["source_hashes"]["reports/expert_selector/verification.json"], "Prior expert-selector verification is not among frozen source hashes")
    require(sha(REF / "training_data.npz") == lock["source_dataset_sha256"], "Prior transition data differs from locked design input")
    require(lock["source_model_lock_sha256"] == sha(REF / "model_lock.json"), "Prior model lock hash mismatch")
    # Keep the reserved August timestamps disjoint from all prior processed data.
    prior_timestamps = set()
    for item in lock["processed_exposure"]:
        source = read_csv(ROOT / item["path"], exact=True)
        prior_timestamps.update(pd.to_datetime(source.timestamp).astype(str))
    fresh = config["fresh_test"]
    fresh_all = pd.date_range(pd.Timestamp(fresh["start"])+pd.Timedelta(minutes=5), periods=fresh["days"]*288, freq="5min", tz="Etc/GMT-10")
    require(not (set(fresh_all.astype(str)) & prior_timestamps), "Conditional August window overlaps a prior processed timestamp")
    exclusion_record = str(lock["conditional_test_timestamp_exclusion"])
    require("expert_selector design lock" in exclusion_record and "unchanged" in exclusion_record, "Conditional test timestamp exclusion provenance missing")
    fresh_test = fresh_all[-7*288:]
    require(str(fresh_test[0]) == fresh["test_start"] and str(fresh_test[-1]) == fresh["test_end"], "Conditional test dates differ from frozen August dates")
    execution_time = pd.Timestamp(execution["frozen_at_utc"])
    require(execution_time >= pd.Timestamp(lock["frozen_at_utc"]), "Execution lock predates advantage design lock")
    require(pd.Timestamp(model_lock["frozen_at_utc"]) >= execution_time, "Model lock predates frozen execution sources")
    require(json.loads((OUT / "COMPLETE.json").read_text())["conditional_test_acquired"] is False, "August test was acquired before validation gate")
    counters = dict(refit_iterations=0, bellman_target_rows=0, scored_models_refit=0, myopic_models=0,
        absolute_split_diagnostics=0, first_update_diagnostic_seeds=0, first_update_adv_common_mse_sum=0.0,
        first_update_adv_advantage_mse_sum=0.0, first_update_absolute_mse_sum=0.0,
        centered_shift_invariance_checks=0, validation_trajectories=0, validation_intervals=0,
        validation_choices=0, validation_solver_rows=0)
    data, _first_predictions = verify_refits(config, counters)
    counters["absolute_split_seed_agreement"] = training_choice_agreement(config, counters)
    # Validate cached July forecasts and causal context using the already frozen market inputs.
    validation_context = config["validation"]
    prior_audit_config = json.loads((ROOT / "configs/expert_selector.json").read_text())
    previous_audit.verify_cached_forecast(prior_audit_config, validation_context)
    metrics, fixed, old_metrics = verify_validation(config, counters)
    criteria, paired, fixed_mean, iid, old_iid = verify_gate(config, metrics, fixed, old_metrics)
    require(json.loads((OUT / "COMPLETE.json").read_text())["unique_validation_solves"] == counters["validation_solver_rows"], "Completion validation solver count mismatch")
    result = dict(status="passed", promotion_criteria=criteria,
        best_training_constant=json.loads((REF / "best_constant.json").read_text())["selected"],
        validation_median_adv_iid_value_aud=float(iid.loc["adv_fqi"].net_value_aud.median()),
        fixed_iid_value_aud=fixed_mean.net_value_aud.to_dict(),
        median_paired_deltas_aud={name: float(values.median()) for name, values in paired.items()},
        old_fqi_median_iid_aud=float(old_iid.loc["fqi"].net_value_aud.median()),
        conditional_test_acquired=False, counters=counters,
        source_hashes=spec["source_hashes"], config_sha256=sha(ROOT/"configs/advantage_selector.json"),
        protocol_sha256=sha(ROOT/"docs/advantage_selector_protocol.md"), design_lock_sha256=sha(OUT/"design_lock.json"),
        run_spec_sha256=sha(OUT/"run_spec.json"), execution_lock_sha256=sha(OUT/"execution_lock.json"),
        model_lock_sha256=sha(OUT/"model_lock.json"), previous_verification_status=previous["status"],
        previous_verification_sha256=sha(REF/"verification.json"),
        verifier_sha256=sha(Path(__file__)))
    (OUT / "verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        raise
