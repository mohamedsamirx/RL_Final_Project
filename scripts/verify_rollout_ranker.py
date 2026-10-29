"""Independent source, pair construction, deterministic refit and physical replay audit."""

from pathlib import Path
from itertools import combinations
import hashlib
import json
import sys
import traceback
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import verify_expert_selector as previous_audit  # noqa: E402
from expert_selector_core import EXPERTS, greedy_choice, causal_context  # noqa: E402
from run_expert_selector import load_block  # noqa: E402

OUT = ROOT / "reports/rollout_ranker"
REF = ROOT / "reports/expert_selector"
START = 6048
PAIRS = tuple(combinations(range(4), 2))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, atol=3e-7, rtol=1e-9):
    require(
        np.allclose(
            np.asarray(actual, float),
            np.asarray(expected, float),
            atol=atol,
            rtol=rtol,
            equal_nan=False,
        ),
        message,
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path, exact=False):
    return pd.read_csv(path, float_precision="round_trip" if exact else None)


def independent_scores(model, x):
    x = np.asarray(x, float)
    forest = model.forest
    scores = np.zeros((len(x), 4))
    for pair_id, (i, j) in enumerate(PAIRS):
        identity = np.zeros((len(x), 6))
        identity[:, pair_id] = 1
        proba = forest.predict_proba(np.column_stack([x, identity]))
        if 1 in forest.classes_:
            p = proba[:, np.flatnonzero(forest.classes_ == 1)[0]]
        else:
            p = np.zeros(len(x))
        scores[:, i] += p
        scores[:, j] += 1 - p
    close(
        scores.sum(axis=1),
        np.full(len(x), 6.0),
        "Borda mass mismatch",
        atol=2e-14,
        rtol=0,
    )
    require(((scores >= 0) & (scores <= 3)).all(), "Borda scores out of range")
    close(
        model.predict(x),
        scores,
        "Saved wrapper differs from independent pairwise inference",
        atol=2e-14,
        rtol=0,
    )
    return scores


def reconstruct_training(c):
    pieces = {key: [] for key in ("X", "weight", "Q24", "M1")}
    meta, offset = [], 0
    for block in c["train_windows"]:
        name = block["name"]
        with np.load(REF / "training" / name / "dataset.npz") as z:
            x, w, t, energy = [z[k].copy() for k in ("X", "weight", "origin", "energy")]
        state = read_csv(
            ROOT / "reports/training_tail" / name / "state_scores.csv", exact=True
        )
        candidate = read_csv(
            ROOT / "reports/training_tail" / name / "candidates.csv", exact=True
        )
        indices = np.flatnonzero(t <= START + 1992)
        require(
            np.array_equal(state.state_id.to_numpy(), indices),
            f"{name}: eligible state sequence",
        )
        require(
            not candidate.duplicated(["state_id", "expert"]).any(),
            f"{name}: duplicate labels",
        )
        require(
            len(candidate) == len(indices) * 4
            and set(candidate.expert) == set(EXPERTS),
            f"{name}: label grid",
        )
        frame, points, _, terminal, _, context, _ = load_block(block)
        rebuilt = np.column_stack(
            [
                energy[indices] / c["battery"]["capacity_mwh"],
                context[t[indices] - START],
            ]
        )
        close(
            x[indices],
            rebuilt,
            f"{name}: causal feature reconstruction",
            atol=0,
            rtol=0,
        )
        close(
            state.decision_index,
            t[indices],
            f"{name}: decision mapping",
            atol=0,
            rtol=0,
        )
        close(
            state.energy_mwh,
            energy[indices],
            f"{name}: inventory mapping",
            atol=0,
            rtol=0,
        )
        close(state.weight, w[indices], f"{name}: weight mapping", atol=0, rtol=0)
        require(
            np.array_equal(
                pd.to_datetime(state.timestamp).astype(str),
                frame.timestamp.iloc[t[indices]].astype(str),
            ),
            f"{name}: timestamp mapping",
        )
        for local in (0, len(indices) // 2, len(indices) - 1):
            decision = int(t[indices[local]])
            changed = frame.copy()
            changed.loc[decision:, ["RRP", "RAISE6SECRRP", "solar_mw"]] = [
                8765.0,
                4321.0,
                19.0,
            ]
            altered, _ = causal_context(
                changed,
                points[decision - START : decision - START + 1],
                decision,
                terminal,
            )
            close(
                altered[0],
                context[decision - START],
                f"{name}: hindsight leakage under perturbation",
                atol=0,
                rtol=0,
            )
        pieces["X"].append(x[indices])
        pieces["weight"].append(w[indices])
        for key in ("Q24", "M1"):
            table = candidate.pivot(index="state_id", columns="expert", values=key).loc[
                indices, EXPERTS
            ]
            pieces[key].append(table.to_numpy())
        meta.extend(
            dict(
                week=name,
                state_id=int(k),
                global_index=int(offset + k),
                decision_index=int(t[k]),
                energy_mwh=float(energy[k]),
                timestamp=str(frame.timestamp.iloc[t[k]]),
                weight=float(w[k]),
            )
            for k in indices
        )
        offset += len(x)
    data = {key: np.concatenate(value) for key, value in pieces.items()}
    savedmeta = read_csv(OUT / "training_states.csv", exact=True)
    require(savedmeta.equals(pd.DataFrame(meta)), "Training metadata mapping differs")
    with np.load(OUT / "training_states.npz") as z:
        require(set(z.files) == set(data), "Training state array schema")
        for key, value in data.items():
            close(z[key], value, f"Training {key} differs", atol=0, rtol=0)
    return data, savedmeta


def reconstruct_pairs(data, meta, c, variant):
    keep = np.ones(len(meta), bool)
    if variant == "q24_gap_no_june26":
        keep = np.array(
            [pd.Timestamp(t).date().isoformat() != "2025-06-26" for t in meta.timestamp]
        )
        require(keep.sum() < len(keep), "Cluster ablation omitted no states")
    eligible = np.flatnonzero(keep)
    target = data["M1" if variant == "m1_gap" else "Q24"][keep]
    x, ipw = data["X"][keep], data["weight"][keep]
    columns = {
        key: []
        for key in (
            "X",
            "y",
            "weight",
            "state_index",
            "pair_id",
            "eligible_state_index",
        )
    }
    for pair_id, (i, j) in enumerate(PAIRS):
        diff = target[:, i] - target[:, j]
        rows = np.flatnonzero(abs(diff) > 1e-6)
        identity = np.zeros((len(rows), 6))
        identity[:, pair_id] = 1
        columns["X"].append(np.column_stack([x[rows], identity]))
        columns["y"].append((diff[rows] > 0).astype(np.int8))
        columns["weight"].append(
            ipw[rows] * (1.0 if variant == "q24_ipw" else abs(diff[rows]))
        )
        columns["state_index"].append(rows)
        columns["pair_id"].append(np.full(len(rows), pair_id, dtype=np.int8))
        columns["eligible_state_index"].append(eligible[rows])
    result = {key: np.concatenate(value) for key, value in columns.items()}
    result["weight"] /= result["weight"].mean()
    with np.load(OUT / "pairs" / f"{variant}.npz") as z:
        require(set(z.files) == set(result), f"{variant}: pair schema")
        for key, value in result.items():
            close(z[key], value, f"{variant}: pair {key} differs", atol=0, rtol=0)
    return result


def verify_fits(c, counters):
    data, meta = reconstruct_training(c)
    counters["training_states"] = len(meta)
    for variant in c["learner_variants"]:
        pairs = reconstruct_pairs(data, meta, c, variant)
        counters["pair_rows"][variant] = len(pairs["y"])
        for seed in c["learner_seeds"]:
            saved = joblib.load(OUT / "models" / f"{variant}_{seed}.joblib")
            forest = saved.forest
            metadata = json.loads((OUT / "model_lock.json").read_text())[
                "model_metadata"
            ][f"{variant}_{seed}"]
            require(
                metadata["forest_params"] == forest.get_params(deep=True),
                "Full classifier parameter record differs",
            )
            require(
                metadata["pair_examples"] == len(pairs["y"])
                and metadata["feature_count"] == data["X"].shape[1] + 6,
                "Model training-size metadata differs",
            )
            for key, value in c["forest"].items():
                require(
                    forest.get_params()[key] == value,
                    f"{variant}/{seed}: forest budget {key}",
                )
            require(
                forest.random_state == seed
                and forest.n_features_in_ == data["X"].shape[1] + 6,
                f"{variant}/{seed}: seed/features",
            )
            refit = ExtraTreesClassifier(**c["forest"], random_state=seed)
            refit.fit(pairs["X"], pairs["y"], sample_weight=pairs["weight"])
            require(len(forest.estimators_) == 64, "Tree count mismatch")
            require(
                np.array_equal(forest.classes_, refit.classes_), "Class order mismatch"
            )
            for before, after in zip(forest.estimators_, refit.estimators_):
                require(
                    np.array_equal(
                        before.tree_.__getstate__()["nodes"],
                        after.tree_.__getstate__()["nodes"],
                    ),
                    f"{variant}/{seed}: deterministic tree nodes differ",
                )
                require(
                    np.array_equal(before.tree_.value, after.tree_.value),
                    f"{variant}/{seed}: deterministic tree values differ",
                )
            independent_scores(saved, data["X"])
            counters["refit_models"] += 1
    return data, meta


def verify_validation(config, counters):
    block = config["validation"]
    frame, points, previous_q, terminal, paths, context, _ = load_block(block)
    battery = previous_audit.Battery(**config["battery"])
    expected_cases = ["none", *[f"iid_{seed}" for seed in config["activation_seeds"]]]
    require(
        paths.columns[1:].tolist() == expected_cases,
        "July activation case order/schema mismatch",
    )
    require(
        np.array_equal(
            paths.timestamp.astype(str), frame.timestamp.iloc[START:].astype(str)
        ),
        "July activation timestamps differ from frozen source",
    )
    validation_dir = OUT / "validation"
    solver = read_csv(validation_dir / "planning_solver.csv", exact=True)
    solver_cert = previous_audit.verify_solver_bank(
        solver, frame, points, terminal, battery, "rollout ranker July validation"
    )
    metrics = read_csv(OUT / "validation_metrics.csv", exact=True)
    expected_rows = {
        (variant, seed, case)
        for variant in config["learner_variants"]
        for seed in config["learner_seeds"]
        for case in expected_cases
    }
    require(
        len(metrics) == 48
        and set(zip(metrics.variant, metrics.seed, metrics.case)) == expected_rows,
        "Rollout ranker validation cell set mismatch",
    )
    old_metrics = read_csv(REF / "validation_metrics.csv", exact=True)
    fixed = read_csv(REF / "validation_baselines.csv", exact=True)
    old_run = read_csv(REF / "validation_metrics.csv", exact=True)
    require(
        len(old_run) == 36 and len(fixed) == 16,
        "Old July comparison tables have unexpected size",
    )
    # Recompute old fixed-expert summaries from their pre-existing trajectories;
    # earlier validation files remain part of the locked reference package.
    for expert in EXPERTS:
        for case in expected_cases:
            row = fixed[(fixed.expert == expert) & (fixed.case == case)]
            require(len(row) == 1, f"Old fixed validation row missing: {expert} {case}")
            source_case = "none" if expert == "energy_only" else case
            source = ROOT / str(row.iloc[0].source)
            require(
                source.is_file()
                and source.name == f"{expert}_{source_case}_trajectory.csv",
                f"Old fixed validation source mismatch: {expert} {case}",
            )
            _, summary = previous_audit.summarize_trajectory(
                read_csv(source, exact=True), terminal, battery
            )
            previous_audit.compare_summary(
                row.iloc[0], summary, f"old fixed validation {expert} {case}"
            )

    bank = read_csv(
        ROOT / "reports/advantage_selector/validation/planning_solver.csv", exact=True
    )
    require(len(solver) >= len(bank), "Seeded bank shortened")
    require(solver.iloc[: len(bank)].equals(bank), "Seeded bank differs")
    cache = {
        (
            int(r.decision_index),
            str(r.energy_hex),
            float(r.reserve_limit).hex(),
            str(r.variant),
        ): int(r.solve_id)
        for r in bank.itertuples(index=False)
    }
    first_ids, used_ids = [], set()
    for variant in config["learner_variants"]:
        for seed in config["learner_seeds"]:
            model = joblib.load(OUT / "models" / f"{variant}_{seed}.joblib")
            for case in expected_cases:
                stem = f"{variant}_{seed}_{case}"
                trajectory = read_csv(
                    validation_dir / f"{stem}_trajectory.csv", exact=True
                )
                daily = read_csv(validation_dir / f"{stem}_daily.csv", exact=True)
                queries = read_csv(validation_dir / f"{stem}_queries.csv", exact=True)
                choices = read_csv(validation_dir / f"{stem}_choices.csv", exact=True)
                activation = paths[case].to_numpy(dtype=float)
                require(
                    len(trajectory) == len(queries) == len(choices) == 2016
                    and len(daily) == 7,
                    f"Validation trajectory/choice lengths invalid: {stem}",
                )
                x = np.column_stack(
                    [
                        choices.energy_mwh.to_numpy(dtype=float)
                        / config["battery"]["capacity_mwh"],
                        context,
                    ]
                )
                if variant == "adv_no_soc":
                    x = x[:, 1:]
                scores = independent_scores(model, x)
                selected = [greedy_choice(row) for row in scores]
                expected_experts = [EXPERTS[i] for i in selected]
                require(
                    choices.expert.tolist() == expected_experts
                    and queries.expert.tolist() == expected_experts,
                    f"Policy expert selection mismatch: {stem}",
                )
                close(
                    choices[[f"q_{i}" for i in range(4)]].to_numpy(dtype=float),
                    scores,
                    f"Recorded Q scores mismatch: {stem}",
                    atol=2e-9,
                )
                sorted_scores = np.sort(scores, axis=1)
                close(
                    choices.score_gap.to_numpy(dtype=float),
                    sorted_scores[:, -1] - sorted_scores[:, -2],
                    f"Score gaps mismatch: {stem}",
                )
                close(
                    choices.decision_index.to_numpy(),
                    START + np.arange(2016),
                    f"Choice time indices mismatch: {stem}",
                    atol=0,
                )
                close(
                    choices.energy_mwh.to_numpy(),
                    queries.energy_mwh.to_numpy(),
                    f"Choice and query SOC mismatch: {stem}",
                    atol=0,
                )
                for j, qr in enumerate(queries.itertuples(index=False)):
                    require(
                        float(qr.energy_mwh).hex() == str(qr.energy_hex),
                        f"Exact SOC hex mismatch: {stem} row {j}",
                    )
                    limit = (
                        4.0 if qr.expert in ("joint_nominal", "q_persistence") else 0.0
                    )
                    forecast_variant = (
                        "persistence" if qr.expert == "q_persistence" else "original"
                    )
                    key = (
                        int(qr.decision_index),
                        str(qr.energy_hex),
                        float(limit).hex(),
                        forecast_variant,
                    )
                    cache_hit = key in cache
                    expected_id = cache[key] if cache_hit else int(qr.solve_id)
                    require(
                        bool(qr.cache_hit) == cache_hit
                        and int(qr.solve_id) == expected_id,
                        f"Validation cache identity mismatch: {stem} row {j}",
                    )
                    if not cache_hit:
                        cache[key] = int(qr.solve_id)
                        first_ids.append(int(qr.solve_id))
                    used_ids.add(int(qr.solve_id))
                    solver_row = solver.iloc[int(qr.solve_id)]
                    require(
                        int(solver_row.decision_index) == int(qr.decision_index)
                        and solver_row.energy_hex == qr.energy_hex
                        and solver_row.variant == forecast_variant
                        and float(solver_row.reserve_limit) == limit,
                        f"Validation solver key mismatch: {stem} row {j}",
                    )
                previous_audit.verify_recorded_trajectory(
                    frame,
                    START,
                    trajectory,
                    queries,
                    solver,
                    battery,
                    activation,
                    "persistence",
                    f"rollout ranker validation {stem}",
                    fixed_filter=True,
                    points=points,
                    terminal=terminal,
                    probability=config["activation_probability"],
                )
                expected_daily, summary = previous_audit.summarize_trajectory(
                    trajectory, terminal, battery
                )
                daily_cols = [
                    "cash_aud",
                    "inventory_mark_aud",
                    "passive_solar_aud",
                    "net_value_aud",
                    "incremental_value_aud",
                ]
                close(
                    daily[daily_cols].to_numpy(),
                    expected_daily[daily_cols].to_numpy(),
                    f"Daily summary mismatch: {stem}",
                )
                row = metrics[
                    (metrics.variant == variant)
                    & (metrics.seed == seed)
                    & (metrics.case == case)
                ]
                require(len(row) == 1, f"Validation metric missing: {stem}")
                previous_audit.compare_summary(
                    row.iloc[0], summary, f"rollout ranker validation {stem}"
                )
                require(
                    int(row.iloc[0].requested_full_intervals) == int(activation.sum()),
                    f"Activation request count mismatch: {stem}",
                )
                require(
                    int(row.iloc[0].switches)
                    == sum(
                        a != b
                        for a, b in zip(expected_experts[1:], expected_experts[:-1])
                    ),
                    f"Switch count mismatch: {stem}",
                )
                require(
                    int(row.iloc[0].new_solves)
                    == int((~queries.cache_hit.astype(bool)).sum()),
                    f"New solve count mismatch: {stem}",
                )
                counters["validation_trajectories"] += 1
                counters["validation_intervals"] += len(trajectory)
                counters["validation_choices"] += len(choices)
    require(
        first_ids == list(range(len(bank), len(solver)))
        and set(range(len(bank), len(solver))).issubset(used_ids),
        "Validation solver identities are not fully referenced in first-use order",
    )
    counters["validation_solver_rows"] += len(solver)
    counters["max_validation_relative_gap"] = solver_cert["max_relative_gap"]
    return metrics, fixed, old_metrics


def verify_gate(c, metrics, fixed, old_metrics):
    iid = (
        metrics[metrics.case != "none"]
        .groupby(["variant", "seed"])
        .mean(numeric_only=True)
    )
    fixed_iid = fixed[fixed.case != "none"].groupby("expert").mean(numeric_only=True)
    old = (
        old_metrics[old_metrics.case != "none"]
        .groupby(["variant", "seed"])
        .mean(numeric_only=True)
    )
    adv = read_csv(
        ROOT / "reports/advantage_selector/validation_metrics.csv", exact=True
    )
    adv = adv[adv.case != "none"].groupby(["variant", "seed"]).mean(numeric_only=True)
    constant = json.loads((REF / "best_constant.json").read_text())
    require(constant["validation_used"] is False, "Training constant used validation")
    primary = iid.loc["q24_gap"].net_value_aud
    paired = dict(
        old_fqi=primary - old.loc["fqi"].net_value_aud,
        adv=primary - adv.loc["adv_fqi"].net_value_aud,
        q24_ipw=primary - iid.loc["q24_ipw"].net_value_aud,
        m1_gap=primary - iid.loc["m1_gap"].net_value_aud,
    )
    criteria = dict(
        median_primary_exceeds_every_fixed=bool(
            primary.median() > fixed_iid.net_value_aud.max()
        ),
        at_least_two_seeds_exceed_train_constant=bool(
            (primary > fixed_iid.loc[constant["selected"], "net_value_aud"]).sum() >= 2
        ),
        median_daily_cvar_no_worse_than_constant=bool(
            iid.loc["q24_gap"].daily_cvar_loss_75_aud.median()
            <= fixed_iid.loc[constant["selected"], "daily_cvar_loss_75_aud"]
        ),
    )
    criteria.update(
        {
            f"median_paired_minus_{key}_positive": bool(value.median() > 0)
            for key, value in paired.items()
        }
    )
    decision = json.loads((OUT / "decision.json").read_text())
    require(
        decision["criteria"] == criteria
        and decision["promote"] is all(criteria.values()),
        "Promotion gate differs",
    )
    require(
        decision["best_training_constant"] == constant["selected"],
        "Gate constant differs",
    )
    close(
        decision["median_primary_iid_value_aud"], primary.median(), "Gate value differs"
    )
    for key, value in paired.items():
        for seed, delta in value.items():
            close(
                decision["paired_iid_deltas_aud"][key][str(seed)],
                delta,
                "Paired gate delta differs",
            )
    require(
        decision["conditional_test_acquired"] is False
        and decision["validation_role"]
        == "Reused observed July development week; not a fresh test",
        "Development evidence boundary changed",
    )
    complete = json.loads((OUT / "COMPLETE.json").read_text())
    expected = (
        "development_passed_fresh_pending"
        if all(criteria.values())
        else "development_failed_gate_fresh_unacquired"
    )
    require(
        complete["status"] == expected
        and complete["conditional_test_acquired"] is False,
        "Completion gate boundary changed",
    )
    require(
        complete["new_validation_runs"] == 48
        and complete["new_validation_intervals"] == 96768,
        "Replay count changed",
    )
    require(
        not (ROOT / "data/expanded" / c["fresh_test"]["name"] / "market.csv").exists(),
        "Reserved August data acquired",
    )
    return criteria


def check_locks(c):
    design = json.loads((OUT / "design_lock.json").read_text())
    spec = json.loads((OUT / "run_spec.json").read_text())
    execution = json.loads((OUT / "execution_lock.json").read_text())
    require(
        spec["config"] == c and spec["source_hashes"] == design["source_hashes"],
        "Design/runtime lock mismatch",
    )
    require(
        sha(OUT / "run_spec.json") == execution["spec_sha256"],
        "Execution lock mismatch",
    )
    for relative, digest in spec["source_hashes"].items():
        require(sha(ROOT / relative) == digest, f"Frozen source changed: {relative}")
    pairs = json.loads((OUT / "pair_data_lock.json").read_text())
    require(
        sha(OUT / "pair_data_lock.json") == spec["pair_data_lock_sha256"],
        "Prefit pair lock changed",
    )
    require(
        pairs["pair_ids"] == [list(pair) for pair in PAIRS], "Pair ID order changed"
    )
    for relative, digest in pairs["source_hashes"].items():
        require(
            sha(ROOT / relative) == digest, f"Prefit pair artifact changed: {relative}"
        )
    models = json.loads((OUT / "model_lock.json").read_text())
    expected = {
        str((OUT / "models" / f"{v}_{s}.joblib").relative_to(ROOT))
        for v in c["learner_variants"]
        for s in c["learner_seeds"]
    }
    require(set(models["model_hashes"]) == expected, "Model artifact set mismatch")
    for relative, digest in models["model_hashes"].items():
        require(sha(ROOT / relative) == digest, f"Frozen model changed: {relative}")
    require(
        pd.Timestamp(models["frozen_utc"]) >= pd.Timestamp(execution["frozen_utc"]),
        "Model lock predates prefit source lock",
    )
    require(
        c["pair_tolerance_aud"] == 1e-6 and c["excluded_training_date"] == "2025-06-26",
        "Target or cluster lock changed",
    )
    require(
        tuple(c["learner_variants"])
        == ("q24_gap", "q24_ipw", "m1_gap", "q24_gap_no_june26")
        and c["learner_seeds"] == [42, 43, 44],
        "Model family changed",
    )
    for folder in ("expert_selector", "advantage_selector", "training_tail"):
        require(
            json.loads((ROOT / "reports" / folder / "verification.json").read_text())[
                "status"
            ]
            == "passed",
            f"Prerequisite audit {folder} not passed",
        )


def main():
    c = json.loads((ROOT / "configs/rollout_ranker.json").read_text())
    check_locks(c)
    counters = dict(
        refit_models=0,
        pair_rows={},
        validation_trajectories=0,
        validation_intervals=0,
        validation_choices=0,
        validation_solver_rows=0,
    )
    verify_fits(c, counters)
    metrics, fixed, old = verify_validation(c, counters)
    criteria = verify_gate(c, metrics, fixed, old)
    record = dict(
        status="passed",
        scope="Independent source and row joins, causal observation perturbations, pair targets and weights, exact deterministic forest refits, seeded planning cache, solver certificates and physical replay accounting",
        verifier_sha256=sha(Path(__file__)),
        run_spec_sha256=sha(OUT / "run_spec.json"),
        model_lock_sha256=sha(OUT / "model_lock.json"),
        criteria=criteria,
        counters=counters,
        conditional_test_acquired=False,
    )
    (OUT / "verification.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
