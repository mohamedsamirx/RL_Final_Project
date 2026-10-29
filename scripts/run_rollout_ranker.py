"""Train one frozen pairwise study and replay the observed July development week."""

from pathlib import Path
import hashlib
import json
import platform
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
from solar_bidding.model import Battery
from reserve_validation_core import Planner
from run_expert_selector import load_block, rollout
from run_policy_tail import seed_planner_cache
from rollout_ranker_core import PAIRS, VARIANTS, pair_dataset, fit_ranker
from expert_selector_core import EXPERTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/rollout_ranker"
REF = ROOT / "reports/expert_selector"
TAIL = ROOT / "reports/training_tail"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_training(c):
    """Join local state identifiers within weeks; retain original global indices."""
    features, q24, m1, weights, metadata = [], [], [], [], []
    global_offset = 0
    for block in c["train_windows"]:
        week = block["name"]
        source = REF / "training" / week / "dataset.npz"
        with np.load(source) as z:
            X, weight, origin, energy = [
                z[key].copy() for key in ("X", "weight", "origin", "energy")
            ]
        candidate = pd.read_csv(
            TAIL / week / "candidates.csv", float_precision="round_trip"
        )
        if candidate.duplicated(["state_id", "expert"]).any():
            raise ValueError("Duplicate local candidate key")
        states = np.sort(candidate.state_id.unique())
        expected = np.flatnonzero(origin <= 6048 + 1992)
        if not np.array_equal(states, expected):
            raise ValueError(
                "Eligible label states do not match frozen training sample"
            )
        if set(candidate.expert) != set(EXPERTS) or len(candidate) != 4 * len(states):
            raise ValueError("Incomplete expert label grid")
        frame = pd.read_csv(ROOT / block["market"], usecols=["timestamp"])
        features.append(X[states])
        weights.append(weight[states])
        for target, output in [("Q24", q24), ("M1", m1)]:
            output.append(
                candidate.pivot(index="state_id", columns="expert", values=target)
                .loc[states, EXPERTS]
                .to_numpy()
            )
        metadata.extend(
            dict(
                week=week,
                state_id=int(s),
                global_index=int(global_offset + s),
                decision_index=int(origin[s]),
                energy_mwh=float(energy[s]),
                timestamp=str(frame.timestamp.iloc[int(origin[s])]),
                weight=float(weight[s]),
            )
            for s in states
        )
        global_offset += len(X)
    return dict(
        X=np.concatenate(features),
        Q24=np.concatenate(q24),
        M1=np.concatenate(m1),
        weight=np.concatenate(weights),
    ), pd.DataFrame(metadata)


def prepare_pairs(data, metadata, c, variant):
    keep = np.ones(len(metadata), dtype=bool)
    if variant == "q24_gap_no_june26":
        keep &= ~metadata.timestamp.str.startswith(
            c["excluded_training_date"]
        ).to_numpy()
    indices = np.flatnonzero(keep)
    target = "M1" if variant == "m1_gap" else "Q24"
    pairs = pair_dataset(
        data["X"][keep],
        data[target][keep],
        data["weight"][keep],
        gap_weighted=variant != "q24_ipw",
        tolerance=c["pair_tolerance_aud"],
    )
    pairs["eligible_state_index"] = indices[pairs["state_index"]]
    return pairs


def decide(metrics, c):
    iid = (
        metrics[metrics.case != "none"]
        .groupby(["variant", "seed"])
        .mean(numeric_only=True)
    )
    fixed = pd.read_csv(REF / "validation_baselines.csv")
    fixed = fixed[fixed.case != "none"].groupby("expert").mean(numeric_only=True)
    constant = json.loads((REF / "best_constant.json").read_text())["selected"]
    primary = iid.loc["q24_gap"].net_value_aud
    paired = {}
    for label, path, variant in [
        ("old_fqi", REF / "validation_metrics.csv", "fqi"),
        ("adv", ROOT / "reports/advantage_selector/validation_metrics.csv", "adv_fqi"),
    ]:
        other = pd.read_csv(path)
        other = (
            other[other.case != "none"]
            .groupby(["variant", "seed"])
            .mean(numeric_only=True)
        )
        paired[label] = (primary - other.loc[variant].net_value_aud).to_dict()
    for variant in ["q24_ipw", "m1_gap"]:
        paired[variant] = (primary - iid.loc[variant].net_value_aud).to_dict()
    criteria = dict(
        median_primary_exceeds_every_fixed=bool(
            primary.median() > fixed.net_value_aud.max()
        ),
        at_least_two_seeds_exceed_train_constant=bool(
            (primary > fixed.loc[constant, "net_value_aud"]).sum() >= 2
        ),
        median_daily_cvar_no_worse_than_constant=bool(
            iid.loc["q24_gap"].daily_cvar_loss_75_aud.median()
            <= fixed.loc[constant, "daily_cvar_loss_75_aud"]
        ),
    )
    criteria.update(
        {
            f"median_paired_minus_{key}_positive": bool(
                np.median(list(values.values())) > 0
            )
            for key, values in paired.items()
        }
    )
    return dict(
        criteria=criteria,
        promote=all(criteria.values()),
        paired_iid_deltas_aud=paired,
        median_primary_iid_value_aud=float(primary.median()),
        best_training_constant=constant,
        conditional_test_acquired=False,
        validation_role="Reused observed July development week; not a fresh test",
    )


def validate(c):
    frame, points, previous_q, terminal, paths, context, _ = load_block(c["validation"])
    planner = Planner(Battery(**c["battery"]), points, previous_q, 6048, terminal)
    seed_planner_cache(
        planner, ROOT / "reports/advantage_selector/validation/planning_solver.csv"
    )
    folder = OUT / "validation"
    folder.mkdir()
    rows = []
    for variant in c["learner_variants"]:
        for seed in c["learner_seeds"]:
            model = joblib.load(OUT / "models" / f"{variant}_{seed}.joblib")
            for case in paths.columns[1:]:
                tr, daily, queries, choices, metric = rollout(
                    frame, c, planner, context, terminal, paths[case].to_numpy(), model
                )
                stem = f"{variant}_{seed}_{case}"
                for name, value in [
                    ("trajectory", tr),
                    ("daily", daily),
                    ("queries", queries),
                    ("choices", choices),
                ]:
                    value.to_csv(folder / f"{stem}_{name}.csv", index=False)
                rows.append(dict(variant=variant, seed=seed, case=case, **metric))
                pd.DataFrame(rows).to_csv(OUT / "validation_metrics.csv", index=False)
                pd.DataFrame(planner.rows).to_csv(
                    folder / "planning_solver.csv", index=False
                )
                print("VALIDATION", len(rows), 48, stem, flush=True)
    decision = decide(pd.DataFrame(rows), c)
    write(OUT / "decision.json", decision)
    write(
        OUT / "COMPLETE.json",
        dict(
            status="development_passed_fresh_pending"
            if decision["promote"]
            else "development_failed_gate_fresh_unacquired",
            new_validation_runs=48,
            new_validation_intervals=96768,
            conditional_test_acquired=False,
        ),
    )


def main():
    c = json.loads((ROOT / "configs/rollout_ranker.json").read_text())
    lock = json.loads((OUT / "design_lock.json").read_text())
    for path, sha in lock["source_hashes"].items():
        assert digest(ROOT / path) == sha, path
    if (OUT / "run_spec.json").exists():
        raise RuntimeError("Existing study preserved; no overwrite or silent resume")
    assert tuple(c["learner_variants"]) == VARIANTS
    assert not (
        ROOT / "data/expanded" / c["fresh_test"]["name"] / "market.csv"
    ).exists()
    write(
        OUT / "validation_schema.json",
        dict(
            legacy_columns="q_0,q_1,q_2,q_3",
            semantics="Dimensionless soft Borda scores (sum of three pair win probabilities), not Q values or calibrated probabilities",
            score_gap="Dimensionless difference of largest two soft Borda scores",
        ),
    )
    data, metadata = load_training(c)
    (OUT / "pairs").mkdir()
    (OUT / "models").mkdir()
    np.savez_compressed(OUT / "training_states.npz", **data)
    metadata.to_csv(OUT / "training_states.csv", index=False)
    pair_paths = []
    for variant in VARIANTS:
        pairs = prepare_pairs(data, metadata, c, variant)
        path = OUT / "pairs" / f"{variant}.npz"
        np.savez_compressed(path, **pairs)
        pair_paths.append(path)
    write(
        OUT / "pair_data_lock.json",
        dict(
            source_hashes={
                str(p.relative_to(ROOT)): digest(p)
                for p in [
                    OUT / "training_states.npz",
                    OUT / "training_states.csv",
                    *pair_paths,
                ]
            },
            pair_ids=[list(p) for p in PAIRS],
        ),
    )
    write(
        OUT / "run_spec.json",
        dict(
            config=c,
            source_hashes=lock["source_hashes"],
            pair_data_lock_sha256=digest(OUT / "pair_data_lock.json"),
            environment=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                pandas=pd.__version__,
                sklearn=sklearn.__version__,
            ),
        ),
    )
    write(
        OUT / "execution_lock.json",
        dict(
            spec_sha256=digest(OUT / "run_spec.json"),
            frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ),
    )
    model_metadata = {}
    for variant in VARIANTS:
        with np.load(OUT / "pairs" / f"{variant}.npz") as z:
            pairs = {key: z[key].copy() for key in z.files}
        for seed in c["learner_seeds"]:
            model = fit_ranker(pairs, c["forest"], seed)
            joblib.dump(model, OUT / "models" / f"{variant}_{seed}.joblib", compress=3)
            model_metadata[f"{variant}_{seed}"] = dict(
                forest_params=model.forest.get_params(deep=True),
                pair_examples=len(pairs["y"]),
                feature_count=int(model.forest.n_features_in_),
            )
            print("FIT", variant, seed, flush=True)
    write(
        OUT / "model_lock.json",
        dict(
            model_metadata=model_metadata,
            model_hashes={
                str(p.relative_to(ROOT)): digest(p)
                for p in sorted((OUT / "models").iterdir())
            },
            frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ),
    )
    validate(c)


if __name__ == "__main__":
    main()
