"""Retrospective dependency and independent sanity audit; never rewrites old locks."""

from pathlib import Path
import hashlib
import json
import subprocess
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/training_tail_reaudit_2026_10_29"
HISTORICAL_COMMIT = "1fad479"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stratum_origin_semantics(states, strata):
    """Compare full-grid origin materiality with materiality inside each stratum."""
    keys = ["week", "decision_index"]
    origins = states.groupby(keys).agg(
        material=("material", "any"), weight=("weight", "first")
    )
    records = []
    for name, mask in strata.items():
        restricted = (
            states.loc[mask].groupby(keys).agg(within_material=("material", "any"))
        )
        joined = restricted.join(origins, how="left", validate="one_to_one")
        total = float(joined.weight.sum())
        legacy = float(joined.loc[joined.material, "weight"].sum())
        within = float(joined.loc[joined.within_material, "weight"].sum())
        records.append(
            dict(
                stratum=name,
                origins=len(joined),
                origin_weight_denominator=total,
                legacy_any_soc_material_origin_numerator=legacy,
                within_stratum_material_origin_numerator=within,
                legacy_any_soc_material_origin_fraction=legacy / total
                if total
                else None,
                within_stratum_material_origin_fraction=within / total
                if total
                else None,
            )
        )
    return pd.DataFrame(records)


def main():
    study = ROOT / "reports/training_tail"
    spec = json.loads((study / "spec.json").read_text())
    for name, expected in spec["sources"].items():
        assert digest((ROOT / name).read_bytes()) == expected, name
    dependency = "scripts/advantage_selector_core.py"
    current = (ROOT / dependency).read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{HISTORICAL_COMMIT}:{dependency}"], cwd=ROOT
    )
    prior_spec_path = "reports/advantage_selector/run_spec.json"
    prior_bytes = (ROOT / prior_spec_path).read_bytes()
    committed_prior = subprocess.check_output(
        ["git", "show", f"{HISTORICAL_COMMIT}:{prior_spec_path}"], cwd=ROOT
    )
    assert prior_bytes == committed_prior
    prior = json.loads(prior_bytes)
    assert digest(current) == digest(committed) == prior["source_hashes"][dependency]
    config = json.loads((ROOT / "reports/expert_selector/run_spec.json").read_text())[
        "config"
    ]
    states = []
    weeks = []
    for block in config["train_windows"]:
        name = block["name"]
        with np.load(
            ROOT / "reports/expert_selector/training" / name / "dataset.npz"
        ) as data:
            x = data["X"].copy()
            assert x.shape[1] == 33 and np.isfinite(x).all()
            assert np.array_equal(np.unique(data["energy"]), config["energy_grid_mwh"])
        for seed in config["learner_seeds"]:
            model = joblib.load(
                ROOT / f"reports/advantage_selector/models/adv_fqi_{seed}.joblib"
            )
            first, second = model.first.predict(x), model.second.predict(x)
            direct = first[:, None] + second - second.mean(axis=1, keepdims=True)
            prediction = model.predict(x)
            assert prediction.shape == (len(x), 4) and np.array_equal(
                prediction, direct
            )
        state = pd.read_csv(
            study / name / "state_scores.csv", float_precision="round_trip"
        )
        state["week"] = name
        states.append(state)
        steps = pd.read_csv(
            study / name / "tail_steps.csv", float_precision="round_trip"
        )
        solver = pd.read_csv(study / name / "solver.csv", float_precision="round_trip")
        actions = solver.set_index("solve_id").loc[steps.solver_id]
        b = config["battery"]
        charge, discharge, reserve = (
            actions[f"control_{j}"].to_numpy() for j in (0, 1, 5)
        )
        nominal = (
            steps.energy_before_mwh.to_numpy()
            + b["eta_charge"] * charge / 12
            - discharge / (12 * b["eta_discharge"])
        )
        full = nominal - reserve / (12 * b["eta_discharge"])
        connection = b["connection_mw"] - (steps.base_export_mw.to_numpy() + reserve)
        power = b["power_mw"] - discharge - reserve
        assert full.min() >= -1e-9 and nominal.max() <= b["capacity_mwh"] + 1e-9
        assert connection.min() >= -1e-9 and power.min() >= -1e-9
        weeks.append(
            dict(
                week=name,
                feature_shape=list(x.shape),
                nodes=len(steps),
                minimum_full_call_inventory=float(full.min()),
                maximum_nominal_inventory=float(nominal.max()),
                minimum_connection_headroom=float(connection.min()),
                minimum_discharge_reserve_headroom=float(power.min()),
            )
        )
    states = pd.concat(states)
    origins = states.groupby(["week", "decision_index"]).agg(
        material=("material", "any"), weight=("weight", "first")
    )
    denominator = float(origins.weight.sum())
    numerator = float(origins.loc[origins.material, "weight"].sum())
    assert (
        len(origins) == 769
        and len(states) == 6921
        and denominator == 8469
        and numerator == 623
    )
    result = dict(
        status="passed",
        date="2026-10-29",
        scope="Retrospective additional audit, not a new pre-execution lock or a replacement for full trace verification",
        historical_commit=subprocess.check_output(
            ["git", "rev-parse", HISTORICAL_COMMIT], cwd=ROOT, text=True
        ).strip(),
        original_source_locks_verified=len(spec["sources"]),
        omitted_dependency=dependency,
        omitted_from_original_lock=dependency not in spec["sources"],
        dependency_sha256=digest(current),
        historical_dependency_sha256=digest(committed),
        prior_advantage_spec_sha256=digest(prior_bytes),
        prior_advantage_spec_matches_historical_commit=True,
        explicit_two_stream_prediction_checks=12,
        suffix_nodes=sum(w["nodes"] for w in weeks),
        weeks=weeks,
        origin_weight_denominator=denominator,
        material_origin_weight_numerator=numerator,
        material_origin_weighted_fraction=numerator / denominator,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    semantics = stratum_origin_semantics(
        states,
        {
            "all": np.ones(len(states), dtype=bool),
            "rare": states.rare.to_numpy(bool),
            "low_soc_le_1_mwh": states.energy_mwh.to_numpy() <= 1,
            "high_soc_ge_19_mwh": states.energy_mwh.to_numpy() >= 19,
            "distinct_controls": states.distinct_controls.to_numpy(bool),
        },
    )
    semantics.to_csv(OUT / "stratum_origin_semantics.csv", index=False)
    result["retrospective_stratum_semantics"] = "stratum_origin_semantics.csv"
    (OUT / "dependencies.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
