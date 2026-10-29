import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rollout_ranker_core import pair_dataset, borda_scores, PairwiseRanker, PAIRS
from run_rollout_ranker import prepare_pairs


def test_pair_orientation_ties_and_weights():
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    q = np.array([[4.0, 3.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    p = pair_dataset(x, q, np.array([2.0, 10.0]))
    assert p["X"].shape == (6, 8)
    np.testing.assert_array_equal(p["y"], np.ones(6))
    np.testing.assert_array_equal(p["state_index"], np.zeros(6))
    expected = np.array([q[0, i] - q[0, j] for i, j in PAIRS])
    expected /= expected.mean()
    np.testing.assert_allclose(p["weight"], expected)
    np.testing.assert_array_equal(p["X"][:, 2:], np.eye(6))
    np.testing.assert_allclose(
        pair_dataset(x, q, [2.0, 10.0], False)["weight"], np.ones(6)
    )


def test_no_pairs_and_nonfinite_rejected():
    with pytest.raises(ValueError, match="No non-tied"):
        pair_dataset(np.zeros((2, 1)), np.zeros((2, 4)), np.ones(2))
    with pytest.raises(ValueError):
        pair_dataset(np.array([[np.nan]]), np.ones((1, 4)), np.ones(1))


def test_borda_tie_cycle_and_probability_orientation():
    np.testing.assert_allclose(borda_scores(np.full((1, 6), 0.5)), [[1.5] * 4])
    np.testing.assert_allclose(borda_scores(np.ones((1, 6))), [[3, 2, 1, 0]])
    # 0 beats1, 1 beats2, 2 beats0; all beat3: cyclic leaders remain tied.
    np.testing.assert_allclose(borda_scores([[1, 0, 1, 1, 1, 1]]), [[2, 2, 2, 0]])
    with pytest.raises(ValueError):
        borda_scores([[2] * 6])


class StubForest:
    n_features_in_ = 8
    classes_ = np.array([0, 1])

    def predict_proba(self, x):
        # Return probability equal to first feature, exposing row/pair ordering.
        p = x[:, 0]
        return np.column_stack((1 - p, p))


def test_wrapper_batch_rows_and_one_class():
    model = PairwiseRanker(StubForest())
    result = model.predict(np.array([[0.2, 7.0], [0.8, 9.0]]))
    np.testing.assert_allclose(result, borda_scores(np.array([[0.2] * 6, [0.8] * 6])))
    np.testing.assert_allclose(result.sum(axis=1), 6)
    for label, expected in [(0, [0, 1, 2, 3]), (1, [3, 2, 1, 0])]:
        stub = StubForest()
        stub.classes_ = np.array([label])
        stub.predict_proba = lambda x: np.ones((len(x), 1))
        np.testing.assert_allclose(PairwiseRanker(stub).predict([[0.5, 1]]), [expected])


def test_whole_date_cluster_exclusion_keeps_other_days():
    meta = pd.DataFrame(
        {"timestamp": ["2025-06-26 00:05:00+10:00", "2025-06-27 00:05:00+10:00"]}
    )
    data = {
        "X": np.ones((2, 33)),
        "Q24": np.array([[4, 3, 2, 1], [1, 2, 3, 4]]),
        "M1": np.array([[1, 2, 3, 4], [4, 3, 2, 1]]),
        "weight": np.array([1.0, 12.0]),
    }
    c = {"excluded_training_date": "2025-06-26", "pair_tolerance_aud": 1e-6}
    p = prepare_pairs(data, meta, c, "q24_gap_no_june26")
    np.testing.assert_array_equal(p["eligible_state_index"], np.ones(6))
    assert p["y"].sum() == 0


def test_full_writer_integration_with_synthetic_replay(tmp_path, monkeypatch):
    """Exercise all 12 fits, locks, 48 writes and gate using stub market replay."""
    import json
    import run_rollout_ranker as runner

    root = tmp_path
    (root / "configs").mkdir()
    out = root / "reports/rollout_ranker"
    out.mkdir(parents=True)
    ref = root / "reports/expert_selector"
    ref.mkdir()
    adv = root / "reports/advantage_selector"
    adv.mkdir()
    config = {
        "learner_variants": list(runner.VARIANTS),
        "learner_seeds": [42, 43, 44],
        "fresh_test": {"name": "never"},
        "forest": {
            "n_estimators": 2,
            "max_depth": 2,
            "min_samples_leaf": 1,
            "n_jobs": 1,
        },
        "excluded_training_date": "2025-06-26",
        "pair_tolerance_aud": 1e-6,
        "validation": {},
        "battery": {},
    }
    (root / "configs/rollout_ranker.json").write_text(json.dumps(config))
    (out / "design_lock.json").write_text(json.dumps({"source_hashes": {}}))
    data = {
        "X": np.arange(4 * 33, dtype=float).reshape(4, 33),
        "Q24": np.array([[4, 3, 2, 1], [1, 2, 3, 4], [4, 2, 3, 1], [1, 3, 2, 4]]),
        "M1": np.array([[1, 2, 3, 4], [4, 3, 2, 1], [3, 4, 1, 2], [2, 1, 4, 3]]),
        "weight": np.ones(4),
    }
    metadata = pd.DataFrame(
        {"timestamp": ["2025-06-26", "2025-06-27", "2025-01-01", "2025-04-01"]}
    )
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "OUT", out)
    monkeypatch.setattr(runner, "REF", ref)
    monkeypatch.setattr(runner, "load_training", lambda c: (data, metadata))
    paths = pd.DataFrame(
        {"timestamp": ["t"], "none": [0], "1701": [0], "1702": [0], "1703": [0]}
    )
    monkeypatch.setattr(
        runner, "load_block", lambda c: (None, None, None, 1.0, paths, None, None)
    )

    class Planner:
        def __init__(self, *a):
            self.rows = []

    monkeypatch.setattr(runner, "Planner", Planner)
    monkeypatch.setattr(runner, "seed_planner_cache", lambda *a: None)

    def replay(*args):
        table = pd.DataFrame({"synthetic": [1]})
        return (
            table,
            table,
            table,
            table,
            {"net_value_aud": 10.0, "daily_cvar_loss_75_aud": 0.0},
        )

    monkeypatch.setattr(runner, "rollout", replay)
    baselines = pd.DataFrame(
        [
            {
                "expert": e,
                "case": case,
                "net_value_aud": 1.0,
                "daily_cvar_loss_75_aud": 1.0,
            }
            for e in runner.EXPERTS
            for case in ["1701", "1702", "1703"]
        ]
    )
    baselines.to_csv(ref / "validation_baselines.csv", index=False)
    (ref / "best_constant.json").write_text(json.dumps({"selected": "joint_nominal"}))
    for path, variant in [(ref, "fqi"), (adv, "adv_fqi")]:
        pd.DataFrame(
            [
                {"variant": variant, "seed": seed, "case": case, "net_value_aud": 1.0}
                for seed in [42, 43, 44]
                for case in ["1701", "1702", "1703"]
            ]
        ).to_csv(path / "validation_metrics.csv", index=False)
    runner.main()
    assert len(list((out / "models").glob("*.joblib"))) == 12
    assert len(list((out / "validation").glob("*trajectory.csv"))) == 48
    assert len(pd.read_csv(out / "validation_metrics.csv")) == 48
    assert not json.loads((out / "decision.json").read_text())[
        "promote"
    ]  # matched controls tie
    assert (
        json.loads((out / "COMPLETE.json").read_text())["new_validation_intervals"]
        == 96768
    )
    for name in ["pair_data_lock", "execution_lock", "model_lock", "run_spec"]:
        assert (out / f"{name}.json").exists()
    with pytest.raises(RuntimeError, match="Existing study"):
        runner.main()


def test_decision_all_pass_and_each_gate_boundary(tmp_path, monkeypatch):
    import json
    import run_rollout_ranker as runner

    ref = tmp_path / "reports/expert_selector"
    ref.mkdir(parents=True)
    adv = tmp_path / "reports/advantage_selector"
    adv.mkdir()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "REF", ref)
    (ref / "best_constant.json").write_text(json.dumps({"selected": "joint_nominal"}))

    def old_tables(value=50.0):
        for folder, variant in [(ref, "fqi"), (adv, "adv_fqi")]:
            pd.DataFrame(
                [
                    dict(variant=variant, seed=seed, case=case, net_value_aud=value)
                    for seed in [42, 43, 44]
                    for case in ["1701", "1702", "1703"]
                ]
            ).to_csv(folder / "validation_metrics.csv", index=False)

    def fixed_table(best=80.0, constant=80.0, risk=2.0):
        pd.DataFrame(
            [
                dict(
                    expert=e,
                    case=case,
                    net_value_aud=constant if e == "joint_nominal" else best,
                    daily_cvar_loss_75_aud=risk,
                )
                for e in runner.EXPERTS
                for case in ["1701", "1702", "1703"]
            ]
        ).to_csv(ref / "validation_baselines.csv", index=False)

    metrics = pd.DataFrame(
        [
            dict(
                variant=v,
                seed=seed,
                case=case,
                net_value_aud=100.0 if v == "q24_gap" else 50.0,
                daily_cvar_loss_75_aud=1.0,
            )
            for v in runner.VARIANTS
            for seed in [42, 43, 44]
            for case in ["none", "1701", "1702", "1703"]
        ]
    )
    old_tables()
    fixed_table()
    assert runner.decide(metrics, {})["promote"]
    fixed_table(best=100.0)
    assert not runner.decide(metrics, {})["criteria"][
        "median_primary_exceeds_every_fixed"
    ]
    fixed_table(constant=100.0)
    assert not runner.decide(metrics, {})["criteria"][
        "at_least_two_seeds_exceed_train_constant"
    ]
    fixed_table(risk=1.0)  # exact equality permitted
    assert runner.decide(metrics, {})["criteria"][
        "median_daily_cvar_no_worse_than_constant"
    ]
    fixed_table(risk=0.9)
    assert not runner.decide(metrics, {})["criteria"][
        "median_daily_cvar_no_worse_than_constant"
    ]
    fixed_table()
    for folder, old, key in [(ref, "fqi", "old_fqi"), (adv, "adv_fqi", "adv")]:
        old_tables()
        pd.DataFrame(
            [
                dict(variant=old, seed=seed, case=case, net_value_aud=100.0)
                for seed in [42, 43, 44]
                for case in ["1701", "1702", "1703"]
            ]
        ).to_csv(folder / "validation_metrics.csv", index=False)
        assert not runner.decide(metrics, {})["criteria"][
            f"median_paired_minus_{key}_positive"
        ]
    old_tables()
    for control in ["q24_ipw", "m1_gap"]:
        changed = metrics.copy()
        changed.loc[changed.variant == control, "net_value_aud"] = 100.0
        assert not runner.decide(changed, {})["criteria"][
            f"median_paired_minus_{control}_positive"
        ]
    # Paired median differs from difference of marginal medians.
    changed = metrics.copy()
    for seed, pv, cv in zip([42, 43, 44], [0.0, 100.0, 101.0], [1.0, 0.0, 102.0]):
        changed.loc[
            (changed.variant == "q24_gap") & (changed.seed == seed), "net_value_aud"
        ] = pv
        changed.loc[
            (changed.variant == "q24_ipw") & (changed.seed == seed), "net_value_aud"
        ] = cv
    result = runner.decide(changed, {})
    assert list(result["paired_iid_deltas_aud"]["q24_ipw"].values()) == [
        -1.0,
        100.0,
        -1.0,
    ]
    assert not result["criteria"]["median_paired_minus_q24_ipw_positive"]
