"""Mathematical and budget controls for value/advantage fitted Q."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from advantage_selector_core import fit_targets, fit_iterations, error_decomposition


def config():
    return dict(
        forest=dict(n_estimators=4, max_depth=3, min_samples_leaf=1, n_jobs=1),
        stream_trees=2,
        stream_seed_offset=1000,
        fqi_iterations=3,
        activation_probability=1 / 96,
        battery=dict(capacity_mwh=20.0),
    )


def test_centered_targets_reconstruct_and_predictions_identify_value():
    x = np.arange(8.0)[:, None]
    y = np.column_stack([x[:, 0] + i for i in range(4)])
    v = y.mean(axis=1)
    a = y - v[:, None]
    np.testing.assert_array_equal(a.sum(axis=1), np.zeros(8))
    np.testing.assert_array_equal(v[:, None] + a, y)
    q = fit_targets(x, y, np.ones(8), config(), 42, "advantage")
    np.testing.assert_allclose(
        q.predict(x).mean(axis=1), q.first.predict(x), atol=1e-12, rtol=0
    )


def test_fixed_target_common_shift_preserves_advantage_fit_and_ranking():
    x = np.arange(8.0)[:, None]
    y = np.column_stack([x[:, 0] * (i + 1) + i for i in range(4)])
    shifted = y + 512 * x
    a = fit_targets(x, y, np.ones(8), config(), 42, "advantage")
    b = fit_targets(x, shifted, np.ones(8), config(), 42, "advantage")
    np.testing.assert_array_equal(a.second.predict(x), b.second.predict(x))
    np.testing.assert_array_equal(
        a.predict(x).argmax(axis=1), b.predict(x).argmax(axis=1)
    )


def test_absolute_split_averages_same_total_tree_budget():
    x = np.arange(8.0)[:, None]
    y = np.tile(np.arange(4.0), (8, 1))
    for kind in ["absolute_split", "advantage"]:
        q = fit_targets(x, y, np.ones(8), config(), 42, kind)
        assert len(q.first.estimators_) + len(q.second.estimators_) == 4
        assert q.first.random_state == 42 and q.second.random_state == 1042
        if kind == "absolute_split":
            np.testing.assert_array_equal(
                q.predict(x), (q.first.predict(x) + q.second.predict(x)) / 2
            )


def test_weighted_error_decomposition_matches_pairwise_gap_error():
    rng = np.random.default_rng(5)
    target = rng.normal(size=(9, 4))
    pred = rng.normal(size=(9, 4))
    w = np.arange(1.0, 10.0)
    d = error_decomposition(pred, target, w)
    gap = (pred[:, :, None] - pred[:, None, :]) - (
        target[:, :, None] - target[:, None, :]
    )
    np.testing.assert_allclose(
        d["pairwise_gap_fit_mse"],
        np.average(np.mean(gap**2, axis=(1, 2)), weights=w),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        d["weighted_fit_mse"], d["common_fit_mse"] + d["advantage_fit_mse"], atol=1e-12
    )


def test_finite_backups_and_first_update_are_preserved():
    data = dict(
        X=np.tile([0.5, 0.0], (4, 1)),
        next_context=np.zeros((4, 1)),
        next_soc=np.full((4, 4, 2), 10.0),
        reward=np.tile(np.arange(4.0)[None, :, None], (4, 1, 2)),
        weight=np.ones(4),
    )
    for kind in ["advantage", "absolute_split"]:
        q, first, trace = fit_iterations(data, config(), 42, kind)
        np.testing.assert_allclose(
            first.predict(data["X"])[0], np.arange(4.0), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            q.predict(data["X"])[0], np.arange(4.0) + 6, atol=1e-12, rtol=0
        )
        assert len(trace) == 3
        for t in trace:
            np.testing.assert_allclose(
                t["weighted_fit_mse"],
                t["common_fit_mse"] + t["advantage_fit_mse"],
                atol=1e-12,
            )


def test_no_soc_streams_remove_inventory_column():
    data = dict(
        X=np.tile([0.5, 0.0], (4, 1)),
        next_context=np.zeros((4, 1)),
        next_soc=np.full((4, 4, 2), 10.0),
        reward=np.zeros((4, 4, 2)),
        weight=np.ones(4),
    )
    q, _, _ = fit_iterations(data, config(), 42, "advantage", no_soc=True)
    assert (
        q.n_features_in_ == 1 and q.first.n_features_in_ == q.second.n_features_in_ == 1
    )
