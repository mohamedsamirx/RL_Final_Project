"""Algorithmic guards for causal, sequential expert selection."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from expert_selector_core import (
    causal_context,
    observations,
    branch_targets,
    shaped_reward,
    greedy_choice,
    fqi_fit,
    expert_action,
)
from reserve_validation_core import Planner
from solar_bidding.model import Battery


def test_context_cannot_see_current_or_future_raw_signals():
    frame = pd.DataFrame(
        dict(
            timestamp=pd.date_range(
                "2025-01-01", periods=400, freq="5min", tz="Etc/GMT-10"
            ),
            RRP=np.arange(400.0),
            RAISE6SECRRP=np.full(400, 0.38),
            solar_mw=np.full(400, 5.0),
        )
    )
    points = np.zeros((2, 72, 3))
    before, names = causal_context(frame, points, 300, 80.0)
    altered = frame.copy()
    altered.loc[300:, ["RRP", "RAISE6SECRRP", "solar_mw"]] = [10000.0, 200.0, 20.0]
    after, _ = causal_context(altered, points, 300, 80.0)
    np.testing.assert_array_equal(before[0], after[0])
    assert not np.array_equal(before[1], after[1])
    assert len(names) == before.shape[1]


def test_distinct_activation_branches_preserve_nonlinear_continuation():
    reward = np.zeros((1, 4, 2))
    # Next SOC is 0 or 2, and illustrative continuation is E squared.
    maximum = np.broadcast_to([0.0, 4.0], reward.shape)
    targets = branch_targets(reward, maximum, 0.25)
    np.testing.assert_array_equal(targets, np.ones((1, 4)))
    assert targets[0, 0] != pytest.approx(((1 - 0.25) * 0 + 0.25 * 2) ** 2)
    with pytest.raises(ValueError):
        branch_targets(reward, maximum, 2.0)


def test_inventory_shaping_telescopes_to_common_terminal_mark():
    rewards = [
        shaped_reward(10.0, 100.0, 3.0, 10.0, 9.9, 80.0),
        shaped_reward(-5.0, 110.0, 2.0, 9.9, 10.1, 80.0),
    ]
    expected = 5.0 - (100 * 3 + 110 * 2) / 12 + 80 * (10.1 - 10.0)
    assert 100 * sum(rewards) == pytest.approx(expected)


def test_greedy_ties_prefer_lower_library_index_and_reject_nan():
    assert greedy_choice([1.0, 1.0 + 5e-10, 0.0, 0.0]) == 0
    assert greedy_choice([1.0, 1.0 + 2e-9, 0.0, 0.0]) == 1
    with pytest.raises(ValueError):
        greedy_choice([np.nan, 1, 2, 3])


def test_expert_is_recomputed_at_query_soc_and_filter_reuses_energy_plan():
    points = np.zeros((1, 72, 3))
    points[0, 0, 0] = 200.0
    planner = Planner(Battery(), points, np.zeros(1), 0, 80.0)
    empty, _, _, _ = expert_action(planner, 0, 0.0, "energy_only", 80.0, 1 / 96)
    full, identity, _, _ = expert_action(planner, 0, 20.0, "energy_only", 80.0, 1 / 96)
    filtered, same, hit, _ = expert_action(planner, 0, 20.0, "fixed_mark", 80.0, 1 / 96)
    assert empty[1] == pytest.approx(0.0)
    assert full[1] == pytest.approx(10.0)
    assert hit and identity == same
    np.testing.assert_array_equal(full[:3], filtered[:3])
    assert len(planner.rows) == 2


def test_fqi_backups_extend_return_and_myopic_stays_one_step():
    data = dict(
        X=np.tile([0.5, 0.0], (4, 1)),
        next_context=np.zeros((4, 1)),
        next_soc=np.full((4, 4, 2), 10.0),
        reward=np.tile(np.arange(4.0)[None, :, None], (4, 1, 2)),
        weight=np.ones(4),
    )
    config = dict(
        fqi_iterations=3,
        activation_probability=1 / 96,
        battery=dict(capacity_mwh=20),
        forest=dict(n_estimators=2, max_depth=2, min_samples_leaf=1, n_jobs=1),
    )
    model, myopic, trace = fqi_fit(data, config, 42)
    np.testing.assert_array_equal(myopic.predict(data["X"])[0], np.arange(4.0))
    np.testing.assert_allclose(model.predict(data["X"])[0], np.arange(4.0) + 6.0, rtol=0, atol=1e-12)
    assert len(trace) == 3
    again, _, same_trace = fqi_fit(data, config, 42)
    assert trace == same_trace
    np.testing.assert_array_equal(model.predict(data["X"]), again.predict(data["X"]))


def test_no_soc_ablation_removes_exactly_the_inventory_feature():
    context = np.array([1.0, 2.0, 3.0])
    x = observations(context, [0.0, 10.0, 20.0])
    np.testing.assert_array_equal(x[:, 0], [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(x[:, 1:], np.tile(context, (3, 1)))
    data = dict(
        X=x,
        next_context=np.tile(context, (3, 1)),
        next_soc=np.full((3, 4, 2), 10.0),
        reward=np.zeros((3, 4, 2)),
        weight=np.ones(3),
    )
    config = dict(
        fqi_iterations=1,
        activation_probability=1 / 96,
        battery=dict(capacity_mwh=20),
        forest=dict(n_estimators=2, max_depth=2, min_samples_leaf=1, n_jobs=1),
    )
    model, _, _ = fqi_fit(data, config, 42, no_soc=True)
    assert model.n_features_in_ == 3
