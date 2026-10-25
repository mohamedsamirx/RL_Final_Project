import numpy as np
import pandas as pd
from solar_bidding.model import Battery
from solar_bidding.decision_learning import (
    PointCostForecaster,
    spo_plus_loss_gradient,
    train_spo,
)


def config():
    return {
        "horizon": 4,
        "train_days": 2,
        "calibration_days": 1,
        "ridge_alpha": 100.0,
        "solar_capacity_mw": 20.0,
        "price_floor": -1000.0,
        "price_cap": 20300.0,
        "training_origin_stride": 72,
        "training_energy_contexts_mwh": [2.0, 10.0, 18.0],
        "learning_rates": [0.1],
        "training_epochs": 1,
        "checkpoint_epochs": [0, 1],
        "anchor_gradient_weight": 0.001,
        "gradient_clip_norm": 10.0,
        "seed": 42,
    }


def frame():
    x = np.arange(1200)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01", periods=len(x), freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": 100 * np.sin(x / 20) + 50,
            "RAISE6SECRRP": np.ones(len(x)),
            "solar_mw": np.maximum(np.sin(x / 50), 0) * 20,
        }
    )


def test_spo_price_gradient_matches_finite_difference():
    b = Battery()
    p = np.array([150.0, -20.0, 100.0])
    truth = np.array([20.0, 240.0, -30.0])
    solar = np.array([10.0, 0.0, 5.0])
    loss, grad, _ = spo_plus_loss_gradient(p, truth, solar, b, 10, 80)
    assert loss >= -1e-6
    eps = 1e-3
    numerical = []
    for j in range(len(p)):
        up = p.copy()
        down = p.copy()
        up[j] += eps
        down[j] -= eps
        a = spo_plus_loss_gradient(up, truth, solar, b, 10, 80)[0]
        d = spo_plus_loss_gradient(down, truth, solar, b, 10, 80)[0]
        numerical.append((a - d) / (2 * eps))
    np.testing.assert_allclose(grad, numerical, atol=2e-4)


def test_spo_surrogate_is_zero_at_truth_and_upper_bounds_decision_regret():
    b = Battery()
    truth = np.array([-20.0, 200.0, 80.0])
    pv = np.array([0.0, 10.0, 5.0])
    loss, _, _ = spo_plus_loss_gradient(truth, truth, pv, b, 10, 80)
    assert abs(loss) < 1e-5
    from solar_bidding.scenario import solve_scenarios
    from solar_bidding.decision_learning import plan_cost

    guess = np.array([200.0, -20.0, 100.0])
    loss, _, teacher = spo_plus_loss_gradient(guess, truth, pv, b, 10, 80)
    decision = solve_scenarios(b, 10, np.stack([guess, pv], axis=1)[None], 80).controls
    regret = plan_cost(truth, pv, decision, b, 80) - plan_cost(
        truth, pv, teacher, b, 80
    )
    assert loss >= regret - 1e-5 and regret >= -1e-5


def test_linear_price_initialization_matches_ridge_and_stays_causal():
    f = frame()
    c = config()
    model = PointCostForecaster(f, c)
    raw = model.base.predict(f, 900, 4)[:, 0]
    np.testing.assert_allclose(
        model.point_cube(f, 900, 901)[0, :, 0], np.clip(raw, -1000, 20300)
    )
    before = model.point_cube(f, 900, 901)
    f.loc[900:, ["RRP", "solar_mw"]] = 99999
    np.testing.assert_allclose(before, model.point_cube(f, 900, 901))


def test_spo_training_cannot_use_validation_or_test_targets():
    c = config()
    a = frame()
    b = a.copy()
    b.loc[c["train_days"] * 288 :, ["RRP", "solar_mw"]] = 99999
    first, logs, meta = train_spo(a, c, Battery())
    second, _, _ = train_spo(b, c, Battery())
    for key in first:
        np.testing.assert_allclose(first[key], second[key])
    assert meta["max_training_target_index"] < c["train_days"] * 288
    assert all(row["last_target_index"] < c["train_days"] * 288 for row in logs)
    assert not meta["auxiliary_reflected_costs_clipped"]


def test_scenario_support_bounds_complete_paths_and_preserves_solar():
    from solar_bidding.decision_learning import MarketBoundedScenarios

    class Base:
        train_end = 10
        calibration_end = 20
        horizon = 2

        def __init__(self):
            self.trace = []

        def paths(self, point, t, stamp, horizon):
            self.trace.append({"decision_index": t})
            return np.array([[[-2000.0, 3.0], [25000.0, 7.0]]]), [1]

    base = Base()
    bounded = MarketBoundedScenarios(base, config())
    paths, indices = bounded.paths(None, 21, None, 2)
    np.testing.assert_allclose(paths[0, :, 0], [-1000, 20300])
    np.testing.assert_allclose(paths[0, :, 1], [3, 7])
    assert indices == [1]
    assert base.trace[-1]["support_clipped_fraction"] == 1
