import numpy as np
import pytest
from solar_bidding.model import Battery
from solar_bidding.fcas import (
    execute_joint,
    solve_joint,
    joint_spo_gradient,
    joint_cost,
)


def test_capacity_paid_when_not_activated_and_energy_paid_exactly_once():
    b = Battery()
    action = [0, 2, 0, 0, 0, 4]
    zero = execute_joint(b, 10, action, 100, 12, 3, 0)
    half = execute_joint(b, 10, action, 100, 12, 3, 0.5)
    full = execute_joint(b, 10, action, 100, 12, 3, 1)
    assert (
        zero["capacity_cash_aud"]
        == half["capacity_cash_aud"]
        == full["capacity_cash_aud"]
        == 4
    )
    assert half["activation_energy_mwh"] == pytest.approx(4 * 0.5 / 12)
    assert zero["energy_mwh"] - half["energy_mwh"] == pytest.approx(4 * 0.5 / 12 / 0.95)
    assert half["reward_aud"] - zero["reward_aud"] == pytest.approx(
        (100 - 1) * 4 * 0.5 / 12
    )
    assert full["mean_export_mw"] == 9


def test_delivery_preserves_peak_shared_connection_under_unexpected_solar():
    b = Battery()
    row = execute_joint(b, 10, [0, 6, 0, 0, 0, 4], 100, 10, 20, 0.2)
    assert row["curtailed_mw"] == 15
    assert row["peak_export_mw"] == 15
    assert row["mean_export_mw"] == pytest.approx(11.8)


def test_reserve_commitment_is_rejected_not_silently_projected():
    b = Battery()
    with pytest.raises(ValueError, match="operating mode"):
        execute_joint(b, 10, [1, 0, 0, 0, 1, 2], 100, 10, 0, 0.2)
    with pytest.raises(ValueError, match="energy"):
        execute_joint(b, 0.01, [0, 0, 0, 0, 0, 4], 100, 10, 0, 1)
    with pytest.raises(ValueError, match="power"):
        execute_joint(b, 10, [0, 9, 0, 0, 0, 4], 100, 10, 0, 1)


def test_joint_plan_and_no_activation_simulator_values_match():
    b = Battery()
    paths = np.array([[[30.0, 10.0, 20.0], [200.0, 5.0, 0.0], [-20.0, 20.0, 5.0]]])
    plan = solve_joint(b, 10, paths, 80)
    energy = 10.0
    cash = 0
    for w, (p, q, solar) in zip(plan.controls, paths[0]):
        row = execute_joint(b, energy, w, p, q, solar, 0)
        energy = row["energy_mwh"]
        cash += row["reward_aud"]
    baseline = np.sum(paths[0, :, 0] * np.minimum(paths[0, :, 2], 15)) / 12
    assert cash + 80 * (energy - 10) - baseline == pytest.approx(
        plan.returns[0], abs=1e-5
    )


def test_full_activation_is_feasible_at_each_feedback_step_even_near_empty():
    b = Battery()
    energy = 0.4
    for _ in range(15):
        plan = solve_joint(b, energy, np.array([[[0.0, 1000.0, 20.0]]]), 0)
        row = execute_joint(b, energy, plan.controls[0], 0, 1000, 20, 1)
        energy = row["energy_mwh"]
        assert energy >= 0 and row["peak_export_mw"] <= 15 + 1e-6


def test_joint_spo_gradient_matches_finite_difference_and_bounds_regret():
    b = Battery()
    p = np.array([[150.0, 10.0], [-20.0, 60.0], [100.0, 2.0]])
    truth = np.array([[20.0, 50.0], [240.0, 1.0], [-30.0, 20.0]])
    solar = np.array([10.0, 0.0, 5.0])
    loss, grad, teacher = joint_spo_gradient(p, truth, solar, b, 10, 80)
    numerical = np.zeros_like(p)
    eps = 1e-3
    for i in range(3):
        for j in range(2):
            up = p.copy()
            down = p.copy()
            up[i, j] += eps
            down[i, j] -= eps
            numerical[i, j] = (
                joint_spo_gradient(up, truth, solar, b, 10, 80)[0]
                - joint_spo_gradient(down, truth, solar, b, 10, 80)[0]
            ) / (2 * eps)
    np.testing.assert_allclose(grad, numerical, atol=2e-4)
    choice = solve_joint(b, 10, np.column_stack([p, solar])[None], 80).controls
    regret = joint_cost(truth, solar, choice, b, 80) - joint_cost(
        truth, solar, teacher, b, 80
    )
    assert loss >= regret - 1e-5 and regret >= -1e-5
    assert abs(joint_spo_gradient(truth, truth, solar, b, 10, 80)[0]) < 1e-5


def small_config():
    return dict(
        horizon=4,
        train_days=2,
        calibration_days=1,
        ridge_alpha=100.0,
        solar_capacity_mw=20.0,
        price_floor=-1000.0,
        price_cap=20300.0,
        reserve_limit_mw=4.0,
        training_origin_stride=72,
        training_energy_contexts_mwh=[2.0, 10.0, 18.0],
        learning_rates=[0.1],
        training_epochs=1,
        checkpoint_epochs=[0, 1],
        anchor_gradient_weight=0.001,
        gradient_clip_norm=10.0,
        seed=42,
        calibration_origin_stride=12,
        clock_match_hours=2,
        scenarios=8,
        rolling_error_days=14,
    )


def small_frame():
    import pandas as pd

    t = np.arange(1200)
    return pd.DataFrame(
        dict(
            timestamp=pd.date_range(
                "2025-01-01", periods=len(t), freq="5min", tz="Etc/GMT-10"
            ),
            RRP=100 * np.sin(t / 20) + 50,
            RAISE6SECRRP=2 + np.sin(t / 15),
            solar_mw=np.maximum(np.sin(t / 50), 0) * 20,
        )
    )


def test_joint_forecast_matches_ridge_and_future_mutation_is_invisible():
    from solar_bidding.fcas_learning import JointForecaster

    f = small_frame()
    c = small_config()
    model = JointForecaster(f, c)
    point = model.point_cube(f, 900, 901)
    expected = model.base.predict(f, 900, 4)
    np.testing.assert_allclose(point[0], expected)
    different = JointForecaster(f, c, alpha=10000.0)
    np.testing.assert_allclose(
        different.point_cube(f, 900, 901)[:, :, 2], point[:, :, 2]
    )
    f.loc[900:, ["RRP", "RAISE6SECRRP", "solar_mw"]] = 99999
    np.testing.assert_allclose(point, model.point_cube(f, 900, 901))


def test_joint_spo_cannot_train_on_post_training_targets():
    from solar_bidding.fcas_learning import train_joint_spo

    c = small_config()
    a = small_frame()
    other = a.copy()
    other.loc[576:, ["RRP", "RAISE6SECRRP", "solar_mw"]] = 99999
    first, logs, meta = train_joint_spo(a, c, Battery())
    second, _, _ = train_joint_spo(other, c, Battery())
    for key in first:
        np.testing.assert_allclose(first[key], second[key])
    assert meta["max_training_target_index"] < 576
    assert all(r["last_target_index"] < 576 for r in logs)
    assert not np.array_equal(first["init"], first["lr0.1_epoch1"])


@pytest.mark.parametrize("variant", ["fixed", "rolling", "ecc"])
def test_joint_scenarios_are_mature_bounded_and_ignore_current_future_labels(variant):
    from solar_bidding.fcas_learning import JointEnsemble

    f = small_frame()
    other = f.copy()
    other.loc[900:, ["RRP", "RAISE6SECRRP", "solar_mw"]] = 99999
    c = small_config()
    a = JointEnsemble(f, c, variant)
    b = JointEnsemble(other, c, variant)
    ap = a.point_cube(f, 900, 901)
    bp = b.point_cube(other, 900, 901)
    paths = a.paths(ap[0], 900, f.timestamp.iloc[900], 4)
    np.testing.assert_allclose(paths, b.paths(bp[0], 900, other.timestamp.iloc[900], 4))
    assert a.trace[-1]["latest_target_index"] < 900
    assert paths[:, :, 0].min() >= -1000 and paths[:, :, 0].max() <= 20300
    assert paths[:, :, 1].min() >= 0


def test_activation_can_reverse_capacity_only_action_ranking():
    b = Battery()
    value = 80.0
    energy = 20.0
    p = 0.0
    q = 12.0
    activation = 57 / 300
    reserve = [0, 0, 0, 20, 0, 4]
    idle = [0, 0, 0, 20, 0, 0]
    no_event = execute_joint(b, energy, reserve, p, q, 0, 0)
    event = execute_joint(b, energy, reserve, p, q, 0, activation)
    idle_event = execute_joint(b, energy, idle, p, q, 0, activation)

    def marked(row):
        return row["reward_aud"] + value * (row["energy_mwh"] - energy)

    assert marked(no_event) > marked(idle_event) > marked(event)
    exact = (p - b.degradation_aud_mwh - value / b.eta_discharge) * event[
        "activation_energy_mwh"
    ]
    assert marked(event) - marked(no_event) == pytest.approx(exact)


def test_zero_price_surrogate_loss_does_not_bound_realized_solar_mismatch():
    b = Battery()
    prices = np.array([[100.0, 0.0]])
    forecast_solar = np.array([0.0])
    actual_solar = 20.0
    loss, _, _ = joint_spo_gradient(
        prices, prices, forecast_solar, b, 20, 80, reserve_limit=0.0
    )
    planned = solve_joint(b, 20, np.array([[[100.0, 0.0, 0.0]]]), 80, reserve_limit=0.0)
    oracle = solve_joint(
        b, 20, np.array([[[100.0, 0.0, actual_solar]]]), 80, reserve_limit=0.0
    )
    realized = execute_joint(b, 20, planned.controls[0], 100, 0, actual_solar, 0)
    hindsight = execute_joint(b, 20, oracle.controls[0], 100, 0, actual_solar, 0)

    def value(row):
        return row["reward_aud"] + 80 * (row["energy_mwh"] - 20)

    assert abs(loss) < 1e-5
    assert value(hindsight) - value(realized) > 70


def test_joint_cvar_changes_known_one_interval_risk_decision():
    b = Battery()
    paths = np.array([[[-100.0, 0.0, 0.0]], [[200.0, 0.0, 0.0]]])
    neutral = solve_joint(b, 10, paths, 80, reserve_limit=0.0)
    risk = solve_joint(
        b, 10, paths, 80, reserve_limit=0.0, risk_weight=0.25, alpha=0.75
    )
    # Charge earns 175/12 or -125/12 AUD per MW including the terminal mark.
    # Expected 25/12 is positive, but 25/12-.25*125/12 is negative.
    assert neutral.controls[0, 0] == pytest.approx(10.0)
    assert risk.controls[0, 0] == pytest.approx(0.0)
    assert risk.controls[0, 1] == pytest.approx(0.0)
