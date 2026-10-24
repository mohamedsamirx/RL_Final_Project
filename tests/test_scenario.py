import numpy as np
import pandas as pd
import pytest
from solar_bidding.model import Battery, DT, optimize, transition
from solar_bidding.scenario import empirical_cvar, solve_scenarios
from solar_bidding.uncertainty import JointResidualBootstrap


def test_fractional_empirical_cvar():
    assert empirical_cvar([1, 2, 3, 4], 0.5) == pytest.approx(3.5)
    assert empirical_cvar([1, 2, 3, 4], 0.625) == pytest.approx((4 + 0.5 * 3) / 1.5)
    assert empirical_cvar([1, 2, 3, 4], 0) == pytest.approx(2.5)


def test_one_scenario_matches_deterministic_economic_value():
    b = Battery()
    p = np.array([-50.0, 100, 300, 20])
    solar = np.array([20.0, 10, 0, 5])
    terminal = 80.0
    original = optimize(b, 10, p, np.zeros(4), solar, terminal, False)
    expected = (
        DT * (p @ original[:, 3] - (original[:, 0] + original[:, 1]).sum())
        + terminal * (original[-1, 5] - 10)
        - DT * (p @ np.minimum(solar, 15))
    )
    result = solve_scenarios(b, 10, np.stack([p, solar], axis=1)[None], terminal)
    assert result.expected_return == pytest.approx(expected, abs=1e-5)
    energy = 10
    cash = 0
    for row, price, pv in zip(result.controls, p, solar):
        r = transition(b, energy, [row[0], row[1], 0, row[2] * pv], price, 0, pv)
        assert r["projection_mw"] < 1e-5
        assert r["energy_mwh"] == pytest.approx(row[3], abs=1e-6)
        energy = r["energy_mwh"]
        cash += r["reward_aud"]
    assert cash + terminal * (energy - 10) - DT * (
        p @ np.minimum(solar, 15)
    ) == pytest.approx(result.expected_return, abs=1e-5)


def test_duplicate_paths_and_order_do_not_change_economic_optimum():
    b = Battery()
    paths = np.array([[[0.0, 0], [200, 0]], [[200.0, 0], [0, 0]]])
    a = solve_scenarios(b, 1, paths, 0, 0.25)
    reverse = solve_scenarios(b, 1, paths[::-1], 0, 0.25)
    duplicated = solve_scenarios(b, 1, np.repeat(paths, 2, axis=0), 0, 0.25)
    assert a.objective == pytest.approx(reverse.objective, abs=1e-5)
    assert a.objective == pytest.approx(duplicated.objective, abs=1e-5)
    assert a.controls.shape == (2, 5)  # no scenario-indexed future decisions


def test_shared_controls_cannot_earn_average_per_path_foresight():
    b = Battery(
        power_mw=1,
        capacity_mwh=1,
        initial_mwh=0,
        eta_charge=1,
        eta_discharge=1,
        degradation_aud_mwh=0,
    )
    paths = np.array([[[0.0, 0], [120, 0]], [[120.0, 0], [0, 0]]])
    shared = solve_scenarios(b, 0, paths, 0)
    cheating = np.mean(
        [solve_scenarios(b, 0, path[None], 0).expected_return for path in paths]
    )
    assert shared.expected_return < cheating - 1


def test_cvar_penalty_reduces_scenario_tail_loss():
    b = Battery()
    paths = np.array(
        [
            [[0.0, 5], [200, 0]],
            [[0.0, 0], [-200, 0]],
            [[100.0, 0], [300, 0]],
            [[0.0, 0], [50, 0]],
        ]
    )
    neutral = solve_scenarios(b, 10, paths, 100)
    risk = solve_scenarios(b, 10, paths, 100, 1.0)
    assert risk.cvar_loss <= neutral.cvar_loss + 1e-5
    assert risk.expected_return <= neutral.expected_return + 1e-5


def test_joint_residual_calibration_and_future_independence():
    n = 1100
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01", periods=n, freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": np.sin(np.arange(n) / 20) * 100,
            "RAISE6SECRRP": np.ones(n),
            "solar_mw": np.maximum(np.sin(np.arange(n) / 50), 0) * 20,
        }
    )
    model = JointResidualBootstrap(horizon=12, scenarios=4).fit(frame, 600, 850)
    assert (model.origins + model.horizon <= 850).all()
    before = model.point_cube(frame, 900, 910)[0].copy()
    paths, indices = model.paths(before, 900, frame.timestamp.iloc[900])
    np.testing.assert_allclose(
        paths[:, :, 0] - before[None, :, 0], model.residuals[indices, :, 0]
    )
    frame.loc[900:, ["RRP", "solar_mw"]] = 99999
    np.testing.assert_allclose(before, model.point_cube(frame, 900, 910)[0])
    after, selected = model.paths(before, 900, frame.timestamp.iloc[900])
    np.testing.assert_allclose(after, paths)
    np.testing.assert_array_equal(indices, selected)
    with pytest.raises(ValueError):
        model.point_cube(frame, 849, 900)


def test_all_scenario_grid_and_energy_constraints():
    b = Battery()
    rng = np.random.default_rng(7)
    paths = np.stack(
        [rng.uniform(-100, 400, (8, 12)), rng.uniform(0, 20, (8, 12))], axis=2
    )
    plan = solve_scenarios(b, 10, paths, 80, 0.25)
    c, d, f, e, z = plan.controls.T
    for path in paths:
        export = path[:, 1] * (1 - f) + d - c
        assert (export <= 15 + 1e-6).all() and (export >= -15 - 1e-6).all()
    assert (np.minimum(c, d) < 1e-6).all()
    np.testing.assert_allclose(
        e, np.r_[10, e[:-1]] + 0.95 * c * DT - d * DT / 0.95, atol=1e-6
    )


def test_single_path_cvar_is_negative_return_and_preserves_economic_solution():
    b = Battery()
    paths = np.array([[[0.0, 20], [250, 5], [-30, 0], [100, 0]]])
    neutral = solve_scenarios(b, 10, paths, 80)
    risk = solve_scenarios(b, 10, paths, 80, 1.0)
    assert risk.expected_return == pytest.approx(neutral.expected_return, abs=1e-5)
    assert risk.cvar_loss == pytest.approx(-risk.expected_return, abs=1e-5)


def test_refitting_residual_library_cannot_see_validation_or_test_targets():
    n = 1100
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01", periods=n, freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": np.sin(np.arange(n) / 20) * 100,
            "RAISE6SECRRP": np.ones(n),
            "solar_mw": np.maximum(np.sin(np.arange(n) / 50), 0) * 20,
        }
    )
    first = JointResidualBootstrap(horizon=12, scenarios=4).fit(frame, 600, 850)
    frame.loc[850:, ["RRP", "solar_mw"]] = 123456.0
    second = JointResidualBootstrap(horizon=12, scenarios=4).fit(frame, 600, 850)
    np.testing.assert_allclose(first.residuals, second.residuals)
    np.testing.assert_allclose(
        first.model.model[-1].coef_, second.model.model[-1].coef_
    )
