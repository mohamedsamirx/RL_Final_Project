"""Guard channel isolation and hindsight boundary in forensic interventions."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_spike_forensics import intervention, execute_plan
from solar_bidding.model import Battery


def test_channel_interventions_do_not_change_solar_or_mutate_inputs():
    point = np.arange(12.0).reshape(4, 3)
    truth = point + 100
    original = point.copy()
    for name, channels in [
        ("forecast", []),
        ("p_truth", [0]),
        ("q_truth", [1]),
        ("pq_truth", [0, 1]),
    ]:
        result = intervention(point, truth, name)
        for j in range(3):
            np.testing.assert_array_equal(
                result[:, j], truth[:, j] if j in channels else point[:, j]
            )
    np.testing.assert_array_equal(point, original)


def test_current_and_future_q_interventions_are_disjoint():
    point = np.zeros((3, 3))
    truth = np.ones((3, 3))
    current = intervention(point, truth, "q_current_truth")
    future = intervention(point, truth, "q_future_truth")
    np.testing.assert_array_equal(current[:, 1], [1, 0, 0])
    np.testing.assert_array_equal(future[:, 1], [0, 1, 1])
    np.testing.assert_array_equal(
        current + future, intervention(point, truth, "q_truth")
    )


def test_unknown_intervention_fails():
    with pytest.raises(ValueError):
        intervention(np.zeros((2, 3)), np.zeros((2, 3)), "deployable_oracle")


def test_actual_plan_settlement_does_not_credit_forecast_return():
    b = Battery()
    # A 1 MW discharge for 5 min: actual cash less wear, and actual inventory mark.
    control = np.array([[0.0, 1.0, 0.0, 10 - 1 / (12 * b.eta_discharge), 0.0, 0.0]])
    actual = execute_plan(b, 10.0, control, np.array([[120.0, 999.0, 0.0]]), 60.0)
    expected = (120.0 - b.degradation_aud_mwh) / 12 - 60.0 / (12 * b.eta_discharge)
    assert actual == pytest.approx(expected)


def test_correcting_only_reserve_forecast_can_reduce_actual_value():
    """A two-step counterexample to monotone value from partial price truth."""
    from solar_bidding.fcas import solve_joint

    b = Battery(
        power_mw=1,
        capacity_mwh=1 / 12,
        initial_mwh=1 / 12,
        eta_charge=1,
        eta_discharge=1,
        degradation_aud_mwh=0,
        connection_mw=1,
    )
    predicted = np.array([[10.0, 2.0, 0.0], [9.0, 0.0, 0.0]])
    truth = np.array([[10.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    wrong = solve_joint(b, b.initial_mwh, predicted[None], 0.0, reserve_limit=1.0)
    corrected_q = predicted.copy()
    corrected_q[:, 1] = truth[:, 1]
    partial = solve_joint(b, b.initial_mwh, corrected_q[None], 0.0, reserve_limit=1.0)
    both = solve_joint(b, b.initial_mwh, truth[None], 0.0, reserve_limit=1.0)
    assert wrong.controls[0, 5] == pytest.approx(1.0)
    assert partial.controls[0, 1] == pytest.approx(1.0)
    assert execute_plan(b, b.initial_mwh, wrong.controls, truth, 0.0) == pytest.approx(
        100 / 12
    )
    assert execute_plan(
        b, b.initial_mwh, partial.controls, truth, 0.0
    ) == pytest.approx(10 / 12)
    assert execute_plan(b, b.initial_mwh, both.controls, truth, 0.0) == pytest.approx(
        100 / 12
    )
