import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spo_intervention_core import CoordinateAdam, physical_gradient  # noqa: E402


def test_coordinate_initialization_is_identical_and_update_obeys_chain_rule():
    initial = np.arange(12, dtype=float).reshape(2, 3, 2) / 10
    gradient = np.linspace(-2, 3, 12).reshape(2, 3, 2)
    scale = np.array([70., 2.])
    optimizer = CoordinateAdam(initial, scale)
    np.testing.assert_array_equal(optimizer.weights, initial)
    norm, coordinate_norm, _ = optimizer.update(gradient, .001, 10)
    expected = initial - scale * .001 * (gradient * scale) / (np.abs(gradient * scale) + 1e-8)
    np.testing.assert_allclose(optimizer.weights, expected, atol=1e-14)
    assert norm == np.linalg.norm(gradient)
    assert coordinate_norm == np.linalg.norm(gradient * scale)


def test_physical_adam_matches_legacy_weight_update_over_multiple_steps():
    initial = np.ones((2, 3, 2))
    optimizer = CoordinateAdam(initial, np.ones(2))
    weights, m, v = initial.copy(), np.zeros_like(initial), np.zeros_like(initial)
    rng = np.random.default_rng(10)
    for step in range(1, 8):
        g = rng.normal(size=initial.shape) * 20
        clipped = g * min(1, 10 / np.linalg.norm(g))
        m = .9 * m + .1 * clipped
        v = .999 * v + .001 * clipped ** 2
        weights -= .01 * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
        optimizer.update(g, .01, 10)
        np.testing.assert_allclose(optimizer.weights, weights, atol=1e-14)


def test_clipping_chain_rule_and_physical_anchor_against_finite_difference():
    x = np.array([1., .3])
    weights = np.array([[[1., -2.], [2., 3.]], [[.2, .2], [.2, .2]]])
    initial = weights - .1
    g = np.array([[2., 4.], [-1., 3.]])
    lower, upper, anchor = np.array([-10., 0.]), 20., .001
    raw = np.einsum('f,fhc->hc', x, weights)
    gradient, mask = physical_gradient(x, raw, g, weights, initial, 'exact_clip', lower, upper, anchor)
    def loss(w):
        predicted = np.clip(np.einsum('f,fhc->hc', x, w), lower, upper)
        return (predicted * g).sum() + anchor / 2 * np.square(w - initial).sum()
    for index in np.ndindex(weights.shape):
        plus, minus = weights.copy(), weights.copy()
        plus[index] += 1e-5
        minus[index] -= 1e-5
        np.testing.assert_allclose(gradient[index], (loss(plus)-loss(minus))/2e-5, atol=1e-8)
    assert not mask[0, 1]
    straight, _ = physical_gradient(x, raw, g, weights, initial, 'straight_through', lower, upper, anchor)
    assert straight[0, 0, 1] > gradient[0, 0, 1]


@pytest.mark.parametrize('scale', [[0, 1], [np.nan, 1], [1]])
def test_invalid_scaling_rejected(scale):
    with pytest.raises(ValueError):
        CoordinateAdam(np.zeros((2, 3, 2)), scale)


def test_scaling_price_channels_is_not_scaling_the_complete_objective():
    from dataclasses import replace
    from solar_bidding.fcas import solve_joint
    from solar_bidding.model import Battery
    b = Battery()
    base = solve_joint(b, 10, np.array([[[70., 0., 0.]]]), 80., 0.)
    prices_only = solve_joint(b, 10, np.array([[[140., 0., 0.]]]), 80., 0.)
    all_costs = solve_joint(replace(b, degradation_aud_mwh=2.), 10,
                            np.array([[[140., 0., 0.]]]), 160., 0.)
    assert base.controls[0, 1] == 0
    assert prices_only.controls[0, 1] > 9.99
    assert all_costs.controls[0, 1] == 0


def test_scaled_coordinates_equal_physical_adam_with_channel_rates_and_epsilon():
    initial = np.ones((2, 3, 2))
    scale = np.array([70., 2.])
    optimizer = CoordinateAdam(initial, scale)
    w, m, v = initial.copy(), np.zeros_like(initial), np.zeros_like(initial)
    rng = np.random.default_rng(12)
    for step in range(1, 10):
        gradient = rng.normal(size=w.shape) * 10 + .001 * (w-initial)
        g = gradient * min(1, 10 / np.linalg.norm(gradient))
        m = .9*m + .1*g
        v = .999*v + .001*g**2
        w -= (.001*scale) * (m/(1-.9**step)) / (np.sqrt(v/(1-.999**step)) + 1e-8/scale)
        optimizer.update(gradient, .001, 10)
        np.testing.assert_allclose(optimizer.weights, w, atol=1e-13)
