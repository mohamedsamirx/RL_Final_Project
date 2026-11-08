"""Numerical checks for the reserve–learning substitution theorem."""

from __future__ import annotations

import numpy as np

ETA = 0.95
W = 10.0
DT = 5.0 / 60.0
EMAX = 20.0


def value(E, a, b):
    return a * E - 0.5 * b * E * E


def marginal(E, a, b):
    return a - b * E


def unconstrained_discharge(E, p, a, b):
    A = ETA * (p - W)
    if p <= W:
        return 0.0
    target = (a - A) / b
    return float(np.clip(ETA / DT * (E - target), 0.0, E * ETA / DT))


def shielded_value(E, R, p, a, b):
    d_star = unconstrained_discharge(E, p, a, b)
    d_shield = max(0.0, (E - R) * ETA / DT)
    d = min(d_star, d_shield)
    return (p - W) * d * DT + value(E - d * DT / ETA, a, b)


def test_substitution_shadow_price_matches_finite_difference():
    E, p, a, b, R = 15.0, 300.0, 300.0, 10.0, 6.0
    A = ETA * (p - W)
    lam = marginal(R, a, b)
    assert lam < A
    h = 1e-3
    derivative = (shielded_value(E, R + h, p, a, b) - shielded_value(E, R - h, p, a, b)) / (2 * h)
    assert np.isclose(-derivative, A - lam, rtol=1e-5, atol=1e-5)
    # In the binding region the discharge is set by R.
    d_star = unconstrained_discharge(E, p, a, b)
    d_shield = (E - R) * ETA / DT
    assert d_star > d_shield
    assert np.isclose(d_shield, (E - R) * ETA / DT)


def test_substitution_shield_is_slack_when_marginal_value_is_high():
    E, p, a, b, R = 15.0, 50.0, 300.0, 10.0, 0.0
    A = ETA * (p - W)
    lam = marginal(R, a, b)
    assert lam > A
    h = 1e-3
    derivative = (shielded_value(E, R + h, p, a, b) - shielded_value(E, R - h, p, a, b)) / (2 * h)
    assert abs(derivative) < 1e-5


def test_value_gap_when_both_shields_bind():
    E, p, R = 15.0, 300.0, 6.0
    a1, b1 = 300.0, 10.0
    a2, b2 = 320.0, 9.0
    A = ETA * (p - W)
    assert marginal(R, a1, b1) < A
    assert marginal(R, a2, b2) < A
    gap = shielded_value(E, R, p, a1, b1) - shielded_value(E, R, p, a2, b2)
    expected = value(R, a1, b1) - value(R, a2, b2)
    assert np.isclose(gap, expected, rtol=0, atol=1e-9)
    # Both actions are the same shield boundary.
    d1 = unconstrained_discharge(E, p, a1, b1)
    d2 = unconstrained_discharge(E, p, a2, b2)
    assert d1 > (E - R) * ETA / DT
    assert d2 > (E - R) * ETA / DT


def test_protection_cost_integral():
    E, p, a, b = 15.0, 300.0, 300.0, 10.0
    A = ETA * (p - W)
    R = 6.0
    r_grid = np.linspace(0.0, R, 4001)
    integrand = np.maximum(0.0, A - marginal(r_grid, a, b))
    integral = np.trapezoid(integrand, r_grid)
    unconstrained = shielded_value(E, 0.0, p, a, b)
    shielded = shielded_value(E, R, p, a, b)
    assert np.isclose(unconstrained - shielded, integral, rtol=1e-6, atol=1e-6)
