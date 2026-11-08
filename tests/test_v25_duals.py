"""Numerical checks for V25 full-LP reserve duals and chronological splits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from solar_bidding.baseline_bids import GRID6  # noqa: E402
from solar_bidding.model import Battery  # noqa: E402
from solar_bidding.scenario_lp import (  # noqa: E402
    solve_hypograph_continuation_scenario_lp_bid,
)

from v25_common import (  # noqa: E402
    CUTOFF,
    EVENTS,
    TEST_EVENTS,
    TRAIN_EVENTS,
    VALID_BASELINE_EVENTS,
    VALID_EVENTS,
    VALID_SHIELD_EVENTS,
    quantile_reserve,
)


def _battery() -> Battery:
    return Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )


def _constant_frame(price: float = 300.0, n: int = 400) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2025-01-01", periods=n, freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": np.full(n, price),
            "RAISE6SECRRP": np.zeros(n),
            "solar_mw": np.zeros(n),
        }
    )


def _solve(
    frame,
    energy: float,
    reserve: float,
    slope: float = 100.0,
    *,
    num_scenarios: int = 1,
    p_d_grid=GRID6,
):
    sink = []
    solve_hypograph_continuation_scenario_lp_bid(
        frame,
        len(frame) - 1,
        energy,
        _battery(),
        23200.0,
        slopes=np.array([slope]),
        intercepts=np.array([0.0]),
        beta_cvar=0.0,
        num_scenarios=num_scenarios,
        include_tail_anchors=False,
        reserve_mwh=reserve,
        reserve_price_threshold=5000.0,
        p_d_grid=np.asarray(p_d_grid, dtype=float),
        diagnostics_sink=sink,
    )
    return sink[0]


def test_single_scenario_dual_matches_one_step_formula():
    frame = _constant_frame(price=300.0)
    diag = _solve(frame, energy=6.2, reserve=6.0, slope=100.0)
    detail = diag["reserve_duals"][0]
    expected = 0.94868 * (300.0 - 10.0) - 100.0
    assert detail["binding"]
    assert np.isclose(detail["shadow_price_aud_mwh"], expected, rtol=1e-9, atol=1e-9)
    assert np.isclose(detail["marginal_cost_aud_mwh"], -expected, rtol=1e-9, atol=1e-9)


def test_slack_reserve_row_has_zero_dual():
    frame = _constant_frame(price=300.0)
    diag = _solve(frame, energy=19.0, reserve=6.0, slope=100.0)
    detail = diag["reserve_duals"][0]
    assert not detail["binding"]
    assert abs(detail["shadow_price_aud_mwh"]) < 1e-9
    assert detail["slack_mwh"] > 0.0


def test_power_limit_can_make_reserve_row_slack():
    frame = _constant_frame(price=300.0)
    # With a 5 MW power limit and 5-minute intervals, the one-interval
    # dischargeable energy is 5 * (1/12) / 0.94868 = 0.439 MWh.  At E=7 the
    # reserve row is slack; at E=6.2 it binds.
    slack = _solve(frame, energy=7.0, reserve=6.0, slope=100.0)
    binding = _solve(frame, energy=6.2, reserve=6.0, slope=100.0)
    assert slack["reserve_duals"][0]["shadow_price_aud_mwh"] == 0.0
    assert binding["reserve_duals"][0]["shadow_price_aud_mwh"] > 0.0


def test_full_lp_dual_matches_finite_difference_of_profit():
    frame = _constant_frame(price=300.0)
    reserve = 6.0
    h = 1e-3
    base = _solve(frame, energy=6.2, reserve=reserve, slope=100.0)
    lower = _solve(frame, energy=6.2, reserve=reserve - h, slope=100.0)
    finite_difference = (lower["lp_profit_aud"] - base["lp_profit_aud"]) / h
    dual = base["reserve_duals"][0]["shadow_price_aud_mwh"]
    assert np.isclose(finite_difference, dual, rtol=1e-6, atol=1e-5)


def test_energy_below_floor_has_positive_rhs_dual_but_zero_reserve_derivative():
    frame = _constant_frame(price=300.0)
    h = 1e-3
    base = _solve(frame, energy=5.0, reserve=6.0, slope=100.0)
    lower = _solve(frame, energy=5.0, reserve=6.0 - h, slope=100.0)
    upper = _solve(frame, energy=5.0, reserve=6.0 + h, slope=100.0)
    dual = base["reserve_duals"][0]["shadow_price_aud_mwh"]
    assert dual > 0.0
    assert base["reserve_duals"][0]["tight"]
    assert np.isclose(lower["lp_profit_aud"], base["lp_profit_aud"])
    assert np.isclose(upper["lp_profit_aud"], base["lp_profit_aud"])


def test_reserve_derivative_at_floor_is_one_sided():
    frame = _constant_frame(price=300.0)
    h = 1e-3
    base = _solve(frame, energy=6.0, reserve=6.0, slope=100.0)
    lower = _solve(frame, energy=6.0, reserve=6.0 - h, slope=100.0)
    upper = _solve(frame, energy=6.0, reserve=6.0 + h, slope=100.0)
    dual = base["reserve_duals"][0]["shadow_price_aud_mwh"]
    left = (base["lp_profit_aud"] - lower["lp_profit_aud"]) / h
    right = (upper["lp_profit_aud"] - base["lp_profit_aud"]) / h
    assert np.isclose(left, -dual, rtol=1e-6, atol=1e-5)
    assert np.isclose(right, 0.0, atol=1e-6)


def test_multi_scenario_dual_matches_mean_gap():
    frame = _constant_frame(price=200.0)
    t = len(frame) - 1
    frame.loc[t - 288, "RRP"] = 300.0
    frame.loc[t - 1, "RRP"] = 200.0
    diag = _solve(
        frame,
        energy=6.2,
        reserve=6.0,
        slope=200.0,
        num_scenarios=2,
        p_d_grid=(85.0, 5000.0),
    )
    expected = 0.5 * (
        0.94868 * (300.0 - 10.0) - 200.0
        + 0.94868 * (200.0 - 10.0) - 200.0
    )
    detail = diag["reserve_duals"][0]
    assert detail["binding"]
    assert np.isclose(detail["shadow_price_aud_mwh"], expected, rtol=1e-6, atol=1e-6)


def test_multi_scenario_dual_only_counts_clearing_scenarios():
    frame = _constant_frame(price=50.0)
    t = len(frame) - 1
    frame.loc[t - 288, "RRP"] = 300.0
    frame.loc[t - 1, "RRP"] = 50.0
    diag = _solve(
        frame,
        energy=6.2,
        reserve=6.0,
        slope=200.0,
        num_scenarios=2,
        p_d_grid=(85.0, 5000.0),
    )
    expected = 0.5 * (0.94868 * (300.0 - 10.0) - 200.0)
    assert np.isclose(
        diag["reserve_duals"][0]["shadow_price_aud_mwh"],
        expected,
        rtol=1e-6,
        atol=1e-6,
    )


def test_v25_roles_are_strictly_chronological():
    assert set(TRAIN_EVENTS).isdisjoint(VALID_EVENTS)
    assert set(TRAIN_EVENTS).isdisjoint(TEST_EVENTS)
    assert set(VALID_EVENTS).isdisjoint(TEST_EVENTS)
    for name in TRAIN_EVENTS + VALID_EVENTS:
        start = pd.Timestamp(EVENTS[name]["start"], tz="Etc/GMT-10")
        assert start < CUTOFF, name
    for name in TEST_EVENTS:
        start = pd.Timestamp(EVENTS[name]["start"], tz="Etc/GMT-10")
        assert start >= CUTOFF, name
    assert set(VALID_BASELINE_EVENTS).isdisjoint(VALID_SHIELD_EVENTS)
    assert set(VALID_BASELINE_EVENTS) | set(VALID_SHIELD_EVENTS) == set(VALID_EVENTS)
    assert EVENTS["nov_2026"]["role"] == "test"
    assert "nov_2026" in TEST_EVENTS


def test_quantile_reserve_is_causal():
    frame = _constant_frame(price=100.0, n=400)
    frame.loc[340:, "RRP"] = 20_000.0
    spec = dict(q_level=0.95, trigger=300.0, r_high=9.0, r_low=0.0)
    early = quantile_reserve(frame, 300, spec)
    late = quantile_reserve(frame, 360, spec)
    assert early == 0.0
    assert late == 9.0
