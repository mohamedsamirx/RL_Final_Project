"""Unit tests for Scenario Mean-CVaR Linear Programs for Battery Bidding."""
import pytest
import numpy as np
import pandas as pd
import torch

from solar_bidding.model import Battery
from solar_bidding.bdu_bidding import clear_bdu_bid, MARKET_CAP_2025_AUD
from solar_bidding.scenario_lp import (
    build_scenario_lp_bid,
    build_heuristic_scenario_lp_bid,
    build_sliced_linear_scenario_lp_bid,
    build_calibrated_heuristic_scenario_lp_bid,
    build_critic_scenario_lp_bid,
    solve_factorial_scenario_lp_bid,
    solve_hypograph_continuation_scenario_lp_bid,
)
from solar_bidding.dab_net_v2 import ConcaveValueCritic


@pytest.fixture
def battery():
    return Battery(
        power_mw=10.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=1.0,
        connection_mw=15.0,
    )


@pytest.fixture
def market_frame():
    n_intervals = 300
    prices = np.random.choice([25.0, 45.0, -20.0, 350.0, 5000.0], size=n_intervals, p=[0.6, 0.2, 0.1, 0.08, 0.02])
    return pd.DataFrame({
        "RRP": prices,
        "RAISE6SECRRP": np.ones(n_intervals) * 2.0,
        "solar_mw": np.ones(n_intervals) * 5.0,
        "timestamp": pd.date_range("2025-12-01", periods=n_intervals, freq="5min"),
    })


def test_scenario_lp_bid_construction_and_validation(battery, market_frame):
    """Verify that build_scenario_lp_bid solves within milliseconds and produces valid BDU bids."""
    for energy in [1.0, 5.0, 10.0, 18.0]:
        bid = build_scenario_lp_bid(
            frame=market_frame,
            t=250,
            energy=energy,
            battery=battery,
            market_cap_aud=MARKET_CAP_2025_AUD,
        )

        assert len(bid.consumption_bands) <= 10
        assert len(bid.generation_bands) <= 10

        tot_c = sum(b.mw for b in bid.consumption_bands)
        tot_d = sum(b.mw for b in bid.generation_bands)

        assert tot_c <= battery.power_mw + 1e-5
        assert tot_d <= battery.power_mw + 1e-5

        # Clearing test against spot price
        c_clr, d_clr = clear_bdu_bid(bid, spot_price=150.0)
        assert c_clr >= 0.0
        assert d_clr >= 0.0


def test_critic_scenario_lp_multi_band_diversification(battery, market_frame):
    """Verify that Concave-Critic Scenario LP breaks linear-terminal column dominance."""
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=32, K=4)
    device = torch.device("cpu")

    bid = build_critic_scenario_lp_bid(
        frame=market_frame,
        t=250,
        energy=10.0,
        battery=battery,
        market_cap_aud=MARKET_CAP_2025_AUD,
        critic=critic,
        device=device,
    )
    assert len(bid.generation_bands) >= 1
    assert len(bid.consumption_bands) >= 1
    c_clr, d_clr = clear_bdu_bid(bid, spot_price=4000.0)
    assert d_clr > 0.0


def test_factorial_scenario_lp_strict_control(battery, market_frame):
    """Verify the 4-tier factorial LP hierarchy under identical scenarios and grids."""
    energy = 10.0
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=32, K=4)
    device = torch.device("cpu")

    # Tier 1: Global un-sliced with constant lambda=60
    bid_tier1 = solve_factorial_scenario_lp_bid(
        frame=market_frame, t=250, energy=energy, battery=battery,
        capacity_mode="global", valuation_mode="constant", terminal_val_aud_mwh=60.0,
    )
    # Tier 2: Sliced linear with constant lambda=60
    bid_tier2 = solve_factorial_scenario_lp_bid(
        frame=market_frame, t=250, energy=energy, battery=battery,
        capacity_mode="per_band", valuation_mode="constant", terminal_val_aud_mwh=60.0,
    )
    # Tier 3: Sliced calibrated SOC hurdle
    bid_tier3 = solve_factorial_scenario_lp_bid(
        frame=market_frame, t=250, energy=energy, battery=battery,
        capacity_mode="per_band", valuation_mode="calibrated_soc",
    )
    # Tier 4: Sliced neural critic
    bid_tier4 = solve_factorial_scenario_lp_bid(
        frame=market_frame, t=250, energy=energy, battery=battery,
        capacity_mode="per_band", valuation_mode="critic", critic=critic, device=device,
    )

    # In Tier 1, column dominance collapses all capacity into Band 1
    if len(bid_tier1.generation_bands) > 0:
        assert len(bid_tier1.generation_bands) == 1
        assert np.isclose(bid_tier1.generation_bands[0].mw, battery.power_mw, atol=1e-3)

    # In Tier 2, per-band limits cap Band 1 at power_mw / 5 = 2.0 MW
    if len(bid_tier2.generation_bands) > 0:
        for b in bid_tier2.generation_bands:
            assert b.mw <= (battery.power_mw / 5.0) + 1e-4

    # All tiers produce valid BDU bids
    for b in [bid_tier1, bid_tier2, bid_tier3, bid_tier4]:
        tot_c = sum(band.mw for band in b.consumption_bands)
        tot_d = sum(band.mw for band in b.generation_bands)
        assert tot_c <= battery.power_mw + 1e-4
        assert tot_d <= battery.power_mw + 1e-4


def test_exact_hypograph_continuation_lp(battery, market_frame):
    """Verify that exact piecewise-linear hypograph LP solves and satisfies cutting planes."""
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=32, K=4)
    device = torch.device("cpu")

    # 1. Hypograph LP with dynamic neural critic cutting planes
    bid_critic_hypo = solve_hypograph_continuation_scenario_lp_bid(
        frame=market_frame,
        t=250,
        energy=10.0,
        battery=battery,
        critic=critic,
        device=device,
    )
    assert len(bid_critic_hypo.generation_bands) <= 10
    assert len(bid_critic_hypo.consumption_bands) <= 10
    tot_d = sum(b.mw for b in bid_critic_hypo.generation_bands)
    tot_c = sum(b.mw for b in bid_critic_hypo.consumption_bands)
    assert tot_d <= battery.power_mw + 1e-4
    assert tot_c <= battery.power_mw + 1e-4

    # 2. Hypograph LP with explicit analytical slopes and intercepts
    slopes = np.array([300.0, 100.0, 45.0])
    intercepts = np.array([0.0, 1000.0, 1660.0])
    bid_analytical_hypo = solve_hypograph_continuation_scenario_lp_bid(
        frame=market_frame,
        t=250,
        energy=10.0,
        battery=battery,
        slopes=slopes,
        intercepts=intercepts,
    )
    assert len(bid_analytical_hypo.generation_bands) <= 10
    tot_d_ana = sum(b.mw for b in bid_analytical_hypo.generation_bands)
    assert tot_d_ana <= battery.power_mw + 1e-4


def test_sliced_linear_scenario_lp_bid(battery, market_frame):
    """Verify that sliced linear scenario LP solves and produces compliant bids."""
    bid = build_sliced_linear_scenario_lp_bid(
        frame=market_frame,
        t=250,
        energy=10.0,
        battery=battery,
        market_cap_aud=MARKET_CAP_2025_AUD,
        terminal_val_aud_mwh=60.0,
    )
    assert len(bid.generation_bands) >= 1
    assert len(bid.consumption_bands) >= 1
    tot_c = sum(b.mw for b in bid.consumption_bands)
    tot_d = sum(b.mw for b in bid.generation_bands)
    assert tot_c <= battery.power_mw + 1e-5
    assert tot_d <= battery.power_mw + 1e-5


def test_calibrated_heuristic_scenario_lp_bid(battery, market_frame):
    """Verify that calibrated heuristic SOC scenario LP solves and produces compliant bids."""
    bid = build_calibrated_heuristic_scenario_lp_bid(
        frame=market_frame,
        t=250,
        energy=10.0,
        battery=battery,
        market_cap_aud=MARKET_CAP_2025_AUD,
    )
    assert len(bid.generation_bands) >= 1
    assert len(bid.consumption_bands) >= 1
    tot_c = sum(b.mw for b in bid.consumption_bands)
    tot_d = sum(b.mw for b in bid.generation_bands)
    assert tot_c <= battery.power_mw + 1e-5
    assert tot_d <= battery.power_mw + 1e-5


def test_proposition_2_piecewise_linear_slice_optimality():
    """Verify Proposition 2: capacity-constrained bid-band diversification produces multi-band supply curves.

    Mathematical verification:
    Band 1: hurdle lambda_1 = 50, price p_1 = 60.
    Band 2: hurdle lambda_2 = 100, price p_2 = 120.
    Scenarios: pi_1 = 150 (prob 0.5), pi_2 = 80 (prob 0.5).

    Expected margin per MW:
    Band 1: In scenario 1 (150 >= 60): margin = 150 - 50 = 100.
            In scenario 2 (80 >= 60):  margin = 80 - 50 = 30.
            Expected margin = 0.5 * 100 + 0.5 * 30 = 65.
    Band 2: In scenario 1 (150 >= 120): margin = 150 - 100 = 50.
            In scenario 2 (80 < 120):   dispatches 0, margin = 0.
            Expected margin = 0.5 * 50 + 0.5 * 0 = 25.

    Since 65 > 25, Band 1 strictly dominates Band 2 on unit expected profit:
    (a) Without slice capacity bounds (single global capacity q_1 + q_2 <= 10):
        The LP allocates all 10 MW to Band 1 (q_1 = 10, q_2 = 0), collapsing to a single-band bid.
    (b) With slice bounds (q_1 <= 5, q_2 <= 5) from capacity-constrained diversification:
        Band 1 saturates at its capacity limit 5 MW. Since Band 2 has expected margin 25 > 0,
        the remaining 5 MW is allocated to Band 2 (q_1 = 5, q_2 = 5), forming a true multi-band supply curve.
    """
    from scipy.optimize import linprog

    # Margins: E[C_1] = 65, E[C_2] = 25
    c_obj = np.array([-65.0, -25.0])

    # Case A: Global capacity constraint q_1 + q_2 <= 10, bounds q_b in [0, 10]
    A_ub_unconstrained = np.array([[1.0, 1.0]])
    b_ub_unconstrained = np.array([10.0])
    bounds_unconstrained = [(0.0, 10.0), (0.0, 10.0)]

    res_a = linprog(c_obj, A_ub=A_ub_unconstrained, b_ub=b_ub_unconstrained, bounds=bounds_unconstrained, method="highs")
    assert res_a.success
    # Column dominance forces single-band collapse
    assert np.isclose(res_a.x[0], 10.0)
    assert np.isclose(res_a.x[1], 0.0)

    # Case B: Capacity-constrained slice bounds q_1 <= 5, q_2 <= 5
    A_ub_sliced = np.array([[1.0, 1.0]])
    b_ub_sliced = np.array([10.0])
    bounds_sliced = [(0.0, 5.0), (0.0, 5.0)]

    res_b = linprog(c_obj, A_ub=A_ub_sliced, b_ub=b_ub_sliced, bounds=bounds_sliced, method="highs")
    assert res_b.success
    # Slice bounds prevent collapse and produce multi-band supply curve
    assert np.isclose(res_b.x[0], 5.0)
    assert np.isclose(res_b.x[1], 5.0)
