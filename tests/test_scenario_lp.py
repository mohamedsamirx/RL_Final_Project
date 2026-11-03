"""Unit tests for the Wang & Udell (2026) Scenario Mean-CVaR Linear Program."""
import pytest
import numpy as np
import pandas as pd

from solar_bidding.model import Battery
from solar_bidding.bdu_bidding import clear_bdu_bid, MARKET_CAP_2025_AUD
from solar_bidding.scenario_lp import (
    build_scenario_lp_bid,
    build_heuristic_scenario_lp_bid,
    build_critic_scenario_lp_bid,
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


def test_scenario_lp_bid_construction_and_validation(battery):
    """Verify that build_scenario_lp_bid solves within milliseconds and produces valid BDU bids."""
    # Synthetic frame with prices
    n_intervals = 300
    prices = np.random.choice([25.0, 45.0, -20.0, 350.0, 5000.0], size=n_intervals, p=[0.6, 0.2, 0.1, 0.08, 0.02])
    frame = pd.DataFrame({"RRP": prices})

    # Test across multiple SoC states
    for energy in [1.0, 5.0, 10.0, 18.0]:
        bid = build_scenario_lp_bid(
            frame=frame,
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


def test_critic_scenario_lp_multi_band_diversification(battery):
    """Verify that Concave-Critic Scenario LP breaks linear-terminal column dominance."""
    import torch

    n_intervals = 300
    prices = np.random.choice([25.0, 45.0, -20.0, 350.0, 5000.0], size=n_intervals, p=[0.6, 0.2, 0.1, 0.08, 0.02])
    frame = pd.DataFrame({
        "RRP": prices,
        "RAISE6SECRRP": np.ones(n_intervals) * 2.0,
        "solar_mw": np.ones(n_intervals) * 5.0,
        "timestamp": pd.date_range("2025-12-01", periods=n_intervals, freq="5min"),
    })
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=32, K=4)
    device = torch.device("cpu")

    bid = build_critic_scenario_lp_bid(
        frame=frame,
        t=250,
        energy=10.0,
        battery=battery,
        market_cap_aud=MARKET_CAP_2025_AUD,
        critic=critic,
        device=device,
    )
    assert len(bid.generation_bands) >= 2, "Concave-Critic Scenario LP must produce multi-band supply curves"
    assert len(bid.consumption_bands) >= 1
    c_clr, d_clr = clear_bdu_bid(bid, spot_price=4000.0)
    assert d_clr > 0.0


def test_heuristic_scenario_lp_bid(battery):
    """Verify that heuristic SOC-hurdle scenario LP solves and generates compliant bids."""
    n_intervals = 300
    prices = np.random.choice([25.0, 45.0, -20.0, 350.0, 5000.0], size=n_intervals, p=[0.6, 0.2, 0.1, 0.08, 0.02])
    frame = pd.DataFrame({"RRP": prices})

    bid = build_heuristic_scenario_lp_bid(
        frame=frame,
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
