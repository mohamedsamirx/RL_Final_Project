"""Tests for V9 Physical Execution and Combined Constraint Invariants."""
import pytest
import numpy as np
from solar_bidding.model import Battery, DT
from solar_bidding.fcas import execute_joint
from solar_bidding.bdu_bidding import (
    BDUBand,
    BDUBid,
    construct_simple_contingent_bid,
    construct_multi_band_bdu_bid,
    compute_physical_availability,
    clear_bdu_bid,
    MARKET_FLOOR_AUD,
    MARKET_CAP_2025_AUD,
)


def test_combined_power_limit_rejection():
    """Combined discharge + reserve must not exceed battery power rating (10 MW)."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0)
    
    # Discharge 8 MW + Reserve 4 MW = 12 MW > 10 MW: MUST RAISE!
    control_invalid = np.array([0.0, 8.0, 0.0, 10.0, 1.0, 4.0])
    with pytest.raises(ValueError, match="Insufficient power headroom"):
        execute_joint(b, initial=10.0, control=control_invalid, price=100.0, reserve_price=10.0, solar=10.0, activation=0.0)


def test_simultaneous_charge_and_discharge_rejection():
    """Simultaneous charging and discharging must be rejected."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0)
    control_invalid = np.array([5.0, 5.0, 0.0, 10.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="simultaneous charge/discharge"):
        execute_joint(b, initial=10.0, control=control_invalid, price=50.0, reserve_price=0.0, solar=10.0, activation=0.0)


def test_energy_exhaustion_rejection():
    """Discharging more energy than physically stored must be rejected, never silently clipped."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=0.2)
    # 5 MW discharge over 5 min requires 5 * (5/60) / 0.95 = 0.4386 MWh > 0.2 MWh: MUST RAISE!
    control_invalid = np.array([0.0, 5.0, 0.0, 0.2, 1.0, 0.0])
    with pytest.raises(ValueError, match="Energy limits violated"):
        execute_joint(b, initial=0.2, control=control_invalid, price=100.0, reserve_price=0.0, solar=0.0, activation=0.0)


def test_reserve_energy_sustain_guard():
    """Committing reserve without holding sufficient energy floor must be rejected."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=0.2)
    # 4 MW reserve requires holding 4 * (5/60) / 0.95 = 0.3508 MWh > 0.2 MWh: MUST RAISE!
    control_invalid = np.array([0.0, 0.0, 0.0, 0.2, 0.0, 4.0])
    with pytest.raises(ValueError, match="Insufficient energy for enabled reserve"):
        execute_joint(b, initial=0.2, control=control_invalid, price=100.0, reserve_price=10.0, solar=0.0, activation=0.0)


def test_bdu_cross_direction_convexity():
    """AEMO EMMS Rule: max consumption price must be <= min generation price."""
    # Invalid: consumption price ($60) > generation price ($50)
    c_bands = [BDUBand(band_id=1, mw=5.0, price_aud_mwh=60.0)]
    g_bands = [BDUBand(band_id=1, mw=5.0, price_aud_mwh=50.0)]
    bid = BDUBid(consumption_bands=c_bands, generation_bands=g_bands)
    with pytest.raises(ValueError, match="Cross-direction bid convexity violated"):
        bid.validate(10.0, 10.0)


def test_bdu_physical_availability_with_reserve():
    """Reserve commitment R_t strictly reduces allowable generation band volume."""
    # 10 MWh stored, 4 MW reserve committed
    avail_c, avail_d = compute_physical_availability(
        current_energy_mwh=10.0,
        reserve_mw=4.0,
        capacity_mwh=20.0,
        power_mw=10.0,
    )
    # Available discharge must not exceed 10 - 4 = 6 MW
    assert avail_d <= 6.0 + 1e-5
    
    bid = construct_multi_band_bdu_bid(
        target_charge_mw=0.0,
        target_discharge_mw=10.0,  # requested 10 MW but 4 MW reserved
        predicted_price=100.0,
        current_energy_mwh=10.0,
        reserve_mw=4.0,
    )
    # Total generation volume must be <= 6 MW
    total_g = sum(b.mw for b in bid.generation_bands)
    assert total_g <= 6.0 + 1e-4
    
    # Combined power: cleared discharge + reserve (6 + 4) = 10 MW <= power_mw
    _, d_cleared = clear_bdu_bid(bid, spot_price=1000.0)
    assert d_cleared + 4.0 <= 10.0 + 1e-4
