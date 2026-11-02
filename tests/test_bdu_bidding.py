"""Tests for AEMO IESS BDU Bidding Module with Physical Inventory Coupling."""
import pytest
import numpy as np
from solar_bidding.bdu_bidding import (
    BDUBand,
    BDUBid,
    construct_bdu_bid_from_target,
    clear_bdu_bid,
    MARKET_FLOOR_AUD,
    MARKET_CAP_AUD,
)


def test_bdu_bid_validation_valid():
    """Test valid 10-band consumption and generation bid curves."""
    c_bands = [BDUBand(band_id=i, mw=1.0, price_aud_mwh=float(-100 + i * 10)) for i in range(1, 11)]
    g_bands = [BDUBand(band_id=i, mw=1.0, price_aud_mwh=float(50 + i * 100)) for i in range(1, 11)]
    bid = BDUBid(consumption_bands=c_bands, generation_bands=g_bands)
    assert bid.validate(10.0, 10.0) is True


def test_bdu_bid_validation_non_monotonic():
    """Test rejection of non-monotonic prices."""
    c_bands = [
        BDUBand(band_id=1, mw=5.0, price_aud_mwh=10.0),
        BDUBand(band_id=2, mw=5.0, price_aud_mwh=5.0),  # non-monotonic
    ]
    g_bands = [BDUBand(band_id=1, mw=10.0, price_aud_mwh=50.0)]
    bid = BDUBid(consumption_bands=c_bands, generation_bands=g_bands)
    with pytest.raises(ValueError, match="Non-monotonic"):
        bid.validate(10.0, 10.0)


def test_bdu_inventory_coupling_empty_battery():
    """Empty battery must have 0 discharge capacity in generation bands."""
    bid = construct_bdu_bid_from_target(
        target_charge_mw=0.0,
        target_discharge_mw=5.0,  # requested 5 MW discharge but empty!
        predicted_price=200.0,
        current_energy_mwh=0.0,  # empty
        capacity_mwh=20.0,
        power_mw=10.0,
    )
    # Total generation volume must be 0 MW
    total_g = sum(b.mw for b in bid.generation_bands)
    assert abs(total_g) < 1e-5
    
    # Clearing against high price must yield 0 discharge
    _, d_cleared = clear_bdu_bid(bid, spot_price=5000.0)
    assert d_cleared == 0.0


def test_bdu_inventory_coupling_full_battery():
    """Full battery must have 0 charge capacity in consumption bands."""
    bid = construct_bdu_bid_from_target(
        target_charge_mw=10.0,  # requested 10 MW charge but full!
        target_discharge_mw=0.0,
        predicted_price=-50.0,
        current_energy_mwh=20.0,  # full
        capacity_mwh=20.0,
        power_mw=10.0,
    )
    # Total consumption volume must be 0 MW
    total_c = sum(b.mw for b in bid.consumption_bands)
    assert abs(total_c) < 1e-5
    
    # Clearing against negative price must yield 0 charge
    c_cleared, _ = clear_bdu_bid(bid, spot_price=-500.0)
    assert c_cleared == 0.0


def test_construct_bdu_bid_and_clear_normal():
    """Normal SOC (10 MWh) should allow charging or discharging."""
    bid = construct_bdu_bid_from_target(
        target_charge_mw=8.0,
        target_discharge_mw=0.0,
        predicted_price=20.0,
        current_energy_mwh=10.0,
        capacity_mwh=20.0,
        power_mw=10.0,
    )
    # If spot is $15/MWh (below bid price $20), target charge clears
    c_cleared, d_cleared = clear_bdu_bid(bid, spot_price=15.0)
    assert c_cleared >= 8.0
    assert d_cleared == 0.0
