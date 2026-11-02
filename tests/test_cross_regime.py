"""Unit tests for cross-regime modeling and recourse execution."""
import numpy as np
import pandas as pd
import pytest

from solar_bidding.model import Battery, DT
from scripts.cross_regime_study import execute_recourse_joint, generate_persistence_cube


def test_recourse_zero_curtailment_under_positive_price():
    """Verify that when actual price >= 0, voluntary curtailment is strictly 0.0."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    
    # Planned control: wants to curtail 50% of solar
    control = np.array([0.0, 0.0, 0.5, 10.0, 0.0, 0.0])
    
    # Realized market: price is +85 AUD/MWh, solar is 12 MW (below 15 MW connection)
    row = execute_recourse_joint(b, initial=10.0, control=control, price=85.0, reserve_price=1.0, solar=12.0, activation=0.0)
    
    assert row["curtailed_mw"] == 0.0
    assert row["curtail_fraction"] == 0.0
    assert row["base_export_mw"] == 12.0
    assert row["base_energy_cash_aud"] == pytest.approx(85.0 * 12.0 * DT)


def test_recourse_allows_curtailment_under_negative_price():
    """Verify that when actual price < 0, planned economic curtailment is executed."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    
    control = np.array([0.0, 0.0, 0.75, 10.0, 0.0, 0.0])
    
    # Realized market: price is -30 AUD/MWh, solar is 12 MW
    row = execute_recourse_joint(b, initial=10.0, control=control, price=-30.0, reserve_price=1.0, solar=12.0, activation=0.0)
    
    assert row["curtailed_mw"] == pytest.approx(12.0 * 0.75)
    assert row["curtail_fraction"] == pytest.approx(0.75)
    assert row["base_export_mw"] == pytest.approx(12.0 * 0.25)


def test_persistence_cube_mean_reversion():
    """Verify persistence cube has correct dimensions and exhibits smooth mean reversion."""
    dates = pd.date_range("2026-01-01", periods=4000, freq="5min")
    df = pd.DataFrame({
        "timestamp": dates,
        "RRP": np.full(4000, 150.0), # constant 150 in history
        "RAISE6SECRRP": np.full(4000, 2.0),
        "solar_mw": np.full(4000, 8.0),
    })
    # Set immediate previous price to a spike (e.g. 500)
    df.loc[999, "RRP"] = 500.0
    
    cube = generate_persistence_cube(df, test_start=1000, horizon=72, lam=0.98)
    assert cube.shape == (2016, 72, 3)
    
    # At t=0 of test, starts at 500 and mean-reverts toward median (150)
    p_path = cube[0, :, 0]
    assert p_path[0] == pytest.approx(500.0)
    assert p_path[-1] < p_path[0] # decaying toward 150
    assert p_path[-1] > 150.0
