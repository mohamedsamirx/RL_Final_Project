"""Unit tests for Adaptive Safe Policy Improvement (SPI) Meta-Selector."""
import numpy as np
import pandas as pd
import pytest

from solar_bidding.model import Battery
from scripts.adaptive_safe_selector import (
    execute_recourse_joint,
    run_adaptive_spi_selector,
)


def test_spi_hurdle_blocks_low_spread_battery_churn():
    """Verify that when predicted spread does not clear hurdle, battery remains idle."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    
    # Tiny spread of 1 AUD/MWh (below physical hurdle ~2.2 AUD/MWh)
    N = 10
    cand_cube = np.zeros((N, 72, 3))
    cand_cube[:, :, 0] = 50.0  # flat 50
    cand_cube[:, 10, 0] = 51.0 # 1 AUD spread
    
    base_cube = np.zeros((N, 72, 3))
    base_cube[:, :, 0] = 50.0
    
    dates = pd.date_range("2026-01-01", periods=100, freq="5min")
    df = pd.DataFrame({
        "timestamp": dates,
        "RRP": np.full(100, 50.0),
        "RAISE6SECRRP": np.zeros(100),
        "solar_mw": np.full(100, 10.0),
    })
    
    activation = np.zeros(N)
    
    df_res, n_cand, n_base = run_adaptive_spi_selector(
        df, cand_cube, base_cube, b, terminal=50.0, activation=activation,
        test_start=20, test_len=N, base_mode="passive", kappa=0.25, spike_guard=False
    )
    
    assert n_base == N # All fall back to safe baseline!
    assert n_cand == 0
    assert (df_res["charge_mw"] == 0.0).all()
    assert (df_res["discharge_mw"] == 0.0).all()
    assert (df_res["degradation_aud"] == 0.0).all()


def test_spi_hurdle_executes_high_spread_arbitrage():
    """Verify that when predicted spread exceeds dynamic hurdle, candidate dispatch is executed."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    
    N = 10
    cand_cube = np.zeros((N, 72, 3))
    # High spread: charge at 10 AUD, discharge at 200 AUD
    cand_cube[:, :12, 0] = 10.0
    cand_cube[:, 24:36, 0] = 200.0
    cand_cube[:, 36:, 0] = 50.0
    
    base_cube = np.zeros((N, 72, 3))
    base_cube[:, :, 0] = 50.0
    
    dates = pd.date_range("2026-01-01", periods=100, freq="5min")
    df = pd.DataFrame({
        "timestamp": dates,
        "RRP": np.full(100, 10.0),
        "RAISE6SECRRP": np.zeros(100),
        "solar_mw": np.full(100, 10.0),
    })
    
    activation = np.zeros(N)
    
    df_res, n_cand, n_base = run_adaptive_spi_selector(
        df, cand_cube, base_cube, b, terminal=50.0, activation=activation,
        test_start=20, test_len=N, base_mode="passive", kappa=0.15, spike_guard=False
    )
    
    assert n_cand == N # All executed candidate policy!
    assert n_base == 0
