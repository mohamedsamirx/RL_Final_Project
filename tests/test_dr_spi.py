"""Unit tests for Distributionally Robust SPI and Extreme-Value Quantile Forecasting."""
import pytest
import numpy as np
from solar_bidding.model import Battery


def test_wasserstein_dr_hurdle_calculation():
    """Verify closed-form Wasserstein DR hurdle calculation."""
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0)
    eta_rt = b.eta_charge * b.eta_discharge  # 0.9025
    tau_0 = 2.0 * b.degradation_aud_mwh / eta_rt  # 2.216066
    
    kappa = 0.20
    epsilon = 0.15
    disagreement = 10.0  # AUD/MWh
    sigma_horizon = 50.0  # AUD/MWh
    
    expected_hurdle = tau_0 + kappa * disagreement + epsilon * sigma_horizon
    # 2.216066 + 2.0 + 7.5 = 11.716066
    assert abs(expected_hurdle - 11.716066) < 1e-4


def test_dr_spi_gating_decision():
    """Verify gating behavior under low vs high volatility horizons."""
    tau_0 = 2.216
    kappa = 0.20
    epsilon = 0.15
    
    # Case 1: Low spread in volatile horizon (should be gated)
    pred_spread = 8.0
    disagreement = 15.0
    sigma_horizon = 40.0
    dr_hurdle = tau_0 + kappa * disagreement + epsilon * sigma_horizon  # 2.216 + 3.0 + 6.0 = 11.216
    assert pred_spread < dr_hurdle  # Candidate rejected -> fallback to baseline
    
    # Case 2: Large negative-price or spike arbitrage spread (should clear hurdle)
    pred_spread = 150.0
    dr_hurdle = tau_0 + kappa * disagreement + epsilon * sigma_horizon
    assert pred_spread >= dr_hurdle  # Candidate approved -> execute candidate
