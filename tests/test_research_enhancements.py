"""Unit tests for research enhancements: closed-loop recourse, LightGBM forecasting, and passive solar."""
import numpy as np
import pandas as pd
import pytest

from solar_bidding.model import Battery, DT
from research_enhancements_study import (
    execute_recourse_joint,
    run_passive_solar,
    generate_persistence_cube,
)


def test_recourse_curtailment_positive_price():
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    # Control planned 100% curtailment (f=1.0) because of false negative price forecast:
    control = np.array([0.0, 0.0, 1.0, 10.0, 0.0, 0.0])
    
    # Realized price is positive (+60 AUD/MWh), solar is 10 MW (within 15 MW connection):
    row = execute_recourse_joint(b, 10.0, control, price=60.0, reserve_price=0.1, solar=10.0, activation=0.0)
    
    # Under recourse, solar should NOT be curtailed because price is positive and within connection limit:
    assert row["curtailed_mw"] == 0.0
    assert row["base_export_mw"] == 10.0
    assert row["base_energy_cash_aud"] == pytest.approx(60.0 * 10.0 * DT)


def test_recourse_curtailment_headroom_protection():
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    # Solar is 18 MW, connection limit is 15 MW. Battery discharges 2 MW.
    # Total export without curtailment = 18 + 2 = 20 MW > 15 MW connection limit.
    control = np.array([0.0, 2.0, 0.0, 10.0, 1.0, 0.0])
    row = execute_recourse_joint(b, 10.0, control, price=50.0, reserve_price=0.1, solar=18.0, activation=0.0)
    
    # Excess over connection limit is (18 + 2) - 15 = 5 MW:
    assert row["curtailed_mw"] == pytest.approx(5.0)
    assert row["base_export_mw"] == pytest.approx(15.0)
    assert row["base_export_mw"] <= b.connection_mw + 1e-6


def test_recourse_curtailment_negative_price():
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    # Price is negative (-50 AUD/MWh). Controller planned f=1.0:
    control = np.array([0.0, 0.0, 1.0, 10.0, 0.0, 0.0])
    row = execute_recourse_joint(b, 10.0, control, price=-50.0, reserve_price=0.1, solar=10.0, activation=0.0)
    
    # At negative prices, economic curtailment is preserved:
    assert row["curtailed_mw"] == pytest.approx(10.0)
    assert row["base_export_mw"] == pytest.approx(0.0)
    assert row["base_energy_cash_aud"] == 0.0


def test_passive_solar_invariants():
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2026-10-22", periods=20, freq="5min", tz="Etc/GMT-10"),
        "RRP": np.full(20, 50.0),
        "RAISE6SECRRP": np.full(20, 0.1),
        "solar_mw": np.full(20, 12.0),
    })
    # Prepend dummy rows so start=6048 isn't hardcoded if sliced, or pass small slice
    part_df = pd.DataFrame({
        "timestamp": pd.date_range("2026-10-22", periods=6048 + 20, freq="5min", tz="Etc/GMT-10"),
        "RRP": np.full(6048 + 20, 50.0),
        "RAISE6SECRRP": np.full(6048 + 20, 0.1),
        "solar_mw": np.full(6048 + 20, 12.0),
    })
    tr = run_passive_solar(part_df, b, terminal=50.0)
    
    assert len(tr) == 20
    assert (tr["energy_mwh"] == 10.0).all()
    assert (tr["degradation_aud"] == 0.0).all()
    assert (tr["curtailed_mw"] == 0.0).all()
    assert (tr["base_export_mw"] == 12.0).all()
