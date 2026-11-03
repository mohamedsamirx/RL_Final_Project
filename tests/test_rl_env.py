"""Unit tests for SolarBatteryEnv Gymnasium environment."""
import pytest
import numpy as np
import pandas as pd
from solar_bidding.model import Battery
from solar_bidding.rl_env import SolarBatteryEnv

@pytest.fixture
def dummy_frame():
    n = 200
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="5min"),
        "RRP": np.random.uniform(20.0, 100.0, size=n),
        "RAISE6SECRRP": np.random.uniform(1.0, 10.0, size=n),
        "solar_mw": np.random.uniform(0.0, 15.0, size=n),
    })
    return df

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

def test_projected_env_step_and_reset(dummy_frame, battery):
    env = SolarBatteryEnv(
        frame=dummy_frame,
        battery=battery,
        start_idx=0,
        episode_length=50,
        action_mode="projected",
        reserve_limit_mw=4.0,
    )
    obs, info = env.reset()
    assert obs.shape == (10,)
    assert 0.0 <= obs[0] <= 1.0  # SoC

    # Test random steps
    for _ in range(50):
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        assert obs.shape == (10,)
        assert isinstance(reward, float)
        assert info["infeasible"] is False, "Projected mode should never produce infeasible actions"
        assert 0.0 <= env.energy_mwh <= battery.capacity_mwh

    assert term is True

def test_unconstrained_env_catches_infeasibility(dummy_frame, battery):
    env = SolarBatteryEnv(
        frame=dummy_frame,
        battery=battery,
        start_idx=0,
        episode_length=20,
        action_mode="unconstrained",
        reserve_limit_mw=0.0,
    )
    obs, info = env.reset()
    # Deliberately issue simultaneous charge and discharge
    bad_action = np.array([10.0, 10.0, 0.0], dtype=np.float32)
    obs, reward, term, trunc, info = env.step(bad_action)
    assert info["infeasible"] is True
    assert reward < 0.0  # Infeasibility penalty applied

def test_bdu_bid_env(dummy_frame, battery):
    env = SolarBatteryEnv(
        frame=dummy_frame,
        battery=battery,
        start_idx=0,
        episode_length=30,
        action_mode="bdu_bid",
    )
    obs, info = env.reset()
    for _ in range(30):
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        assert info["infeasible"] is False
