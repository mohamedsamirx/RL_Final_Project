"""V20 tests: corrected accounting, causal reserve policies, infeasibility audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

import v19_evaluation as evalmod
from solar_bidding.adaptive_reserve import (
    EveningReserve,
    FixedReserve,
    RiskScoreReserve,
    SOCScaledReserve,
    SpikeGuardReserve,
    VolatilityReserve,
)
from solar_bidding.model import Battery

DT = 5.0 / 60.0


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


def _frame(n: int = 80, spike_at: int = 60) -> pd.DataFrame:
    prices = np.full(n, 100.0)
    prices[spike_at : spike_at + 2] = 20000.0
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-10-08 00:05", periods=n, freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": prices,
            "solar_mw": np.linspace(0.0, 5.0, n),
            "RAISE6SECRRP": np.zeros(n),
        }
    )


def test_stress_metrics_separates_battery_and_hybrid():
    trajectory = pd.DataFrame(
        {
            "price": [100.0, 20000.0, 20000.0],
            "solar_mw": [5.0, 0.0, 0.0],
            "discharge_mw": [0.0, 1.0, 2.0],
            "charge_mw": [0.0, 0.0, 0.0],
            "reward_aud": [500.0, 20000.0 * DT - 10.0 * DT, 40000.0 * DT - 20.0 * DT],
            "infeasible": [False, False, False],
        }
    )
    metrics = evalmod.stress_metrics(
        trajectory, threshold=5000.0, degradation_aud_mwh=10.0, connection_mw=5.0
    )
    expected_battery = ((20000.0 - 10.0) * 1.0 + (20000.0 - 10.0) * 2.0) * DT
    expected_passive = 0.0
    assert np.isclose(metrics["spike_battery_discharge_revenue_aud"], expected_battery)
    assert np.isclose(metrics["spike_battery_charge_cost_aud"], 0.0)
    assert np.isclose(
        metrics["spike_incremental_hybrid_aud"],
        metrics["spike_hybrid_revenue_aud"] - expected_passive,
    )
    assert metrics["spike_intervals"] == 2
    assert metrics["infeasible_spike_intervals"] == 0


@pytest.mark.parametrize(
    "policy",
    [
        FixedReserve(4.0),
        SOCScaledReserve(),
        VolatilityReserve(),
        EveningReserve(),
        RiskScoreReserve(),
        SpikeGuardReserve(),
    ],
)
def test_reserve_policies_are_bounded_and_causal(policy):
    frame = _frame()
    battery = _battery()
    t = 50
    before = policy(frame, t, 10.0, battery)
    future_modified = frame.copy()
    future_modified.loc[t + 1 :, "RRP"] = 99999.0
    after = policy(future_modified, t, 10.0, battery)
    assert np.isclose(before, after)
    assert 0.0 <= before <= battery.capacity_mwh


def test_infeasible_execution_is_recorded(monkeypatch):
    frame = _frame(n=120)
    battery = _battery()

    def fail(*args, **kwargs):
        raise ValueError("forced infeasibility")

    monkeypatch.setattr(evalmod, "execute_joint", fail)
    summary, trajectory = evalmod.evaluate_with_trajectory(
        None,
        frame,
        start_idx=60,
        num_steps=3,
        battery=battery,
        device=torch.device("cpu"),
        terminal=80.0,
        is_heuristic=True,
    )
    assert summary["infeasible_intervals"] == 3
    assert summary["infeasible_reason_counts"].get("forced infeasibility") == 3
    assert trajectory.infeasible.all()
    assert np.isfinite(summary["infeasible_attempted_revenue_aud"])
