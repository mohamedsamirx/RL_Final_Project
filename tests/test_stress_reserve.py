"""Tests for the V19 spike-reserve carve-out."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from solar_bidding.differentiable_hypograph_lp import (
    HypographLPFunction,
    build_hypograph_qp,
    solve_qp_certified,
)
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import solve_hypograph_continuation_scenario_lp_bid


DT = 5.0 / 60.0
ETA = 0.94868


def test_reserve_rows_protect_lower_bands_and_gradient():
    slopes = np.array([120.0, 80.0, 50.0, 30.0])
    intercepts = np.array([0.0, 40.0, 80.0, 120.0])
    scenarios = np.array([200.0, 1000.0, 5000.0, 20000.0])
    p_d = np.array([85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0])
    E0, Pmax, reserve = 10.0, 5.0, 4.0
    qp = build_hypograph_qp(
        slopes,
        intercepts,
        E0,
        Pmax,
        scenarios,
        p_d,
        capacity_mwh=20.0,
        dt_hours=DT,
        eta_d=ETA,
        eta_c=ETA,
        degradation_cost=10.0,
        cvar_beta=0.05,
        cvar_alpha=0.20,
        reg_eps=1e-3,
        reg_dollar=1e-8,
        reserve_mwh=reserve,
        reserve_price_threshold=5000.0,
    )
    x, _mu, _active, diagnostics = solve_qp_certified(
        qp.reg_vec, qp.c, qp.A, qp.b, qp_solver="auto"
    )
    assert diagnostics["certified"] is True
    assert qp.n_reserve_rows == 1

    lower_mask = (p_d < 5000.0).astype(float)
    # The deterministic row must bound every possible clearing subset.  The
    # all-lower-bands subset is the worst case; enumerate all subsets too.
    all_lower_energy = (DT / ETA) * np.sum(lower_mask * x[: len(p_d)])
    assert all_lower_energy <= E0 - reserve + 1e-6
    lower_indices = np.flatnonzero(lower_mask)
    for subset in range(1 << len(lower_indices)):
        selected = np.zeros_like(lower_mask)
        for bit, index in enumerate(lower_indices):
            if subset & (1 << bit):
                selected[index] = 1.0
        subset_energy = (DT / ETA) * np.sum(selected * x[: len(p_d)])
        assert subset_energy <= E0 - reserve + 1e-6

    def loss(energy):
        qd, _qc, z, _frac = HypographLPFunction.apply(
            torch.tensor(slopes),
            torch.tensor(intercepts),
            torch.tensor([energy]),
            torch.tensor([Pmax]),
            torch.tensor(scenarios),
            torch.tensor(p_d),
            None,
            None,
            20.0,
            DT,
            ETA,
            ETA,
            10.0,
            0.05,
            0.20,
            1e-3,
            1e-8,
            1e-10,
            False,
            "auto",
            1e-6,
            1e-6,
            "error",
            reserve,
            5000.0,
        )
        return (qd.sum() + 0.5 * z).item()

    energy_t = torch.tensor([E0], requires_grad=True)
    qd, _qc, z, _frac = HypographLPFunction.apply(
        torch.tensor(slopes),
        torch.tensor(intercepts),
        energy_t,
        torch.tensor([Pmax]),
        torch.tensor(scenarios),
        torch.tensor(p_d),
        None,
        None,
        20.0,
        DT,
        ETA,
        ETA,
        10.0,
        0.05,
        0.20,
        1e-3,
        1e-8,
        1e-10,
        False,
        "auto",
        1e-6,
        1e-6,
        "error",
        reserve,
        5000.0,
    )
    (qd.sum() + 0.5 * z).backward()
    finite = (loss(E0 + 1e-4) - loss(E0 - 1e-4)) / 2e-4
    assert np.isclose(energy_t.grad.item(), finite, rtol=5e-3, atol=1e-3)


def test_scenario_lp_reserve_carveout():
    n = 120
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-10-08 00:05", periods=n, freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": np.concatenate([np.full(n - 24, 100.0), np.full(24, 20000.0)]),
            "solar_mw": np.zeros(n),
            "RAISE6SECRRP": np.zeros(n),
        }
    )
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=ETA,
        eta_discharge=ETA,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    reserve = 4.0
    p_d = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)
    bid = solve_hypograph_continuation_scenario_lp_bid(
        frame,
        t=n - 1,
        energy=10.0,
        battery=battery,
        market_cap_aud=23200.0,
        slopes=[120.0, 80.0, 50.0, 30.0],
        intercepts=[0.0, 40.0, 80.0, 120.0],
        reserve_mwh=reserve,
        reserve_price_threshold=5000.0,
        p_d_grid=np.asarray(p_d),
        num_scenarios=48,
    )
    lower_energy = sum(
        band.mw * DT / ETA for band in bid.generation_bands if band.price_aud_mwh < 5000.0
    )
    assert lower_energy <= 10.0 - reserve + 1e-6
    assert all(band.mw >= -1e-8 for band in bid.generation_bands)


def test_conditional_reserve_guarantee():
    """If the reserve is covered and ordinary bands clear, E_next >= R.

    The deterministic reserve row bounds the total ordinary-band discharge by
    E0 - R.  The battery transition is E_next = E0 - d*DT/eta + charge*eta*DT.
    With charge >= 0 and no spike-band clearing, E_next >= R whenever E0 >= R.
    If E0 < R, the ordinary-band cap is zero and E_next >= E0.
    """
    reserve = 4.0
    capacity = 20.0
    for E0 in [0.0, 2.0, 4.0, 10.0, 20.0]:
        ordinary_discharge_energy = min(E0, max(0.0, E0 - reserve))
        E_next = E0 - ordinary_discharge_energy
        assert E_next >= min(E0, reserve) - 1e-9
        assert E_next <= capacity


def test_reserve_ladder_guarantees_each_threshold():
    n = 120
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-10-08 00:05", periods=n, freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": np.concatenate([np.full(n - 24, 100.0), np.full(24, 20000.0)]),
            "solar_mw": np.zeros(n),
            "RAISE6SECRRP": np.zeros(n),
        }
    )
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=ETA,
        eta_discharge=ETA,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    ladder = [(500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)]
    p_d = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)
    bid = solve_hypograph_continuation_scenario_lp_bid(
        frame,
        t=n - 1,
        energy=10.0,
        battery=battery,
        market_cap_aud=23200.0,
        slopes=[120.0, 80.0, 50.0, 30.0],
        intercepts=[0.0, 40.0, 80.0, 120.0],
        reserve_ladder=ladder,
        p_d_grid=np.asarray(p_d),
        num_scenarios=48,
    )
    for threshold, reserve in ladder:
        lower_energy = sum(
            band.mw * DT / ETA
            for band in bid.generation_bands
            if band.price_aud_mwh < threshold
        )
        assert lower_energy <= 10.0 - reserve + 1e-6


def test_reserve_ladder_rejects_increasing_reserves():
    with pytest.raises(ValueError):
        solve_hypograph_continuation_scenario_lp_bid(
            pd.DataFrame(
                {
                    "timestamp": pd.date_range(
                        "2026-10-08 00:05", periods=10, freq="5min", tz="Etc/GMT-10"
                    ),
                    "RRP": np.full(10, 100.0),
                    "solar_mw": np.zeros(10),
                    "RAISE6SECRRP": np.zeros(10),
                }
            ),
            t=5,
            energy=10.0,
            battery=Battery(
                power_mw=5.0,
                capacity_mwh=20.0,
                initial_mwh=10.0,
                eta_charge=ETA,
                eta_discharge=ETA,
                degradation_aud_mwh=10.0,
                connection_mw=5.0,
            ),
            market_cap_aud=23200.0,
            slopes=[120.0, 80.0, 50.0, 30.0],
            intercepts=[0.0, 40.0, 80.0, 120.0],
            reserve_ladder=[(500.0, 4.0), (5000.0, 8.0)],
            p_d_grid=(85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0),
        )
