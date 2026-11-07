"""V19 stress evaluation: trajectory metrics and a perfect-foresight oracle.

The V18 evaluator reports weekly net value.  A stress event needs finer
metrics: revenue during the spike window, state of charge before the spike,
discharge during the spike, missed spike intervals, and capture relative to a
perfect-foresight battery oracle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.optimize import linprog

from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.dab_net import get_market_cap_for_timestamp
from solar_bidding.fcas import execute_joint
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import (
    build_calibrated_heuristic_scenario_lp_bid,
    solve_hypograph_continuation_scenario_lp_bid,
)

from v18_evaluation_core import DT_H, REGIMES, load_frame, terminal_mark

ROOT = Path(__file__).resolve().parents[1]


def evaluate_with_trajectory(
    critic,
    frame: pd.DataFrame,
    start_idx: int,
    num_steps: int,
    battery: Battery,
    device: torch.device,
    *,
    terminal: float,
    is_heuristic: bool = False,
    reserve_mwh: float = 0.0,
    reserve_price_threshold: float = 5000.0,
    p_d_grid: Optional[tuple[float, ...]] = None,
) -> tuple[Dict[str, float], pd.DataFrame]:
    """Run the policy and record interval-level actions and state."""
    if critic is not None:
        critic.eval()
    energy = battery.initial_mwh
    rows = []
    passive_solar_aud = 0.0

    for i in range(num_steps):
        t = start_idx + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        cap = get_market_cap_for_timestamp(ts)

        solar_export = min(actual_solar, battery.connection_mw)
        passive_solar_aud += actual_p * solar_export * DT_H

        if is_heuristic:
            bid = build_calibrated_heuristic_scenario_lp_bid(
                frame, t, energy, battery, cap, beta_cvar=0.05
            )
        else:
            bid = solve_hypograph_continuation_scenario_lp_bid(
                frame,
                t,
                energy,
                battery,
                cap,
                critic=critic,
                device=device,
                beta_cvar=0.05,
                reserve_mwh=reserve_mwh,
                reserve_price_threshold=reserve_price_threshold,
                p_d_grid=np.asarray(p_d_grid, dtype=float) if p_d_grid else None,
            )
        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=actual_p)
        energy_before = energy
        ctrl = np.array([cleared_c, cleared_d, 0.0, energy, 0.0, 0.0])
        try:
            row = execute_joint(
                battery,
                energy,
                ctrl,
                actual_p,
                actual_q,
                actual_solar,
                0.0,
                recourse_curtailment=True,
            )
            energy = row["energy_mwh"]
            reward = row["reward_aud"]
            charge = row.get("charge_mw", cleared_c)
            discharge = row.get("discharge_mw", cleared_d)
        except ValueError:
            reward = 0.0
            charge = 0.0
            discharge = 0.0
        rows.append(
            dict(
                timestamp=ts,
                price=actual_p,
                solar_mw=actual_solar,
                energy_before_mwh=energy_before,
                cleared_charge_mw=cleared_c,
                cleared_discharge_mw=cleared_d,
                charge_mw=charge,
                discharge_mw=discharge,
                energy_after_mwh=energy,
                reward_aud=reward,
            )
        )

    trajectory = pd.DataFrame(rows)
    cash = float(trajectory.reward_aud.sum())
    end_energy = float(trajectory.energy_after_mwh.iloc[-1])
    net_val = cash + terminal * (end_energy - battery.initial_mwh)
    throughput = (trajectory.charge_mw.sum() + trajectory.discharge_mw.sum()) * DT_H
    efc = throughput / (2.0 * battery.capacity_mwh)
    incremental = net_val - passive_solar_aud
    summary = dict(
        net_val_aud=net_val,
        passive_solar_aud=passive_solar_aud,
        incremental_battery_aud=incremental,
        cycles_efc=efc,
        throughput_mwh=throughput,
        incremental_cap_eff=incremental / max(0.1, throughput),
        terminal_mark_aud=terminal,
        final_energy_mwh=end_energy,
    )
    return summary, trajectory


def perfect_foresight_oracle(
    frame: pd.DataFrame,
    start_idx: int,
    num_steps: int,
    battery: Battery,
    *,
    terminal: float,
) -> Dict[str, float]:
    """Perfect-foresight battery LP over the same window.

    Variables are charge, discharge, and end-of-interval energy.  This is an
    upper bound for a price-taking battery, not a market-clearing equilibrium.
    """
    prices = frame.RRP.iloc[start_idx : start_idx + num_steps].to_numpy(float)
    T = len(prices)
    dt = DT_H
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge
    deg = battery.degradation_aud_mwh
    pmax = battery.power_mw
    cap = battery.capacity_mwh

    # x = [c_0..c_{T-1}, d_0..d_{T-1}, e_0..e_{T-1}]
    n = 3 * T
    c = np.zeros(n)
    c[:T] = (prices + deg) * dt
    c[T : 2 * T] = -(prices - deg) * dt
    c[2 * T :] = 0.0
    # terminal value on the final energy
    c[3 * T - 1] -= terminal

    rows = []
    cols = []
    vals = []
    rhs = np.zeros(T)
    for t in range(T):
        # e_t - eta_c*dt*c_t + dt/eta_d*d_t - e_{t-1} = initial if t=0 else 0
        rows.extend([t, t, t])
        cols.extend([2 * T + t, t, T + t])
        vals.extend([1.0, -eta_c * dt, dt / eta_d])
        if t > 0:
            rows.append(t)
            cols.append(2 * T + t - 1)
            vals.append(-1.0)
        rhs[t] = battery.initial_mwh if t == 0 else 0.0
    A_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(T, n))
    bounds = (
        [(0.0, pmax)] * T
        + [(0.0, pmax)] * T
        + [(0.0, cap)] * T
    )
    result = linprog(
        c,
        A_eq=A_eq,
        b_eq=rhs,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Perfect-foresight oracle failed: {result.message}")
    x = result.x
    charge = x[:T]
    discharge = x[T : 2 * T]
    end_energy = x[3 * T - 1]
    cash = float(np.sum((prices - deg) * dt * discharge - (prices + deg) * dt * charge))
    net = cash + terminal * (end_energy - battery.initial_mwh)
    throughput = float(np.sum(charge + discharge) * dt)
    return dict(
        net_val_aud=net,
        cash_aud=cash,
        end_energy_mwh=float(end_energy),
        cycles_efc=throughput / (2.0 * battery.capacity_mwh),
        throughput_mwh=throughput,
        charge_mw=charge,
        discharge_mw=discharge,
    )


def stress_metrics(
    trajectory: pd.DataFrame,
    *,
    threshold: float = 5000.0,
    battery_initial_mwh: float = 10.0,
) -> Dict[str, float]:
    """Spike-window metrics from an interval-level trajectory."""
    mask = trajectory.price >= threshold
    if not mask.any():
        return dict(
            spike_threshold_aud_mwh=threshold,
            spike_intervals=0,
            spike_revenue_aud=0.0,
            spike_discharge_mwh=0.0,
            soc_before_first_spike_mwh=float("nan"),
            missed_spike_intervals=0,
            spike_capture_ratio=float("nan"),
        )
    spike = trajectory[mask]
    first_idx = int(np.flatnonzero(mask.to_numpy())[0])
    soc_before = (
        float(trajectory.energy_before_mwh.iloc[first_idx])
        if first_idx >= 0
        else float(battery_initial_mwh)
    )
    return dict(
        spike_threshold_aud_mwh=threshold,
        spike_intervals=int(mask.sum()),
        spike_revenue_aud=float(spike.reward_aud.sum()),
        spike_discharge_mwh=float((spike.discharge_mw * DT_H).sum()),
        soc_before_first_spike_mwh=soc_before,
        missed_spike_intervals=int((spike.discharge_mw < 0.1).sum()),
        spike_mean_price_aud_mwh=float(spike.price.mean()),
        spike_max_price_aud_mwh=float(spike.price.max()),
    )


def evaluate_stress_regime(
    critic,
    regime: str,
    device: torch.device,
    *,
    threshold: float = 5000.0,
    is_heuristic: bool = False,
    reserve_mwh: float = 0.0,
    reserve_price_threshold: float = 5000.0,
    p_d_grid: Optional[tuple[float, ...]] = None,
) -> Dict[str, float]:
    entry = REGIMES[regime]
    frame = load_frame(regime)
    mark = terminal_mark(frame, regime)
    summary, trajectory = evaluate_with_trajectory(
        critic,
        frame,
        entry["start"],
        entry["steps"],
        battery=_battery(),
        device=device,
        terminal=mark,
        is_heuristic=is_heuristic,
        reserve_mwh=reserve_mwh,
        reserve_price_threshold=reserve_price_threshold,
        p_d_grid=p_d_grid,
    )
    metrics = stress_metrics(
        trajectory,
        threshold=threshold,
        battery_initial_mwh=_battery().initial_mwh,
    )
    oracle = perfect_foresight_oracle(
        frame,
        entry["start"],
        entry["steps"],
        _battery(),
        terminal=mark,
    )
    oracle_mask = (
        frame.RRP.iloc[entry["start"] : entry["start"] + entry["steps"]].to_numpy(float)
        >= threshold
    )
    oracle_spike_revenue = float(
        np.sum(
            (frame.RRP.iloc[entry["start"] : entry["start"] + entry["steps"]].to_numpy(float)[oracle_mask] - _battery().degradation_aud_mwh)
            * DT_H
            * oracle["discharge_mw"][oracle_mask]
        )
    )
    metrics["oracle_spike_revenue_aud"] = oracle_spike_revenue
    metrics["spike_capture_ratio"] = (
        metrics["spike_revenue_aud"] / oracle_spike_revenue
        if oracle_spike_revenue > 1e-9
        else float("nan")
    )
    metrics["oracle_net_val_aud"] = oracle["net_val_aud"]
    metrics["oracle_cycles_efc"] = oracle["cycles_efc"]
    metrics["policy_net_val_aud"] = summary["net_val_aud"]
    metrics["policy_incremental_battery_aud"] = summary["incremental_battery_aud"]
    metrics["policy_cycles_efc"] = summary["cycles_efc"]
    metrics["regime"] = regime
    metrics["regime_label"] = entry["label"]
    return metrics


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
