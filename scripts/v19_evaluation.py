"""V20 stress evaluation: corrected accounting, infeasibility audit, and oracles.

Two distinct quantities are reported:

1. **Battery discharge capture** against a battery-only perfect-foresight
   oracle:
       sum_t (p_t - c_deg) d_t dt / sum_t (p_t - c_deg) d_t^oracle dt
2. **Hybrid incremental spike revenue** against the passive-solar baseline:
       sum_t (reward_t - p_t min(solar_t, connection) dt)

The earlier V19 report divided hybrid plant revenue by battery-only oracle
revenue, which was not a like-for-like ratio.  The hybrid oracle below runs the
same `execute_joint` physics/accounting as the policy, so the hybrid comparison
uses matching connection and curtailment rules.

Execution failures are recorded with timestamp, reason and attempted revenue;
they are never silently converted into zero-reward intervals without a count.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Optional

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
ReservePolicy = Callable[[pd.DataFrame, int, float, Battery], float]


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


def _passive_solar_revenue(price: float, solar: float, connection_mw: float) -> float:
    return price * min(float(solar), float(connection_mw)) * DT_H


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
    reserve_policy: Optional[ReservePolicy] = None,
    reserve_price_threshold: float = 5000.0,
    p_d_grid: Optional[tuple[float, ...]] = None,
    bid_builder: Optional[object] = None,
) -> tuple[Dict[str, float], pd.DataFrame]:
    """Run the policy and record actions, state, reserve and infeasibilities."""
    if critic is not None:
        critic.eval()
    energy = battery.initial_mwh
    rows = []
    passive_solar_aud = 0.0
    infeasible_records = []

    for i in range(num_steps):
        t = start_idx + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        cap = get_market_cap_for_timestamp(ts)
        reserve_for_t = (
            float(reserve_policy(frame, t, energy, battery))
            if reserve_policy is not None
            else float(reserve_mwh)
        )

        passive_solar_aud += _passive_solar_revenue(
            actual_p, actual_solar, battery.connection_mw
        )

        if bid_builder is not None:
            bid = bid_builder(frame, t, energy, battery, cap)
        elif is_heuristic:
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
                reserve_mwh=reserve_for_t,
                reserve_price_threshold=reserve_price_threshold,
                p_d_grid=np.asarray(p_d_grid, dtype=float) if p_d_grid else None,
            )
        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=actual_p)
        energy_before = energy
        ctrl = np.array([cleared_c, cleared_d, 0.0, energy, 0.0, 0.0])
        infeasible = False
        infeasible_reason = ""
        attempted_reward = np.nan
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
            curtailed = row.get("curtailed_mw", 0.0)
        except ValueError as exc:
            infeasible = True
            infeasible_reason = str(exc)
            attempted_export = min(actual_solar, battery.connection_mw) + cleared_d - cleared_c
            attempted_reward = (
                actual_p * attempted_export * DT_H
                - battery.degradation_aud_mwh * (cleared_c + cleared_d) * DT_H
            )
            infeasible_records.append(
                dict(
                    timestamp=ts,
                    price=actual_p,
                    energy_before_mwh=energy_before,
                    cleared_charge_mw=cleared_c,
                    cleared_discharge_mw=cleared_d,
                    reason=infeasible_reason,
                    attempted_reward_aud=attempted_reward,
                )
            )
            reward = 0.0
            charge = 0.0
            discharge = 0.0
            curtailed = 0.0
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
                curtailed_mw=curtailed,
                reserve_mwh=reserve_for_t,
                infeasible=infeasible,
                infeasible_reason=infeasible_reason,
                attempted_reward_aud=attempted_reward,
            )
        )

    trajectory = pd.DataFrame(rows)
    cash = float(trajectory.reward_aud.sum())
    end_energy = float(trajectory.energy_after_mwh.iloc[-1])
    net_val = cash + terminal * (end_energy - battery.initial_mwh)
    throughput = (trajectory.charge_mw.sum() + trajectory.discharge_mw.sum()) * DT_H
    efc = throughput / (2.0 * battery.capacity_mwh)
    incremental = net_val - passive_solar_aud
    reasons = Counter(
        record["reason"] for record in infeasible_records
    )
    summary = dict(
        net_val_aud=net_val,
        passive_solar_aud=passive_solar_aud,
        incremental_battery_aud=incremental,
        cycles_efc=efc,
        throughput_mwh=throughput,
        incremental_cap_eff=incremental / max(0.1, throughput),
        terminal_mark_aud=terminal,
        final_energy_mwh=end_energy,
        infeasible_intervals=len(infeasible_records),
        infeasible_attempted_revenue_aud=float(
            np.nansum([r["attempted_reward_aud"] for r in infeasible_records])
        ),
        infeasible_reason_counts=dict(reasons),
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
    """Perfect-foresight battery-only LP over the same window."""
    prices = frame.RRP.iloc[start_idx : start_idx + num_steps].to_numpy(float)
    T = len(prices)
    dt = DT_H
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge
    deg = battery.degradation_aud_mwh
    pmax = battery.power_mw
    cap = battery.capacity_mwh

    n = 3 * T
    c = np.zeros(n)
    c[:T] = (prices + deg) * dt
    c[T : 2 * T] = -(prices - deg) * dt
    c[3 * T - 1] -= terminal

    rows, cols, vals = [], [], []
    rhs = np.zeros(T)
    for t in range(T):
        rows.extend([t, t, t])
        cols.extend([2 * T + t, t, T + t])
        vals.extend([1.0, -eta_c * dt, dt / eta_d])
        if t > 0:
            rows.append(t)
            cols.append(2 * T + t - 1)
            vals.append(-1.0)
        rhs[t] = battery.initial_mwh if t == 0 else 0.0
    A_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(T, n))
    bounds = [(0.0, pmax)] * T + [(0.0, pmax)] * T + [(0.0, cap)] * T
    result = linprog(c, A_eq=A_eq, b_eq=rhs, bounds=bounds, method="highs")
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


def perfect_foresight_hybrid_oracle(
    frame: pd.DataFrame,
    start_idx: int,
    num_steps: int,
    battery: Battery,
    *,
    terminal: float,
    battery_oracle: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Run the battery oracle schedule through the same hybrid accounting.

    The battery schedule is optimized without solar curtailment, but the
    revenue is settled with the exact `execute_joint` physics, connection
    limits and curtailment rule used by the policy.  This gives a matching-
    constraints hybrid benchmark rather than a battery-only revenue floor.
    """
    if battery_oracle is None:
        battery_oracle = perfect_foresight_oracle(
            frame, start_idx, num_steps, battery, terminal=terminal
        )
    charge = np.asarray(battery_oracle["charge_mw"], dtype=float)
    discharge = np.asarray(battery_oracle["discharge_mw"], dtype=float)
    energy = battery.initial_mwh
    rows = []
    infeasible = []
    for i in range(num_steps):
        t = start_idx + i
        price = float(frame.RRP.iloc[t])
        solar = float(frame.solar_mw.iloc[t])
        q_price = float(frame.RAISE6SECRRP.iloc[t])
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        ctrl = np.array([charge[i], discharge[i], 0.0, energy, 0.0, 0.0])
        try:
            row = execute_joint(
                battery,
                energy,
                ctrl,
                price,
                q_price,
                solar,
                0.0,
                recourse_curtailment=True,
            )
            energy = row["energy_mwh"]
            reward = row["reward_aud"]
            curtailed = row.get("curtailed_mw", 0.0)
        except ValueError as exc:
            infeasible.append(dict(timestamp=ts, reason=str(exc)))
            reward = 0.0
            curtailed = 0.0
        rows.append(
            dict(
                timestamp=ts,
                price=price,
                solar_mw=solar,
                energy_before_mwh=energy,
                charge_mw=charge[i],
                discharge_mw=discharge[i],
                energy_after_mwh=energy,
                reward_aud=reward,
                curtailed_mw=curtailed,
            )
        )
    trajectory = pd.DataFrame(rows)
    cash = float(trajectory.reward_aud.sum())
    end_energy = float(trajectory.energy_after_mwh.iloc[-1])
    net = cash + terminal * (end_energy - battery.initial_mwh)
    return dict(
        net_val_aud=net,
        cash_aud=cash,
        trajectory=trajectory,
        infeasible_intervals=len(infeasible),
        infeasible_reasons=dict(Counter(r["reason"] for r in infeasible)),
    )


def perfect_foresight_hybrid_joint_oracle(
    frame: pd.DataFrame,
    start_idx: int,
    num_steps: int,
    battery: Battery,
    *,
    terminal: float,
) -> Dict[str, float]:
    """Joint battery + solar + connection perfect-foresight LP.

    This is a true joint hybrid optimum over the same physical constraints as
    the policy, not a battery-only schedule replayed through the hybrid model.
    Voluntary solar curtailment is allowed; the passive-solar comparison uses
    the uncurtailed solar resource.
    """
    prices = frame.RRP.iloc[start_idx : start_idx + num_steps].to_numpy(float)
    solar = frame.solar_mw.iloc[start_idx : start_idx + num_steps].to_numpy(float)
    T = len(prices)
    dt = DT_H
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge
    deg = battery.degradation_aud_mwh
    pmax = battery.power_mw
    cap = battery.capacity_mwh
    conn = battery.connection_mw

    # x = [c, d, e, s] each length T
    n = 4 * T
    objective = np.zeros(n)
    objective[:T] = (prices + deg) * dt
    objective[T : 2 * T] = -(prices - deg) * dt
    objective[2 * T : 3 * T] = 0.0
    objective[3 * T :] = -prices * dt
    objective[3 * T - 1] -= terminal

    rows, cols, vals = [], [], []
    rhs = np.zeros(T)
    for t in range(T):
        # energy balance
        rows.extend([t, t, t])
        cols.extend([2 * T + t, t, T + t])
        vals.extend([1.0, -eta_c * dt, dt / eta_d])
        if t > 0:
            rows.append(t)
            cols.append(2 * T + t - 1)
            vals.append(-1.0)
        rhs[t] = battery.initial_mwh if t == 0 else 0.0
    A_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(T, n))

    rows, cols, vals = [], [], []
    rhs_ub = np.zeros(3 * T)
    for t in range(T):
        # s + d - c <= conn
        rows.extend([t, t, t])
        cols.extend([3 * T + t, T + t, t])
        vals.extend([1.0, 1.0, -1.0])
        rhs_ub[t] = conn
        # -(s + d - c) <= conn
        rows.extend([T + t, T + t, T + t])
        cols.extend([3 * T + t, T + t, t])
        vals.extend([-1.0, -1.0, 1.0])
        rhs_ub[T + t] = conn
        # charge + discharge power headroom
        rows.extend([2 * T + t, 2 * T + t])
        cols.extend([t, T + t])
        vals.extend([1.0, 1.0])
        rhs_ub[2 * T + t] = pmax
    A_ub = sparse.csr_matrix((vals, (rows, cols)), shape=(3 * T, n))

    bounds = (
        [(0.0, pmax)] * T
        + [(0.0, pmax)] * T
        + [(0.0, cap)] * T
        + [(0.0, float(solar[t])) for t in range(T)]
    )
    result = linprog(
        objective,
        A_ub=A_ub,
        b_ub=rhs_ub,
        A_eq=A_eq,
        b_eq=rhs,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Joint hybrid oracle failed: {result.message}")
    x = result.x
    charge = x[:T]
    discharge = x[T : 2 * T]
    energy = x[2 * T : 3 * T]
    solar_used = x[3 * T :]
    cash = float(
        np.sum(
            prices * (solar_used + discharge - charge) * dt
            - deg * (charge + discharge) * dt
        )
    )
    net = cash + terminal * (energy[-1] - battery.initial_mwh)
    spike = prices >= 5000.0
    passive = float(np.sum(prices[spike] * np.minimum(solar[spike], conn) * dt))
    hybrid_spike = float(
        np.sum(
            prices[spike] * (solar_used[spike] + discharge[spike] - charge[spike]) * dt
            - deg * (charge[spike] + discharge[spike]) * dt
        )
    )
    return dict(
        net_val_aud=net,
        cash_aud=cash,
        hybrid_spike_revenue_aud=hybrid_spike,
        passive_solar_spike_aud=passive,
        incremental_hybrid_spike_aud=hybrid_spike - passive,
        battery_discharge_spike_aud=float(
            np.sum((prices[spike] - deg) * discharge[spike] * dt)
        ),
        charge_mw=charge,
        discharge_mw=discharge,
        solar_used_mw=solar_used,
        simultaneous_charge_discharge=float(np.minimum(charge, discharge).sum()),
    )


def stress_metrics(
    trajectory: pd.DataFrame,
    *,
    threshold: float = 5000.0,
    battery_initial_mwh: float = 10.0,
    degradation_aud_mwh: float = 10.0,
    connection_mw: float = 5.0,
) -> Dict[str, float]:
    """Spike metrics with separate battery-only and hybrid accounting."""
    mask = trajectory.price >= threshold
    if not mask.any():
        return dict(
            spike_threshold_aud_mwh=threshold,
            spike_intervals=0,
            spike_revenue_aud=0.0,
            spike_hybrid_revenue_aud=0.0,
            spike_battery_discharge_revenue_aud=0.0,
            spike_battery_charge_cost_aud=0.0,
            spike_battery_net_revenue_aud=0.0,
            spike_passive_solar_revenue_aud=0.0,
            spike_incremental_hybrid_aud=0.0,
            spike_discharge_mwh=0.0,
            soc_before_first_spike_mwh=float("nan"),
            missed_spike_intervals=0,
            infeasible_spike_intervals=0,
            spike_capture_ratio=float("nan"),
        )
    spike = trajectory[mask]
    first_idx = int(np.flatnonzero(mask.to_numpy())[0])
    soc_before = (
        float(trajectory.energy_before_mwh.iloc[first_idx])
        if "energy_before_mwh" in trajectory
        else float(battery_initial_mwh)
    )
    discharge_revenue = float(
        ((spike.price - degradation_aud_mwh) * spike.discharge_mw * DT_H).sum()
    )
    charge_cost = float(
        ((spike.price + degradation_aud_mwh) * spike.charge_mw * DT_H).sum()
    )
    hybrid_revenue = float(spike.reward_aud.sum())
    passive_revenue = float(
        sum(
            _passive_solar_revenue(p, s, connection_mw)
            for p, s in zip(spike.price, spike.solar_mw)
        )
    )
    return dict(
        spike_threshold_aud_mwh=threshold,
        spike_intervals=int(mask.sum()),
        spike_revenue_aud=hybrid_revenue,
        spike_hybrid_revenue_aud=hybrid_revenue,
        spike_battery_discharge_revenue_aud=discharge_revenue,
        spike_battery_charge_cost_aud=charge_cost,
        spike_battery_net_revenue_aud=discharge_revenue - charge_cost,
        spike_passive_solar_revenue_aud=passive_revenue,
        spike_incremental_hybrid_aud=hybrid_revenue - passive_revenue,
        spike_discharge_mwh=float((spike.discharge_mw * DT_H).sum()),
        soc_before_first_spike_mwh=soc_before,
        missed_spike_intervals=int((spike.discharge_mw < 0.1).sum()),
        infeasible_spike_intervals=int(spike.infeasible.sum())
        if "infeasible" in spike
        else 0,
        spike_mean_price_aud_mwh=float(spike.price.mean()),
        spike_max_price_aud_mwh=float(spike.price.max()),
        spike_capture_ratio=float("nan"),
    )


def evaluate_stress_regime(
    critic,
    regime: str,
    device: torch.device,
    *,
    threshold: float = 5000.0,
    is_heuristic: bool = False,
    reserve_mwh: float = 0.0,
    reserve_policy: Optional[ReservePolicy] = None,
    reserve_price_threshold: float = 5000.0,
    p_d_grid: Optional[tuple[float, ...]] = None,
    bid_builder: Optional[object] = None,
) -> Dict[str, float]:
    entry = REGIMES[regime]
    frame = load_frame(regime)
    mark = terminal_mark(frame, regime)
    battery = _battery()
    summary, trajectory = evaluate_with_trajectory(
        critic,
        frame,
        entry["start"],
        entry["steps"],
        battery,
        device,
        terminal=mark,
        is_heuristic=is_heuristic,
        reserve_mwh=reserve_mwh,
        reserve_policy=reserve_policy,
        reserve_price_threshold=reserve_price_threshold,
        p_d_grid=p_d_grid,
        bid_builder=bid_builder,
    )
    metrics = stress_metrics(
        trajectory,
        threshold=threshold,
        battery_initial_mwh=battery.initial_mwh,
        degradation_aud_mwh=battery.degradation_aud_mwh,
        connection_mw=battery.connection_mw,
    )
    battery_oracle = perfect_foresight_oracle(
        frame, entry["start"], entry["steps"], battery, terminal=mark
    )
    hybrid_oracle = perfect_foresight_hybrid_joint_oracle(
        frame,
        entry["start"],
        entry["steps"],
        battery,
        terminal=mark,
    )
    prices = frame.RRP.iloc[entry["start"] : entry["start"] + entry["steps"]].to_numpy(float)
    mask = prices >= threshold
    oracle_battery_spike = float(
        np.sum(
            (prices[mask] - battery.degradation_aud_mwh)
            * DT_H
            * battery_oracle["discharge_mw"][mask]
        )
    )
    oracle_hybrid_spike = float(hybrid_oracle["hybrid_spike_revenue_aud"])
    passive_spike = metrics["spike_passive_solar_revenue_aud"]
    metrics["oracle_battery_spike_revenue_aud"] = oracle_battery_spike
    metrics["oracle_hybrid_spike_revenue_aud"] = oracle_hybrid_spike
    metrics["oracle_hybrid_incremental_spike_aud"] = oracle_hybrid_spike - passive_spike
    metrics["battery_capture_ratio"] = (
        metrics["spike_battery_discharge_revenue_aud"] / oracle_battery_spike
        if oracle_battery_spike > 1e-9
        else float("nan")
    )
    metrics["battery_net_capture_ratio"] = (
        metrics["spike_battery_net_revenue_aud"] / oracle_battery_spike
        if oracle_battery_spike > 1e-9
        else float("nan")
    )
    metrics["hybrid_capture_ratio"] = (
        metrics["spike_incremental_hybrid_aud"]
        / metrics["oracle_hybrid_incremental_spike_aud"]
        if abs(metrics["oracle_hybrid_incremental_spike_aud"]) > 1e-9
        else float("nan")
    )
    metrics["spike_capture_ratio"] = metrics["battery_capture_ratio"]
    metrics["oracle_net_val_aud"] = battery_oracle["net_val_aud"]
    metrics["oracle_cycles_efc"] = battery_oracle["cycles_efc"]
    metrics["oracle_hybrid_net_val_aud"] = hybrid_oracle["net_val_aud"]
    metrics["oracle_hybrid_infeasible_intervals"] = 0
    metrics["oracle_hybrid_infeasible_reasons"] = {}
    metrics["oracle_hybrid_simultaneous_charge_discharge_mwh"] = float(
        hybrid_oracle["simultaneous_charge_discharge"]
    )
    metrics["policy_net_val_aud"] = summary["net_val_aud"]
    metrics["policy_incremental_battery_aud"] = summary["incremental_battery_aud"]
    metrics["policy_cycles_efc"] = summary["cycles_efc"]
    metrics["infeasible_intervals"] = summary["infeasible_intervals"]
    metrics["infeasible_attempted_revenue_aud"] = summary[
        "infeasible_attempted_revenue_aud"
    ]
    metrics["infeasible_reason_counts"] = summary["infeasible_reason_counts"]
    metrics["regime"] = regime
    metrics["regime_label"] = entry["label"]
    return metrics
