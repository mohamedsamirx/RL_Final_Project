"""Controlled curtailment-timing counterfactuals on fixed saved trajectories."""
from __future__ import annotations

import numpy as np

from economic_consistency_core import DT, CONNECTION_MW


def _arrays(frame, trajectory, schema):
    z = frame.solar_mw.to_numpy(float)
    p = frame.RRP.to_numpy(float)
    c = trajectory.charge_mw.to_numpy(float)
    d = trajectory.discharge_mw.to_numpy(float)
    a = trajectory.curtailed_mw.to_numpy(float)
    if schema == "joint":
        r = trajectory.enabled_reserve_mw.to_numpy(float)
        activation = trajectory.activation_energy_cash_aud.to_numpy(float)
        capacity = trajectory.capacity_cash_aud.to_numpy(float)
        wear = trajectory.degradation_aud.to_numpy(float)
        energy = trajectory.base_energy_cash_aud.to_numpy(float)
    elif schema == "seasonal":
        r = trajectory.reserve_mw.to_numpy(float)
        activation = np.zeros_like(r)
        capacity = trajectory.reserve_revenue_aud.to_numpy(float)
        wear = trajectory.degradation_aud.to_numpy(float)
        energy = trajectory.energy_revenue_aud.to_numpy(float)
    else:
        raise ValueError("Unknown schema")
    if not all(np.isfinite(x).all() for x in (z, p, c, d, a, r)):
        raise ValueError("Nonfinite control input")
    return p, z, c, d, r, a, activation, capacity, wear, energy


def headroom(solar, charge, discharge, reserve, connection=CONNECTION_MW):
    return np.maximum(solar + discharge - charge + reserve - connection, 0.0)


def contracts(frame, trajectory, schema, forecast_price=None):
    """Return A/B/C/D curtailment arrays in MW.

    A: saved planned fraction plus headroom (the production contract).
    B: minimum headroom only (within-interval solar feedback).
    C: curtail all solar when the issued price forecast is negative, otherwise B.
    D: curtail all solar when the realized price is negative, otherwise B.
    C/D are counterfactual information contracts, not deployable policies.
    """
    p, z, c, d, r, a, *_ = _arrays(frame, trajectory, schema)
    h = headroom(z, c, d, r)
    result = dict(A=a.copy(), B=h.copy())
    if forecast_price is not None:
        result["C"] = np.maximum(h, np.where(np.asarray(forecast_price, float) < 0.0, z, 0.0))
    result["D"] = np.maximum(h, np.where(p < 0.0, z, 0.0))
    for name, value in result.items():
        if value.shape != z.shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name} curtailment")
        if (value < -1e-9).any() or (value > z + 1e-6).any():
            raise ValueError(f"{name} curtailment outside solar")
    return result


def marked_with_curtailment(frame, trajectory, schema, curtailment, mark):
    p, z, c, d, r, saved, activation, capacity, wear, _ = _arrays(frame, trajectory, schema)
    a = np.asarray(curtailment, float)
    export = z - a + d - c
    energy = p * export * DT
    reward = energy + activation + capacity - wear
    terminal = float(mark * (trajectory.energy_mwh.iloc[-1] - trajectory.energy_before_mwh.iloc[0]))
    return float(reward.sum() + terminal)


def contract_audit(frame, trajectory, schema, mark, forecast_price=None):
    p, z, c, d, r, saved, activation, capacity, wear, _ = _arrays(frame, trajectory, schema)
    contracts_ = contracts(frame, trajectory, schema, forecast_price)
    marked = {name: marked_with_curtailment(frame, trajectory, schema, value, mark)
              for name, value in contracts_.items()}
    base = marked["A"]
    rows = []
    for name, value in contracts_.items():
        rows.append(dict(
            contract=name,
            marked_aud=marked[name],
            delta_vs_A_aud=marked[name] - base,
            total_curtail_mwh=float(value.sum() * DT),
            removed_curtail_mwh=float((saved - value).sum() * DT),
            terminal_aud=float(mark * (trajectory.energy_mwh.iloc[-1] - trajectory.energy_before_mwh.iloc[0])),
        ))
    return rows
