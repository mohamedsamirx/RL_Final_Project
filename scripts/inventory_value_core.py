"""Inventory-value curve targets and an exact first-action reserve filter."""
import numpy as np
from solar_bidding.fcas import execute_joint

DT = 1 / 12


def absolute_inventory_value(plan_return, energy, terminal):
    """Undo the existing solver's subtracted initial inventory mark."""
    return float(plan_return) + terminal * energy


def curve_for(method, grid, predicted, mean_curve, terminal):
    grid, predicted, mean_curve = map(np.asarray, (grid, predicted, mean_curve))
    if method in ("capacity_only", "delivery_cash"):
        return np.zeros_like(grid, dtype=float)
    if method == "fixed_mark":
        return terminal * (grid - 10)
    base = predicted if method.startswith("context_") else mean_curve
    if method.endswith("linear"):
        slope = (np.interp(11, grid, base) - np.interp(9, grid, base)) / 2
        return slope * (grid - 10)
    if method in ("context_curve", "mean_curve"):
        return base.copy()
    raise ValueError("Unknown value method")


def reserve_candidates(b, energy, control, solar, grid):
    control = np.asarray(control, dtype=float)
    charge, discharge, fraction = control[:3]
    charge, discharge = [0.0 if abs(v) < 1e-7 else float(v) for v in (charge, discharge)]
    if charge > 0:
        return np.array([0.])
    nominal = energy + b.eta_charge * charge * DT - discharge * DT / b.eta_discharge
    limit = max(0., min(4., b.power_mw-discharge, nominal*b.eta_discharge/DT))
    connection_kink = b.connection_mw - solar*(1-fraction)-discharge+charge
    knots = (nominal-np.asarray(grid))*b.eta_discharge/DT
    points = np.r_[0., limit, connection_kink, knots]
    return np.unique(np.clip(points, 0., limit))


def reserve_gain(b, energy, control, reserve, price, reserve_price, solar, probability, grid, curve):
    action = np.asarray(control, dtype=float).copy()
    action[5] = 0
    zero = execute_joint(b, energy, action, price, reserve_price, solar, 0.)
    action[5] = reserve
    idle = execute_joint(b, energy, action, price, reserve_price, solar, 0.)
    full = execute_joint(b, energy, action, price, reserve_price, solar, 1.)
    continuation = np.interp(full["energy_mwh"], grid, curve)-np.interp(idle["energy_mwh"], grid, curve)
    return float(idle["reward_aud"]-zero["reward_aud"]
                 + probability*(full["reward_aud"]-idle["reward_aud"]+continuation))


def choose_reserve(b, energy, control, price, reserve_price, solar, probability, grid, curve):
    grid, curve = np.asarray(grid, dtype=float), np.asarray(curve, dtype=float)
    if (grid.ndim != 1 or grid.shape != curve.shape or len(grid)<2
            or not np.isfinite(np.r_[grid,curve,energy,price,reserve_price,solar,probability]).all()
            or (np.diff(grid)<=0).any() or grid[0] != 0 or grid[-1] != b.capacity_mwh
            or not 0<=probability<=1 or solar<0 or not 0<=energy<=b.capacity_mwh):
        raise ValueError("Invalid reserve-value problem")
    candidates = reserve_candidates(b, energy, control, solar, grid)
    values = np.array([reserve_gain(b, energy, control, r, price, reserve_price, solar, probability, grid, curve) for r in candidates])
    # Candidates are sorted: deterministic numerical ties prefer lower reserve.
    best = np.flatnonzero(values >= values.max()-1e-9)[0]
    return float(candidates[best]), float(values[best]), candidates, values
