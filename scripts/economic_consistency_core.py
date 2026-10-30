"""Pure economic-consistency accounting for saved solar–battery trajectories.

This module is deliberately independent of the production executor.  It
reconstructs saved ledgers, the passive-solar reference, curtailment splits and
fixed-action wear sensitivity.  No policy is optimized or selected here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DT = 1.0 / 12.0
CONNECTION_MW = 15.0
INITIAL_MWH = 10.0
CAPACITY_MWH = 20.0
TOL = 1e-7
WEAR_RATES = (1.0, 5.0, 10.0, 20.0, 50.0)


def _values(frame, columns):
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = frame[list(columns)].to_numpy(float)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite accounting input")
    return out


def passive_cash(prices, solar, connection=CONNECTION_MW):
    prices = np.asarray(prices, float)
    solar = np.asarray(solar, float)
    if prices.shape != solar.shape or prices.ndim != 1:
        raise ValueError("Expected matching one-dimensional price and solar arrays")
    if not np.isfinite(prices).all() or not np.isfinite(solar).all():
        raise ValueError("Nonfinite passive input")
    if (solar < 0).any() or connection <= 0:
        raise ValueError("Invalid solar or connection")
    return float(np.sum(prices * np.minimum(solar, connection) * DT))


@dataclass
class CurtailmentSplit:
    passive_mwh: float
    headroom_mwh: float
    total_mwh: float
    extra_mwh: float
    headroom_effect_aud: float
    extra_effect_aud: float
    total_effect_aud: float


def curtailment_split(prices, solar, actual_curtailed_mw, charge_mw, discharge_mw,
                      reserve_mw, connection=CONNECTION_MW, planned_fraction=None):
    """Split curtailment into passive, connection-headroom and extra planned."""
    arrays = [np.asarray(values, float) for values in (
        prices, solar, actual_curtailed_mw, charge_mw, discharge_mw, reserve_mw
    )]
    if any(a.ndim != 1 for a in arrays) or len({len(a) for a in arrays}) != 1:
        raise ValueError("Expected matching one-dimensional curtailment arrays")
    p, z, actual, c, d, r = arrays
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Nonfinite curtailment input")
    if (z < 0).any() or (actual < -TOL).any():
        raise ValueError("Invalid solar or curtailment")
    passive = np.maximum(z - connection, 0.0)
    headroom = np.maximum(z + d - c + r - connection, 0.0)
    if (actual + TOL < headroom).any():
        raise ValueError("Saved curtailment is below physical headroom requirement")
    extra = np.maximum(actual - headroom, 0.0)
    if planned_fraction is not None:
        planned = z * np.clip(np.asarray(planned_fraction, float), 0.0, 1.0)
        if not np.allclose(actual, np.maximum(headroom, planned), atol=1e-6, rtol=0.0):
            raise ValueError("Saved curtailment does not match max(headroom, planned)")
    return CurtailmentSplit(
        passive_mwh=float(passive.sum() * DT),
        headroom_mwh=float(headroom.sum() * DT),
        total_mwh=float(actual.sum() * DT),
        extra_mwh=float(extra.sum() * DT),
        headroom_effect_aud=float(np.sum(p * (passive - headroom) * DT)),
        extra_effect_aud=float(-np.sum(p * extra * DT)),
        total_effect_aud=float(np.sum(p * (passive - actual) * DT)),
    )


def validate_control(control, initial_mwh, solar_mw, connection=CONNECTION_MW,
                     reserve_duration_h=1.0 / 12.0, power_mw=10.0,
                     capacity_mwh=CAPACITY_MWH):
    """Strictly validate a six-field control; unlike execute_joint, never clips f."""
    arr = np.asarray(control, float)
    if arr.shape != (6,) or not np.isfinite(arr).all():
        raise ValueError("Control must be six finite values")
    c, d, f, _epost, mode, r = arr
    if not -1e-9 <= f <= 1.0 + 1e-9:
        raise ValueError("Curtailment fraction outside [0,1]")
    if min(c, d, r) < -1e-9:
        raise ValueError("Negative charge, discharge or reserve")
    if min(abs(mode), abs(mode - 1.0)) > 1e-6:
        raise ValueError("Operating mode is not binary")
    if c > power_mw * mode + 1e-6 or d + r > power_mw * (1.0 - mode) + 1e-6:
        raise ValueError("Power or reserve headroom exceeded")
    nominal = initial_mwh + 0.95 * c * DT - d * DT / 0.95
    if not -1e-6 <= nominal <= capacity_mwh + 1e-6:
        raise ValueError("Nominal SOC outside capacity")
    if nominal - r * reserve_duration_h / 0.95 < -1e-6:
        raise ValueError("Insufficient energy for enabled reserve")
    curtailed = max(solar_mw * f, solar_mw + d - c + r - connection, 0.0)
    if curtailed > solar_mw + 1e-6:
        raise ValueError("Curtailment exceeds solar")
    base_export = solar_mw - curtailed + d - c
    if base_export < -connection - 1e-6:
        raise ValueError("Import limit exceeded")
    if base_export + r > connection + 1e-6:
        raise ValueError("Peak export with full reserve activation exceeds connection")
    return True


def audit_trajectory(frame, trajectory, mark, schema, connection=CONNECTION_MW):
    """Reconstruct the passive gap and waterfall for one saved test week."""
    required = ["charge_mw", "discharge_mw", "curtailed_mw",
                "energy_mwh", "energy_before_mwh", "reward_aud", "degradation_aud"]
    missing = set(required).difference(trajectory.columns)
    if missing:
        raise ValueError(f"Missing trajectory columns: {sorted(missing)}")
    if len(frame) != len(trajectory):
        raise ValueError("Market/test and trajectory lengths differ")
    prices, solar = _values(frame, ("RRP", "solar_mw")).T
    charge, discharge, curtailed, before, after, reward, wear = _values(
        trajectory, ("charge_mw", "discharge_mw", "curtailed_mw",
                     "energy_before_mwh", "energy_mwh", "reward_aud", "degradation_aud")
    ).T
    if schema == "joint":
        reserve = trajectory["enabled_reserve_mw"].to_numpy(float)
        activation = trajectory["activation_energy_cash_aud"].to_numpy(float)
        capacity = trajectory["capacity_cash_aud"].to_numpy(float)
        base_cash = trajectory["base_energy_cash_aud"].to_numpy(float)
        export = trajectory["base_export_mw"].to_numpy(float)
        planned = trajectory["curtail_fraction"].to_numpy(float)
        throughput = (charge + discharge) * DT + trajectory["activation_energy_mwh"].to_numpy(float)
        expected_reward = base_cash + activation + capacity - wear
        if not np.allclose(reward, expected_reward, atol=1e-7, rtol=0.0):
            raise ValueError("Saved joint reward ledger does not reconcile")
    elif schema == "seasonal":
        reserve = trajectory["reserve_mw"].to_numpy(float)
        activation = np.zeros_like(reserve)
        capacity = trajectory["reserve_revenue_aud"].to_numpy(float)
        base_cash = trajectory["energy_revenue_aud"].to_numpy(float)
        export = trajectory["export_mw"].to_numpy(float)
        planned = None
        throughput = (charge + discharge) * DT
        expected_reward = base_cash + capacity - wear
        if not np.allclose(reward, expected_reward, atol=1e-7, rtol=0.0):
            raise ValueError("Saved seasonal reward ledger does not reconcile")
    else:
        raise ValueError("Unknown trajectory schema")
    if not np.allclose(export, solar - curtailed + discharge - charge, atol=1e-6, rtol=0.0):
        raise ValueError("Saved export does not match energy balance")
    if not np.allclose(base_cash, prices * export * DT, atol=1e-7, rtol=0.0):
        raise ValueError("Saved energy cash does not match price times export")
    split = curtailment_split(
        prices, solar, curtailed, charge, discharge, reserve,
        connection=connection, planned_fraction=planned,
    )
    passive = passive_cash(prices, solar, connection)
    terminal = float(mark * (after[-1] - before[0]))
    marked = float(reward.sum() + terminal)
    battery = float(np.sum(prices * (discharge - charge) * DT))
    activation_cash = float(activation.sum())
    capacity_cash = float(capacity.sum())
    wear_signed = float(-wear.sum())
    delta = marked - passive
    waterfall = battery + split.total_effect_aud + activation_cash + capacity_cash + wear_signed + terminal
    if not np.isclose(waterfall, delta, atol=1e-7, rtol=0.0):
        raise ValueError("Waterfall does not reconcile to marked-minus-passive")
    return dict(
        schema=schema,
        intervals=len(trajectory),
        mark_aud_mwh=float(mark),
        initial_soc_mwh=float(before[0]),
        final_soc_mwh=float(after[-1]),
        passive_aud=passive,
        marked_aud=marked,
        delta_aud=delta,
        battery_trade_aud=battery,
        curtail_effect_aud=split.total_effect_aud,
        activation_aud=activation_cash,
        capacity_aud=capacity_cash,
        wear_aud=wear_signed,
        terminal_aud=terminal,
        curtail_total_mwh=split.total_mwh,
        curtail_headroom_mwh=split.headroom_mwh,
        curtail_extra_mwh=split.extra_mwh,
        curtail_passive_mwh=split.passive_mwh,
        curtail_headroom_effect_aud=split.headroom_effect_aud,
        curtail_extra_effect_aud=split.extra_effect_aud,
        extra_curtail_value_aud=-split.extra_effect_aud,
        throughput_mwh=float(throughput.sum()),
        equivalent_full_cycles=float(throughput.sum() / (2.0 * CAPACITY_MWH)),
        reconciliation_aud=float(waterfall - delta),
    )


def wear_sensitivity(record, rates=WEAR_RATES):
    """Accounting-only marked values under alternative uniform wear rates."""
    if record["schema"] not in {"joint", "seasonal"}:
        raise ValueError("Unknown schema")
    # wear_aud is negative (a cost), so add its magnitude back before applying
    # the counterfactual uniform rate.
    base_without_wear = record["marked_aud"] - record["wear_aud"]
    rows = []
    for rate in rates:
        marked = base_without_wear - float(rate) * record["throughput_mwh"]
        rows.append(dict(
            wear_rate_aud_mwh=float(rate),
            marked_aud=float(marked),
            delta_vs_passive_aud=float(marked - record["passive_aud"]),
        ))
    return rows


def strict_validate_saved_frame(trajectory, schema):
    """Check the saved control bounds used by the audit (physical replay is separate)."""
    # Seasonal trajectories do not save curtail_fraction; only bound the fields
    # that exist.  The full physical audit is in the study verifier.
    if schema == "seasonal":
        for column in ("charge_mw", "discharge_mw", "reserve_mw", "curtailed_mw"):
            values = trajectory[column].to_numpy(float)
            if not np.isfinite(values).all() or (values < -TOL).any():
                raise ValueError(f"Invalid seasonal control column: {column}")
        return True
    f = trajectory["curtail_fraction"].to_numpy(float)
    if not np.isfinite(f).all() or (f < -TOL).any() or (f > 1.0 + TOL).any():
        raise ValueError("Saved joint curtailment fraction outside [0,1]")
    return True
