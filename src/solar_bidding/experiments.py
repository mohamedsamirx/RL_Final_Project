"""Chronological experiments with a common reporting value across planner settings."""

import time
import numpy as np
import pandas as pd
from solar_bidding.forecast import COLS, feature_matrix
from solar_bidding.model import DT, optimize, transition


def ridge_cube(model, frame, start, end):
    if start < model.fit_end:
        raise ValueError("Training targets overlap forecasts")
    result = model.model.predict(feature_matrix(frame, np.arange(start, end))).reshape(
        end - start, model.horizon, 3
    )
    result[:, :, 1:] = np.maximum(result[:, :, 1:], 0)
    return result


def simulate(
    frame,
    start,
    end,
    b,
    horizon,
    report_value,
    planning_multiplier=1.0,
    kind="ridge",
    cube=None,
    reserve=False,
    tie_break=False,
    thresholds=None,
    reset_daily=False,
):
    """Execute all intervals, no downsampling. Input cube must be prepared causally."""
    values = frame[COLS].to_numpy()
    energy = b.initial_mwh
    rows = []
    oracle = None
    if kind == "oracle":
        oracle = optimize(b, energy, *values[start:end].T, report_value, reserve)
    for t in range(start, end):
        if reset_daily and (t - start) % 288 == 0:
            energy = b.initial_mwh
        h = min(horizon, end - t)
        begin = time.perf_counter()
        if kind == "rule":
            last = values[t - 1, 0]
            action = (
                b.power_mw if last < thresholds[0] else 0.0,
                b.power_mw if last > thresholds[1] else 0.0,
                0.0,
                0.0,
            )
        else:
            if kind == "oracle":
                plan = oracle[t - start]
            else:
                if kind == "ridge":
                    forecast = cube[t - start, :h].copy()
                elif kind == "persistence":
                    forecast = np.tile(values[t - 1], (h, 1))
                elif kind == "seasonal":
                    if h > 288:
                        raise ValueError("Seasonal forecast would use future data")
                    forecast = values[t - 288 : t - 288 + h].copy()
                else:
                    raise ValueError(kind)
                plan = optimize(
                    b,
                    energy,
                    *forecast.T,
                    planning_multiplier * report_value,
                    reserve,
                    tie_break=tie_break,
                )[0]
            action = np.maximum([plan[0], plan[1], plan[4], plan[2]], 0.0)
        elapsed = time.perf_counter() - begin
        result = transition(b, energy, action, *values[t])
        result.update(
            {
                "timestamp": str(frame.timestamp.iloc[t]),
                "energy_before_mwh": energy,
                "price": values[t, 0],
                "reserve_price": values[t, 1],
                "solar_mw": values[t, 2],
                "solve_seconds": elapsed,
            }
        )
        rows.append(result)
        energy = result["energy_mwh"]
    trajectory = pd.DataFrame(rows)
    cash = trajectory.reward_aud.sum()
    metrics = {
        "kind": kind,
        "horizon": horizon,
        "planning_multiplier": planning_multiplier,
        "tie_break": tie_break,
        "cash_aud": float(cash),
        "report_value_aud_mwh": report_value,
        "terminal_adjustment_aud": float(report_value * (energy - b.initial_mwh)),
        "net_value_aud": float(cash + report_value * (energy - b.initial_mwh)),
        "final_energy_mwh": energy,
        "reserve_revenue_aud": float(trajectory.reserve_revenue_aud.sum()),
        "throughput_mwh": float(
            (trajectory.charge_mw + trajectory.discharge_mw).sum() * DT
        ),
        "projected_intervals": int((trajectory.projection_mw > 1e-5).sum()),
        "mean_solve_ms": float(trajectory.solve_seconds.mean() * 1000),
    }
    return trajectory, metrics


def daily_values(trajectory, initial_energy, report_value):
    """Mark each 288-interval block at the same fixed value, preserving continuity."""
    rows = []
    for start in range(0, len(trajectory), 288):
        block = trajectory.iloc[start : start + 288]
        if len(block) != 288:
            raise ValueError("Partial evaluation day")
        before = float(block.energy_before_mwh.iloc[0])
        after = float(block.energy_mwh.iloc[-1])
        rows.append(
            {
                "day_index": start // 288,
                "start": block.timestamp.iloc[0],
                "cash_aud": float(block.reward_aud.sum()),
                "net_value_aud": float(
                    block.reward_aud.sum() + report_value * (after - before)
                ),
                "start_energy_mwh": before,
                "end_energy_mwh": after,
            }
        )
    if (
        abs(
            sum(row["net_value_aud"] for row in rows)
            - (
                trajectory.reward_aud.sum()
                + report_value * (trajectory.energy_mwh.iloc[-1] - initial_energy)
            )
        )
        > 1e-5
    ):
        raise AssertionError("Daily inventory attribution does not telescope")
    return rows
