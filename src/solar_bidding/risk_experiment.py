"""Matched fractional-actuator comparisons and inventory-aware risk scoring."""

import time
import numpy as np
import pandas as pd
from solar_bidding.model import DT, transition
from solar_bidding.scenario import empirical_cvar, solve_scenarios


def simulate_risk(
    frame,
    start,
    end,
    b,
    forecaster,
    kind,
    report_value,
    risk_weight=0.0,
    quantiles=(0.25, 0.75),
    alpha=0.75,
    record_diagnostics=True,
    progress=None,
):
    values = frame[["RRP", "solar_mw"]].to_numpy()
    point = forecaster.point_cube(frame, start, end)
    thresholds = np.quantile(values[:start, 0], quantiles)
    energy = b.initial_mwh
    rows = []
    coverage = []
    oracle = None
    if kind == "oracle":
        oracle = solve_scenarios(
            b, energy, values[start:end][None], report_value, time_limit=120.0
        )
    for t in range(start, end):
        h = min(forecaster.horizon, end - t)
        begin = time.perf_counter()
        plan = None
        indices = []
        pred_mean = np.nan
        pred_tail = np.nan
        gap = np.nan
        fraction = 0.0
        if kind.startswith("rule"):
            last = values[t - 1, 0]
            c = b.power_mw if last < thresholds[0] else 0.0
            d = b.power_mw if last > thresholds[1] else 0.0
            fraction = float(last < 0) if kind != "rule_original" else 0.0
        else:
            if kind == "oracle":
                controls = oracle.controls[t - start]
            else:
                paths, indices = forecaster.paths(
                    point[t - start], t, frame.timestamp.iloc[t], h
                )
                if kind == "point":
                    paths = point[t - start, :h][None]
                elif kind == "scenario_mean":
                    paths = paths.mean(axis=0, keepdims=True)
                elif kind not in ["scenario_neutral", "scenario_risk"]:
                    raise ValueError(kind)
                lam = risk_weight if kind == "scenario_risk" else 0.0
                plan = solve_scenarios(b, energy, paths, report_value, lam, alpha)
                controls = plan.controls[0]
                pred_mean = plan.expected_return
                pred_tail = plan.cvar_loss
                gap = plan.mip_gap
            c, d, fraction = controls[:3]
        c = max(0.0, float(c))
        d = max(0.0, float(d))
        fraction = float(np.clip(fraction, 0, 1))
        seconds = time.perf_counter() - begin
        actual = values[t]
        result = transition(
            b, energy, [c, d, 0, fraction * actual[1]], actual[0], 0, actual[1]
        )
        result.update(
            {
                "timestamp": str(frame.timestamp.iloc[t]),
                "energy_before_mwh": energy,
                "price": actual[0],
                "solar_mw": actual[1],
                "requested_charge_mw": c,
                "requested_discharge_mw": d,
                "curtail_fraction": fraction,
                "solve_seconds": seconds,
                "predicted_incremental_value": pred_mean,
                "predicted_cvar_loss": pred_tail,
                "mip_gap": gap,
            }
        )
        energy = result["energy_mwh"]
        rows.append(result)
        if progress is not None and (t - start + 1) % 288 == 0:
            progress(t - start + 1, end - start)
        if (
            record_diagnostics
            and (t - start) % 12 == 0
            and t + h <= end
            and kind == "point"
        ):
            sampled, _ = forecaster.paths(
                point[t - start], t, frame.timestamp.iloc[t], h
            )
            lo, hi = np.quantile(sampled, [0.125, 0.875], axis=0)
            truth = values[t : t + h]
            for col, index in [("price", 0), ("solar", 1)]:
                coverage.append(
                    {
                        "origin": str(frame.timestamp.iloc[t]),
                        "signal": col,
                        "horizon": h,
                        "coverage_75": float(
                            (
                                (truth[:, index] >= lo[:, index])
                                & (truth[:, index] <= hi[:, index])
                            ).mean()
                        ),
                        "width": float((hi[:, index] - lo[:, index]).mean()),
                        "point_mae": float(
                            np.abs(point[t - start, :h, index] - truth[:, index]).mean()
                        ),
                    }
                )
    trajectory = pd.DataFrame(rows)
    daily = []
    for i in range(0, len(trajectory), 288):
        block = trajectory.iloc[i : i + 288]
        if len(block) != 288:
            raise ValueError("Partial evaluation day")
        baseline = float(
            (block.price * np.minimum(block.solar_mw, b.connection_mw)).sum() * DT
        )
        cash = float(block.reward_aud.sum())
        inventory = float(
            report_value * (block.energy_mwh.iloc[-1] - block.energy_before_mwh.iloc[0])
        )
        daily.append(
            {
                "day_index": i // 288,
                "start": block.timestamp.iloc[0],
                "cash_aud": cash,
                "net_value_aud": cash + inventory,
                "passive_solar_aud": baseline,
                "incremental_value_aud": cash + inventory - baseline,
                "start_energy_mwh": float(block.energy_before_mwh.iloc[0]),
                "end_energy_mwh": float(block.energy_mwh.iloc[-1]),
            }
        )
    daily = pd.DataFrame(daily)
    loss = -daily.incremental_value_aud.to_numpy()
    cash = float(trajectory.reward_aud.sum())
    net = cash + report_value * (energy - b.initial_mwh)
    metrics = {
        "kind": kind,
        "risk_weight": risk_weight,
        "low_quantile": quantiles[0],
        "high_quantile": quantiles[1],
        "report_value_aud_mwh": report_value,
        "cash_aud": cash,
        "net_value_aud": float(net),
        "passive_solar_aud": float(daily.passive_solar_aud.sum()),
        "incremental_value_aud": float(daily.incremental_value_aud.sum()),
        "mean_daily_incremental_aud": float(daily.incremental_value_aud.mean()),
        "daily_cvar_loss_75_aud": empirical_cvar(loss, alpha),
        "worst_daily_incremental_aud": float(daily.incremental_value_aud.min()),
        "final_energy_mwh": energy,
        "projected_intervals": int((trajectory.projection_mw > 1e-5).sum()),
        "throughput_mwh": float(
            (trajectory.charge_mw + trajectory.discharge_mw).sum() * DT
        ),
        "mean_solve_ms": float(trajectory.solve_seconds.mean() * 1000),
        "p95_solve_ms": float(trajectory.solve_seconds.quantile(0.95) * 1000),
        "forecast_fit_end": forecaster.train_end,
        "calibration_end": forecaster.calibration_end,
    }
    if abs(daily.net_value_aud.sum() - net) > 1e-5:
        raise AssertionError("Daily inventory attribution mismatch")
    return trajectory, daily, metrics, pd.DataFrame(coverage)


def validation_utility(metrics, risk_weight=0.25):
    return (
        metrics["mean_daily_incremental_aud"]
        - risk_weight * metrics["daily_cvar_loss_75_aud"]
    )
