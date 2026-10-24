"""Reproducible chronological pilot: same physics, forecasts, horizon and terminal value."""

import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from solar_bidding.data import clean_prices
from solar_bidding.forecast import COLS, DirectRidge, persistence, seasonal
from solar_bidding.model import Battery, DT, optimize, transition

ROOT = Path(__file__).resolve().parents[1]


def prepare(config):
    raw = pd.read_csv(ROOT / "data/processed/prices_raw.csv")
    frame = clean_prices(raw)
    solar = pd.read_csv(ROOT / "data/processed/solar_raw.csv")
    solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
        "Etc/GMT-10"
    )
    if solar.timestamp.duplicated().any():
        raise ValueError("Duplicate solar")
    frame = frame.drop(columns="solar_mw").merge(
        solar[["timestamp", "SCADAVALUE"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    if not np.isfinite(frame.SCADAVALUE).all():
        raise ValueError("Missing solar")
    # Shape-only rescaling from published 102 MW plant to hypothetical 20 MW plant.
    negatives = int((frame.SCADAVALUE < 0).sum())
    frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * 20 / 102
    frame.to_csv(ROOT / "data/processed/market.csv", index=False)
    report = {
        "rows": len(frame),
        "region": config["region"],
        "first": str(frame.timestamp.iloc[0]),
        "last": str(frame.timestamp.iloc[-1]),
        "interval_minutes": 5,
        "missing_intervals": 0,
        "duplicates": 0,
        "raw_rows": len(raw),
        "intervention_rows_removed": len(raw) - len(frame),
        "negative_scada_clipped": negatives,
        "units": {
            "RRP": "AUD/MWh",
            "RAISE6SECRRP": "AUD/MWh of enabled capacity per hour",
            "SCADAVALUE": "MW instantaneous telemetry",
            "solar_mw": "MW scaled telemetry proxy",
        },
        "ranges": {
            c: {"min": float(frame[c].min()), "max": float(frame[c].max())}
            for c in COLS
        },
        "solar_assumption": "NYNGAN1 measured SCADA / 102 * 20; clipped at zero; NOT unconstrained availability, NOT settlement interval-average generation.",
    }
    (ROOT / "reports/data_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for ax, col in zip(axes, COLS):
        ax.plot(frame.timestamp, frame[col], lw=0.6)
        ax.set_ylabel(col)
        ax.grid(alpha=0.2)
    axes[0].set_title(
        "NSW energy, Raise 6-second price, and scaled NYNGAN1 telemetry (AEST)"
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/signals.png", dpi=160)
    plt.close(fig)
    return frame


def rollout(frame, start, end, b, horizon, terminal, market, method, model, thresholds):
    e = b.initial_mwh
    rows = []
    reserve_enabled = market == "solar_reserve"
    oracle = None
    if method == "perfect_foresight":
        actual = frame[COLS].iloc[start:end].to_numpy().copy()
        if market == "energy":
            actual[:, 2] = 0
        oracle = optimize(
            b, e, actual[:, 0], actual[:, 1], actual[:, 2], terminal, reserve_enabled
        )
    for t in range(start, end):
        h = min(horizon, end - t)
        solar = float(frame.solar_mw.iloc[t]) if market != "energy" else 0.0
        begin = time.perf_counter()
        if method == "rule":
            last = frame.RRP.iloc[t - 1]
            action = (
                b.power_mw if last < thresholds[0] else 0.0,
                b.power_mw if last > thresholds[1] else 0.0,
                0.0,
            )
        else:
            if oracle is not None:
                row = oracle[t - start]
            else:
                forecast = (
                    model.predict(frame, t, h)
                    if method == "ridge_mpc"
                    else (
                        persistence(frame, t, h)
                        if method == "persistence_mpc"
                        else seasonal(frame, t, h)
                    )
                )
                if market == "energy":
                    forecast[:, 2] = 0
                row = optimize(
                    b,
                    e,
                    forecast[:, 0],
                    forecast[:, 1],
                    forecast[:, 2],
                    terminal,
                    reserve_enabled,
                )[0]
            action = (
                max(0.0, row[0]),
                max(0.0, row[1]),
                max(0.0, row[4]),
                max(0.0, row[2]),
            )
        seconds = time.perf_counter() - begin
        result = transition(
            b,
            e,
            action,
            float(frame.RRP.iloc[t]),
            float(frame.RAISE6SECRRP.iloc[t]),
            solar,
        )
        result.update(
            {
                "timestamp": str(frame.timestamp.iloc[t]),
                "market": market,
                "method": method,
                "price": frame.RRP.iloc[t],
                "solar_mw": solar,
                "energy_before_mwh": e,
                "solve_seconds": seconds,
            }
        )
        e = result["energy_mwh"]
        rows.append(result)
    trajectory = pd.DataFrame(rows)
    cash = trajectory.reward_aud.sum()
    # Use 288-interval blocks to avoid a separate midnight-labelled partial day.
    daily = trajectory.reward_aud.to_numpy().reshape(-1, 288).sum(axis=1)
    metrics = {
        "market": market,
        "method": method,
        "cash_aud": float(cash),
        "terminal_adjustment_aud": float(terminal * (e - b.initial_mwh)),
        "net_value_aud": float(cash + terminal * (e - b.initial_mwh)),
        "energy_revenue_aud": float(trajectory.energy_revenue_aud.sum()),
        "reserve_revenue_aud": float(trajectory.reserve_revenue_aud.sum()),
        "degradation_aud": float(trajectory.degradation_aud.sum()),
        "throughput_mwh": float(
            (trajectory.charge_mw + trajectory.discharge_mw).sum() * DT
        ),
        "curtailed_mwh": float(trajectory.curtailed_mw.sum() * DT),
        "final_energy_mwh": e,
        "mean_solve_ms": float(trajectory.solve_seconds.mean() * 1000),
        "max_projection_mw": float(trajectory.projection_mw.max()),
        "projected_intervals": int((trajectory.projection_mw > 1e-5).sum()),
        "worst_day_cash_aud": float(daily.min()),
        "violations": int(
            (
                (trajectory.energy_mwh < -1e-6)
                | (trajectory.energy_mwh > b.capacity_mwh + 1e-6)
                | (
                    trajectory.export_mw + trajectory.reserve_mw
                    > b.connection_mw + 1e-6
                )
                | (trajectory.export_mw < -b.connection_mw - 1e-6)
                | (trajectory.discharge_mw + trajectory.reserve_mw > b.power_mw + 1e-6)
                | (
                    trajectory.reserve_mw * b.reserve_duration_h / b.eta_discharge
                    > trajectory.energy_mwh + 1e-6
                )
            ).sum()
        ),
    }
    return trajectory, metrics


def main():
    config = json.loads((ROOT / "configs/pilot.json").read_text())
    np.random.seed(config["seed"])
    frame = prepare(config)
    h = config["horizon"]
    train = config["train_days"] * 288
    val = train + config["validation_days"] * 288
    end = val + config["test_days"] * 288
    if len(frame) != end:
        raise ValueError(f"Expected {end} intervals; got {len(frame)}")
    # Hyperparameter selection only on validation data, using all 3 standardized forecast targets.
    scales = frame[COLS].iloc[:train].std().to_numpy()
    scales = np.maximum(scales, 1e-6)
    tuning = []
    models = {}
    for alpha in [1.0, 100.0, 10000.0]:
        model = DirectRidge(h, alpha).fit(frame, train)
        errors = []
        for t in range(train, val - h + 1, h):
            errors.append(
                (model.predict(frame, t, h) - frame[COLS].iloc[t : t + h].to_numpy())
                / scales
            )
        score = float(np.mean(np.square(errors)))
        tuning.append({"alpha": alpha, "validation_standardized_mse": score})
        models[alpha] = model
    selected = min(tuning, key=lambda row: row["validation_standardized_mse"])["alpha"]
    # Refit with validation observations; test targets remain excluded.
    model = DirectRidge(h, selected).fit(frame, val)
    terminal = float(frame.RRP.iloc[:val].median())
    thresholds = np.quantile(frame.RRP.iloc[:val], [0.25, 0.75])
    forecast_metrics = []
    for method, func in [
        ("persistence", persistence),
        ("seasonal", seasonal),
        ("ridge", model.predict),
    ]:
        errors = []
        for t in range(val, end - h + 1, h):
            errors.append(func(frame, t, h) - frame[COLS].iloc[t : t + h].to_numpy())
        errors = np.concatenate(errors)
        forecast_metrics.append(
            {
                "method": method,
                **{
                    col + "_mae": float(np.abs(errors[:, i]).mean())
                    for i, col in enumerate(COLS)
                },
            }
        )
    all_rows = []
    metrics = []
    for market in ["energy", "solar", "solar_reserve"]:
        for method in [
            "rule",
            "persistence_mpc",
            "seasonal_mpc",
            "ridge_mpc",
            "perfect_foresight",
        ]:
            tr, m = rollout(
                frame,
                val,
                end,
                Battery(**config["battery"]),
                h,
                terminal,
                market,
                method,
                model,
                thresholds,
            )
            all_rows.append(tr)
            metrics.append(m)
            print(
                market,
                method,
                round(m["net_value_aud"], 2),
                "violations",
                m["violations"],
                flush=True,
            )
    metrics = pd.DataFrame(metrics)
    for market in metrics.market.unique():
        mask = metrics.market == market
        oracle = metrics.loc[
            mask & (metrics.method == "perfect_foresight"), "net_value_aud"
        ].iloc[0]
        metrics.loc[mask, "regret_aud"] = oracle - metrics.loc[mask, "net_value_aud"]
        if (metrics.loc[mask, "regret_aud"] < -0.01).any():
            raise AssertionError(
                "Controller exceeded identical-model hindsight optimum"
            )
    trajectories = pd.concat(all_rows, ignore_index=True)
    metrics.to_csv(ROOT / "reports/metrics.csv", index=False)
    trajectories.to_csv(ROOT / "reports/trajectories.csv", index=False)
    (ROOT / "reports/forecast_metrics.json").write_text(
        json.dumps(forecast_metrics, indent=2) + "\n"
    )
    metadata = {
        "config": config,
        "config_sha256": hashlib.sha256(
            (ROOT / "configs/pilot.json").read_bytes()
        ).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "selected_alpha": selected,
        "tuning": tuning,
        "terminal_aud_mwh": terminal,
        "train_intervals": [0, train],
        "validation_intervals": [train, val],
        "test_intervals": [val, end],
        "test_start": str(frame.timestamp.iloc[val]),
        "test_end": str(frame.timestamp.iloc[end - 1]),
        "caution": "14-day pilot. No seasonal robustness claim; solar is scaled telemetry, reserve assumes enablement and zero activation.",
    }
    (ROOT / "reports/run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    metrics.pivot(index="method", columns="market", values="net_value_aud").plot.bar(
        ax=ax
    )
    ax.set_ylabel("AUD including terminal inventory adjustment")
    ax.set_title("Four-day pilot: price-taking model; hypothetical reserve enablement")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/revenue.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for method in ["persistence_mpc", "seasonal_mpc", "ridge_mpc", "perfect_foresight"]:
        tr = trajectories[
            (trajectories.market == "solar_reserve") & (trajectories.method == method)
        ]
        stamp = pd.to_datetime(tr.timestamp)
        axes[0].plot(stamp, tr.energy_mwh, label=method, lw=0.8)
        axes[1].plot(stamp, tr.reserve_mw, label=method, lw=0.8)
        axes[2].plot(stamp, tr.reward_aud.cumsum(), label=method, lw=0.8)
    for ax, label in zip(
        axes, ["Energy (MWh)", "Reserve (MW)", "Cumulative cash (AUD)"]
    ):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/trajectories.png", dpi=160)
    plt.close(fig)
    print("Saved reports and figures.", flush=True)


if __name__ == "__main__":
    main()
