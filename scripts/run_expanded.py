"""Frozen historical holdouts; validation-only settings; resumable per-controller runs."""

import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import pandas as pd
import scipy
import sklearn
from solar_bidding.experiments import daily_values, ridge_cube, simulate
from solar_bidding.forecast import COLS, DirectRidge
from solar_bidding.model import Battery

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expanded"


def choose_alpha(frame, train, val, horizon, alphas):
    scales = np.maximum(frame[COLS].iloc[:train].std().to_numpy(), 1e-6)
    origins = np.arange(train, val - horizon + 1, horizon)
    truth = frame[COLS].to_numpy()[origins[:, None] + np.arange(horizon)]
    scores = []
    for alpha in alphas:
        model = DirectRidge(horizon, alpha).fit(frame, train)
        cube = ridge_cube(model, frame, train, val)
        error = (cube[origins - train] - truth) / scales
        scores.append({"alpha": alpha, "standardized_mse": float(np.mean(error**2))})
    return min(scores, key=lambda row: row["standardized_mse"])["alpha"], scores


def load_window(name):
    frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    return frame


def main():
    OUT.mkdir(exist_ok=True)
    config = json.loads((ROOT / "configs/expanded.json").read_text())
    b = Battery(**config["battery"])
    fingerprints = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            ROOT / "configs/expanded.json",
            *sorted((ROOT / "src/solar_bidding").glob("*.py")),
        ]
    }
    spec = {
        "fingerprints": fingerprints,
        "config": config,
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
    }
    if (OUT / "run_spec.json").exists():
        previous = json.loads((OUT / "run_spec.json").read_text())
        if previous["fingerprints"] != fingerprints:
            raise ValueError(
                "Source changed: preserve prior run and use a new output folder"
            )
    else:
        (OUT / "run_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    train = config["train_days"] * 288
    val = train + config["validation_days"] * 288
    end = val + config["test_days"] * 288
    # Only January validation is used to choose planning horizon/terminal treatment.
    frame = load_window(config["selection_window"])
    common = float(frame.RRP.iloc[:train].median())
    grid = []
    tuning = []
    if (OUT / "selected.json").exists():
        selected = json.loads((OUT / "selected.json").read_text())
    else:
        for horizon in config["horizons"]:
            alpha, scores = choose_alpha(
                frame, train, val, horizon, config["alpha_grid"]
            )
            tuning.append(
                {"horizon": horizon, "alpha_scores": scores, "selected_alpha": alpha}
            )
            model = DirectRidge(horizon, alpha).fit(frame, train)
            cube = ridge_cube(model, frame, train, val)
            for multiplier in config["planning_terminal_multipliers"]:
                _, metrics = simulate(
                    frame, train, val, b, horizon, common, multiplier, cube=cube
                )
                metrics["alpha"] = alpha
                grid.append(metrics)
                pd.DataFrame(grid).to_csv(OUT / "selection_grid.csv", index=False)
                print(
                    "January VALIDATION",
                    horizon,
                    multiplier,
                    round(metrics["net_value_aud"], 2),
                    flush=True,
                )
        best = max(grid, key=lambda row: row["net_value_aud"])
        selected = {
            "horizon": best["horizon"],
            "planning_multiplier": best["planning_multiplier"],
            "selection_window": config["selection_window"],
            "selection_metric": "validation net value at common train-median inventory mark",
            "validation_value_aud": best["net_value_aud"],
            "config_sha256": fingerprints["configs/expanded.json"],
        }
        (OUT / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
        (OUT / "selection_forecast_tuning.json").write_text(
            json.dumps(tuning, indent=2) + "\n"
        )
    metrics_all = []
    daily_all = []
    forecast_all = []
    for window in config["windows"]:
        name = window["name"]
        target = OUT / name
        target.mkdir(exist_ok=True)
        frame = load_window(name)
        if len(frame) != end:
            raise ValueError("Unexpected window length")
        # Every local training/validation block precedes its own held-out week.
        report_value = float(frame.RRP.iloc[:val].median())
        thresholds = np.quantile(frame.RRP.iloc[:val], [0.25, 0.75])
        horizons = sorted(set([config["default_horizon"], selected["horizon"]]))
        models = {}
        cubes = {}
        alpha_details = []
        for horizon in horizons:
            alpha, scores = choose_alpha(
                frame, train, val, horizon, config["alpha_grid"]
            )
            models[horizon] = DirectRidge(horizon, alpha).fit(frame, val)
            cubes[horizon] = ridge_cube(models[horizon], frame, val, end)
            alpha_details.append(
                {"horizon": horizon, "alpha": alpha, "validation_scores": scores}
            )
        (target / "forecast_tuning.json").write_text(
            json.dumps(alpha_details, indent=2) + "\n"
        )
        cases = [
            ("rule", "rule", 24, 1.0, False),
            ("persistence", "persistence", 24, 1.0, False),
            ("persistence_lex", "persistence", 24, 1.0, True),
            ("seasonal", "seasonal", 24, 1.0, False),
            ("ridge_default", "ridge", 24, 1.0, False),
            (
                "ridge_selected",
                "ridge",
                selected["horizon"],
                selected["planning_multiplier"],
                False,
            ),
            ("oracle", "oracle", 24, 1.0, False),
        ]
        for label, kind, horizon, multiplier, tie in cases:
            completion = target / (label + "_metrics.json")
            trajectory_file = target / (label + "_trajectory.csv")
            if completion.exists():
                metrics = json.loads(completion.read_text())
                trajectory = pd.read_csv(trajectory_file)
            else:
                trajectory, metrics = simulate(
                    frame,
                    val,
                    end,
                    b,
                    horizon,
                    report_value,
                    multiplier,
                    kind,
                    cubes.get(horizon),
                    False,
                    tie,
                    thresholds,
                )
                metrics.update(
                    {
                        "window": name,
                        "method": label,
                        "test_start": str(frame.timestamp.iloc[val]),
                        "test_end": str(frame.timestamp.iloc[end - 1]),
                    }
                )
                trajectory.to_csv(trajectory_file, index=False)
                completion.write_text(json.dumps(metrics, indent=2) + "\n")
            solar_only = float(
                (
                    frame.solar_mw.iloc[val:end].clip(upper=b.connection_mw)
                    * frame.RRP.iloc[val:end]
                ).sum()
                / 12
            )
            metrics["passive_solar_value_aud"] = solar_only
            metrics["incremental_battery_value_aud"] = (
                metrics["net_value_aud"] - solar_only
            )
            metrics_all.append(metrics)
            for day in daily_values(trajectory, b.initial_mwh, report_value):
                day.update({"window": name, "method": label})
                daily_all.append(day)
            print(name, "TEST", label, round(metrics["net_value_aud"], 2), flush=True)
        for method in ["persistence", "seasonal", "ridge_default", "ridge_selected"]:
            horizon = selected["horizon"] if method == "ridge_selected" else 24
            origins = np.arange(val, end - horizon + 1, horizon)
            values = frame[COLS].to_numpy()
            if method.startswith("ridge"):
                pred = cubes[horizon][origins - val]
            elif method == "persistence":
                pred = np.repeat(values[origins - 1, None, :], horizon, axis=1)
            else:
                pred = values[origins[:, None] - 288 + np.arange(horizon)]
            error = pred - values[origins[:, None] + np.arange(horizon)]
            forecast_all.append(
                {
                    "window": name,
                    "method": method,
                    "horizon": horizon,
                    **{
                        col + "_mae": float(np.abs(error[:, :, i]).mean())
                        for i, col in enumerate(COLS)
                    },
                }
            )
        pd.DataFrame(metrics_all).to_csv(OUT / "metrics.csv", index=False)
        pd.DataFrame(daily_all).to_csv(OUT / "daily_values.csv", index=False)
        pd.DataFrame(forecast_all).to_csv(OUT / "forecast_metrics.csv", index=False)
    metrics = pd.DataFrame(metrics_all)
    for name in metrics.window.unique():
        mask = metrics.window == name
        oracle = metrics.loc[mask & (metrics.method == "oracle"), "net_value_aud"].iloc[
            0
        ]
        metrics.loc[mask, "regret_aud"] = oracle - metrics.loc[mask, "net_value_aud"]
    if (metrics.regret_aud < -0.02).any():
        raise AssertionError("Hindsight bound exceeded")
    metrics.to_csv(OUT / "metrics.csv", index=False)
    (OUT / "COMPLETE.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "windows": 3,
                "test_days": 21,
                "controller_runs": len(metrics),
                "selected": selected,
            },
            indent=2,
        )
        + "\n"
    )
    print("Expanded evaluation complete", flush=True)


if __name__ == "__main__":
    main()
