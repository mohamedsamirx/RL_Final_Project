"""V2: bounded prediction training versus horizonwise SPO+ and value selection."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy
import sklearn
from run_calibration import fit_model as fit_scenario_base
from solar_bidding.calibration import ensemble_crps
from solar_bidding.decision_learning import (
    PointCostForecaster,
    MarketBoundedScenarios,
    train_spo,
)
from solar_bidding.model import Battery
from solar_bidding.risk_experiment import simulate_risk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/decision_focus"


def load(name):
    f = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
    f["timestamp"] = pd.to_datetime(f.timestamp)
    return f


def scenario_model(frame, c, variant):
    return MarketBoundedScenarios(fit_scenario_base(frame, c, variant), c)


def training(frame, c, b, name):
    target = OUT / name
    target.mkdir(exist_ok=True)
    path = target / "spo_checkpoints.npz"
    if path.exists():
        with np.load(path) as saved:
            return {key: saved[key] for key in saved.files}
    checkpoints, logs, metadata = train_spo(
        frame,
        c,
        b,
        progress=lambda lr, epoch, loss: print(
            name, "TRAIN SPO", lr, epoch, round(loss, 3), flush=True
        ),
    )
    np.savez_compressed(path, **checkpoints)
    pd.DataFrame(logs).to_csv(target / "training_log.csv", index=False)
    (target / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return checkpoints


def forecast_scores(frame, c, model, start, end):
    point = model.point_cube(frame, start, end)
    values = frame[["RRP", "solar_mw"]].to_numpy()
    scales = np.maximum(
        frame[["RRP", "solar_mw"]].iloc[: c["train_days"] * 288].std().to_numpy(), 1e-6
    )
    rows = []
    for t in range(start, end - c["horizon"] + 1, 12):
        h = c["horizon"]
        paths, _ = model.paths(point[t - start], t, frame.timestamp.iloc[t], h)
        truth = values[t : t + h]
        crps = ensemble_crps(paths, truth)
        for j, signal in enumerate(["price", "solar"]):
            rows.append(
                {
                    "origin_index": t,
                    "signal": signal,
                    "empirical_crps": float(crps[:, j].mean()),
                    "normalized_crps": float(crps[:, j].mean() / scales[j]),
                    "ensemble_mae": float(
                        np.abs(paths.mean(axis=0)[:, j] - truth[:, j]).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def price_mse(frame, model, start, end):
    point = model.point_cube(frame, start, end)
    origins = np.arange(start, end - model.horizon + 1, 12)
    actual = frame.RRP.to_numpy()[origins[:, None] + np.arange(model.horizon)]
    return float(np.square(point[origins - start, :, 0] - actual).mean())


def run_case(
    frame, c, b, model, kind, start, end, mark, label, risk=0.0, quantiles=(0.25, 0.75)
):
    return simulate_risk(
        frame,
        start,
        end,
        b,
        model,
        kind,
        mark,
        risk,
        quantiles,
        c["cvar_alpha"],
        record_diagnostics=False,
        progress=lambda i, n: print(label, i, n, flush=True),
    )


def main():
    OUT.mkdir(exist_ok=True)
    c = json.loads((ROOT / "configs/decision_focus.json").read_text())
    b = Battery(**c["battery"])
    source = [
        Path(__file__),
        ROOT / "configs/decision_focus.json",
        *sorted((ROOT / "src/solar_bidding").glob("*.py")),
    ]
    spec = {
        "config": c,
        "fingerprints": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source
        },
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }
    if (OUT / "run_spec.json").exists():
        if (
            json.loads((OUT / "run_spec.json").read_text())["fingerprints"]
            != spec["fingerprints"]
        ):
            raise ValueError("Source drift; preserve this run before replacing")
    else:
        (OUT / "run_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    train = c["train_days"] * 288
    cal = train + c["calibration_days"] * 288
    val = cal + c["validation_days"] * 288
    selected_path = OUT / "selected.json"
    if selected_path.exists():
        selected = json.loads(selected_path.read_text())
    else:
        frame = load(c["selection_window"])
        mark = float(frame.RRP.iloc[:train].median())
        weights = training(frame, c, b, c["selection_window"])
        validation = []
        for key, w in weights.items():
            record_path = OUT / ("validation_spo_" + key + ".json")
            if record_path.exists():
                metrics = json.loads(record_path.read_text())
            else:
                model = PointCostForecaster(frame, c, w)
                _, _, metrics, _ = run_case(
                    frame, c, b, model, "point", cal, val, mark, "VALIDATION SPO " + key
                )
                metrics.update(
                    {"checkpoint": key, "price_mse": price_mse(frame, model, cal, val)}
                )
                record_path.write_text(json.dumps(metrics, indent=2) + "\n")
            validation.append(metrics)
            print(
                "VALIDATION SPO COMPLETE",
                key,
                round(metrics["net_value_aud"], 2),
                flush=True,
            )
        pd.DataFrame(validation).to_csv(
            OUT / "validation_spo_selection.csv", index=False
        )
        value_best = max(validation, key=lambda r: r["net_value_aud"])
        forecast_best = min(validation, key=lambda r: r["price_mse"])
        alpha_scores = []
        for alpha in c["ridge_alpha_candidates"]:
            model = PointCostForecaster(frame, c, price_alpha=alpha)
            _, _, metrics, _ = run_case(
                frame, c, b, model, "point", cal, val, mark, f"VALIDATION ridge {alpha}"
            )
            metrics.update(
                {"alpha": alpha, "price_mse": price_mse(frame, model, cal, val)}
            )
            alpha_scores.append(metrics)
        pd.DataFrame(alpha_scores).to_csv(
            OUT / "validation_ridge_selection.csv", index=False
        )
        alpha_best = max(alpha_scores, key=lambda r: r["net_value_aud"])
        scenario_scores = []
        for variant in c["calibration_candidates"]:
            model = scenario_model(frame, c, variant)
            scores = forecast_scores(frame, c, model, cal, val)
            score = float(scores.normalized_crps.mean())
            scenario_scores.append({"variant": variant, "normalized_crps": score})
            scores.to_csv(
                OUT / ("validation_forecast_" + variant + ".csv"), index=False
            )
            pd.DataFrame(model.trace).to_csv(
                OUT / ("validation_maturity_" + variant + ".csv"), index=False
            )
        pd.DataFrame(scenario_scores).to_csv(
            OUT / "validation_scenario_selection.csv", index=False
        )
        scenario_best = min(scenario_scores, key=lambda r: r["normalized_crps"])
        rule_scores = []
        for low in c["rule_low_quantiles"]:
            for high in c["rule_high_quantiles"]:
                _, _, metrics, _ = simulate_risk(
                    frame,
                    cal,
                    val,
                    b,
                    PointCostForecaster(frame, c),
                    "rule_tuned",
                    mark,
                    quantiles=(low, high),
                    record_diagnostics=False,
                )
                rule_scores.append(metrics)
        pd.DataFrame(rule_scores).to_csv(
            OUT / "validation_rule_selection.csv", index=False
        )
        rule_best = max(rule_scores, key=lambda r: r["net_value_aud"])
        selected = {
            "selection_window": c["selection_window"],
            "spo_value_checkpoint": value_best["checkpoint"],
            "spo_forecast_checkpoint": forecast_best["checkpoint"],
            "ridge_value_alpha": alpha_best["alpha"],
            "scenario_variant": scenario_best["variant"],
            "rule_low_quantile": rule_best["low_quantile"],
            "rule_high_quantile": rule_best["high_quantile"],
            "risk_weight": c["risk_weight"],
            "test_outcomes_used": False,
        }
        selected_path.write_text(json.dumps(selected, indent=2) + "\n")
        print("FROZEN SELECTION", selected, flush=True)
    all_metrics = []
    all_daily = []
    all_forecasts = []
    for window in c["windows"]:
        name = window["name"]
        frame = load(name)
        end = val + window["test_days"] * 288
        if len(frame) != end:
            raise ValueError("Unexpected market length")
        mark = float(frame.RRP.iloc[:train].median())
        weights = training(frame, c, b, name)
        target = OUT / name
        quantiles = (selected["rule_low_quantile"], selected["rule_high_quantile"])
        cases = [
            ("rule", "rule_tuned", PointCostForecaster(frame, c), 0.0),
            ("A_mse_point", "point", PointCostForecaster(frame, c), 0.0),
            (
                "B_score_scenario",
                "scenario_risk",
                scenario_model(frame, c, selected["scenario_variant"]),
                c["risk_weight"],
            ),
            (
                "C_spo_decision",
                "point",
                PointCostForecaster(
                    frame, c, weights[selected["spo_value_checkpoint"]]
                ),
                0.0,
            ),
            (
                "C_spo_forecast",
                "point",
                PointCostForecaster(
                    frame, c, weights[selected["spo_forecast_checkpoint"]]
                ),
                0.0,
            ),
            (
                "D_ridge_decision",
                "point",
                PointCostForecaster(
                    frame, c, price_alpha=selected["ridge_value_alpha"]
                ),
                0.0,
            ),
            ("oracle", "oracle", PointCostForecaster(frame, c), 0.0),
        ]
        for label, kind, model, risk in cases:
            done = target / (label + "_metrics.json")
            daily_path = target / (label + "_daily.csv")
            if done.exists():
                metrics = json.loads(done.read_text())
                daily = pd.read_csv(daily_path)
            else:
                tr, daily, metrics, _ = run_case(
                    frame,
                    c,
                    b,
                    model,
                    kind,
                    val,
                    end,
                    mark,
                    name + " " + label,
                    risk,
                    quantiles,
                )
                metrics.update(
                    {
                        "kind": label,
                        "base_kind": kind,
                        "window": name,
                        "role": window["role"],
                        "test_days": window["test_days"],
                        "test_start": str(frame.timestamp.iloc[val]),
                        "test_end": str(frame.timestamp.iloc[end - 1]),
                        "effective_risk_weight": risk,
                        "online_price_floor": c["price_floor"],
                        "online_price_cap": c["price_cap"],
                    }
                )
                tr.to_csv(target / (label + "_trajectory.csv"), index=False)
                daily.to_csv(daily_path, index=False)
                if len(model.trace):
                    pd.DataFrame(model.trace).to_csv(
                        target / (label + "_maturity.csv"), index=False
                    )
                done.write_text(json.dumps(metrics, indent=2) + "\n")
            all_metrics.append(metrics)
            daily["window"] = name
            daily["method"] = label
            all_daily.append(daily)
            print(
                name,
                "TEST COMPLETE",
                label,
                round(metrics["net_value_aud"], 2),
                flush=True,
            )
        # Proper scores and price error are descriptive; they never reselect checkpoints.
        for label in [
            "A_mse_point",
            "B_score_scenario",
            "C_spo_decision",
            "C_spo_forecast",
            "D_ridge_decision",
        ]:
            path = target / (label + "_forecast_scores.csv")
            if path.exists():
                scores = pd.read_csv(path)
            else:
                model = next(model for key, _, model, _ in cases if key == label)
                scores = forecast_scores(frame, c, model, val, end)
                scores.to_csv(path, index=False)
            all_forecasts.append(scores.assign(window=name, method=label))
        pd.DataFrame(all_metrics).to_csv(OUT / "metrics.csv", index=False)
        pd.concat(all_daily, ignore_index=True).to_csv(
            OUT / "daily_values.csv", index=False
        )
    metrics = pd.DataFrame(all_metrics)
    for name in metrics.window.unique():
        mask = metrics.window == name
        oracle = metrics.loc[mask & (metrics.kind == "oracle"), "net_value_aud"].iloc[0]
        metrics.loc[mask, "regret_aud"] = oracle - metrics.loc[mask, "net_value_aud"]
    if (metrics.regret_aud < -0.05).any():
        raise AssertionError("Hindsight bound exceeded")
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(all_forecasts, ignore_index=True).to_csv(
        OUT / "forecast_scores.csv", index=False
    )
    (OUT / "COMPLETE.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "controller_runs": len(metrics),
                "test_days": sum(w["test_days"] for w in c["windows"]),
                "selected": selected,
            },
            indent=2,
        )
        + "\n"
    )
    print("Decision-focused experiment complete", flush=True)


if __name__ == "__main__":
    main()
