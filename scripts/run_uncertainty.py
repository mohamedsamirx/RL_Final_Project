"""Frozen risk experiment with disjoint train/calibration/validation/test stages."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy
import sklearn
from solar_bidding.model import Battery
from solar_bidding.risk_experiment import simulate_risk, validation_utility
from solar_bidding.uncertainty import JointResidualBootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/uncertainty"


def load(name):
    frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    return frame


def fit(frame, c):
    train = c["train_days"] * 288
    cal = train + c["calibration_days"] * 288
    return JointResidualBootstrap(
        c["horizon"],
        c["ridge_alpha"],
        c["scenarios"],
        c["seed"],
        c["solar_capacity_mw"],
        c["calibration_origin_stride"],
        c["clock_match_hours"],
    ).fit(frame, train, cal)


def main():
    OUT.mkdir(exist_ok=True)
    c = json.loads((ROOT / "configs/uncertainty.json").read_text())
    b = Battery(**c["battery"])
    paths = [
        Path(__file__),
        ROOT / "configs/uncertainty.json",
        *sorted((ROOT / "src/solar_bidding").glob("*.py")),
    ]
    spec = {
        "config": c,
        "fingerprints": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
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
            raise ValueError("Core source changed; preserve old run before restarting")
    else:
        (OUT / "run_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    train = c["train_days"] * 288
    cal = train + c["calibration_days"] * 288
    val = cal + c["validation_days"] * 288
    end = val + c["test_days"] * 288
    selection_path = OUT / "selected.json"
    if selection_path.exists():
        selected = json.loads(selection_path.read_text())
    else:
        frame = load(c["selection_window"])
        model = fit(frame, c)
        mark = float(frame.RRP.iloc[:cal].median())
        scores = []
        for low in c["rule_low_quantiles"]:
            for high in c["rule_high_quantiles"]:
                _, _, metrics, _ = simulate_risk(
                    frame,
                    cal,
                    val,
                    b,
                    model,
                    "rule_tuned",
                    mark,
                    quantiles=(low, high),
                    record_diagnostics=False,
                )
                metrics["utility"] = validation_utility(
                    metrics, c["validation_daily_risk_weight"]
                )
                metrics["family"] = "rule"
                scores.append(metrics)
                print(
                    "VALIDATION rule",
                    low,
                    high,
                    round(metrics["utility"], 2),
                    flush=True,
                )
        for risk in c["risk_weights"]:
            _, _, metrics, _ = simulate_risk(
                frame,
                cal,
                val,
                b,
                model,
                "scenario_risk",
                mark,
                risk_weight=risk,
                record_diagnostics=False,
                progress=lambda i, n: print("VALIDATION risk", risk, i, n, flush=True),
            )
            metrics["utility"] = validation_utility(
                metrics, c["validation_daily_risk_weight"]
            )
            metrics["family"] = "scenario"
            scores.append(metrics)
            pd.DataFrame(scores).to_csv(OUT / "validation_selection.csv", index=False)
            print(
                "VALIDATION risk complete",
                risk,
                round(metrics["utility"], 2),
                flush=True,
            )
        rule = max(
            [r for r in scores if r["family"] == "rule"], key=lambda r: r["utility"]
        )
        risk = max(
            [r for r in scores if r["family"] == "scenario"], key=lambda r: r["utility"]
        )
        selected = {
            "selection_window": c["selection_window"],
            "low_quantile": rule["low_quantile"],
            "high_quantile": rule["high_quantile"],
            "risk_weight": risk["risk_weight"],
            "risk_utility": risk["utility"],
            "rule_utility": rule["utility"],
            "metric": "mean daily incremental value - 0.25 * CVaR_0.75(daily incremental loss)",
            "horizon": c["horizon"],
            "scenario_count": c["scenarios"],
        }
        selection_path.write_text(json.dumps(selected, indent=2) + "\n")
        print("FROZEN SELECTION", selected, flush=True)
    all_metrics = []
    all_daily = []
    coverage = []
    for window in c["windows"]:
        name = window["name"]
        frame = load(name)
        model = fit(frame, c)
        target = OUT / name
        target.mkdir(exist_ok=True)
        if len(frame) != end:
            raise ValueError("Unexpected interval count")
        np.savez_compressed(
            target / "residual_library.npz",
            residuals=model.residuals,
            origins=model.origins,
            clock_minutes=model.clock_minutes,
        )
        (target / "calibration.json").write_text(
            json.dumps(
                {
                    "train_end": train,
                    "calibration_end": cal,
                    "validation_end": val,
                    "test_end": end,
                    "calibration_paths": len(model.origins),
                    "origin_stride": c["calibration_origin_stride"],
                    "last_calibration_target_index": int(
                        model.origins[-1] + c["horizon"] - 1
                    ),
                    "forecast_refit_after_calibration": False,
                },
                indent=2,
            )
            + "\n"
        )
        mark = float(frame.RRP.iloc[:val].median())
        cases = [
            ("rule_original", 0.0, (0.25, 0.75)),
            ("rule_sign", 0.0, (0.25, 0.75)),
            ("rule_tuned", 0.0, (selected["low_quantile"], selected["high_quantile"])),
            ("point", 0.0, (0.25, 0.75)),
            ("scenario_mean", 0.0, (0.25, 0.75)),
            ("scenario_neutral", 0.0, (0.25, 0.75)),
            ("scenario_risk", selected["risk_weight"], (0.25, 0.75)),
            ("oracle", 0.0, (0.25, 0.75)),
        ]
        for kind, risk, quantiles in cases:
            completion = target / (kind + "_metrics.json")
            trajectory_path = target / (kind + "_trajectory.csv")
            daily_path = target / (kind + "_daily.csv")
            if completion.exists():
                metrics = json.loads(completion.read_text())
                daily = pd.read_csv(daily_path)
            else:
                tr, daily, metrics, forecast = simulate_risk(
                    frame,
                    val,
                    end,
                    b,
                    model,
                    kind,
                    mark,
                    risk,
                    quantiles,
                    c["cvar_alpha"],
                    progress=lambda i, n: print(name, kind, i, n, flush=True),
                )
                metrics.update(
                    {
                        "window": name,
                        "test_start": str(frame.timestamp.iloc[val]),
                        "test_end": str(frame.timestamp.iloc[end - 1]),
                    }
                )
                tr.to_csv(trajectory_path, index=False)
                daily.to_csv(daily_path, index=False)
                if len(forecast):
                    forecast.to_csv(target / "forecast_calibration.csv", index=False)
                completion.write_text(json.dumps(metrics, indent=2) + "\n")
            metrics["window"] = name
            daily["window"] = name
            daily["method"] = kind
            all_metrics.append(metrics)
            all_daily.append(daily)
            print(
                name,
                "TEST COMPLETE",
                kind,
                round(metrics["net_value_aud"], 2),
                "daily loss CVaR",
                round(metrics["daily_cvar_loss_75_aud"], 2),
                flush=True,
            )
        coverage.append(
            pd.read_csv(target / "forecast_calibration.csv").assign(window=name)
        )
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
        raise AssertionError("Oracle bound exceeded")
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(coverage, ignore_index=True).to_csv(
        OUT / "forecast_calibration.csv", index=False
    )
    (OUT / "COMPLETE.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "test_days": 28,
                "test_market_intervals": 8064,
                "controller_runs": len(metrics),
                "selected": selected,
            },
            indent=2,
        )
        + "\n"
    )
    print("Uncertainty experiment complete", flush=True)


if __name__ == "__main__":
    main()
