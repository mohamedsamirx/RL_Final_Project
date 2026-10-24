"""Causal rolling calibration, proper forecast scoring and external spike stress."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy
import sklearn
from solar_bidding.calibration import (
    MaturedResidualEnsemble,
    TracedFixedBootstrap,
    ensemble_crps,
)
from solar_bidding.model import Battery
from solar_bidding.risk_experiment import simulate_risk, validation_utility

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/calibration"


def load(name):
    frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    return frame


def fit_model(frame, c, variant):
    args = (
        c["horizon"],
        c["ridge_alpha"],
        c["scenarios"],
        c["seed"],
        c["solar_capacity_mw"],
        c["calibration_origin_stride"],
        c["clock_match_hours"],
    )
    model = (
        TracedFixedBootstrap(*args)
        if variant == "fixed"
        else MaturedResidualEnsemble(
            *args, window_days=c["rolling_error_days"], variant=variant
        )
    )
    train = c["train_days"] * 288
    return model.fit(frame, train, train + c["calibration_days"] * 288)


def forecast_scores(frame, c, variant, start, end):
    model = fit_model(frame, c, variant)
    points = model.point_cube(frame, start, end)
    truth = frame[["RRP", "solar_mw"]].to_numpy()
    train = c["train_days"] * 288
    scales = np.maximum(frame[["RRP", "solar_mw"]].iloc[:train].std().to_numpy(), 1e-6)
    rows = []
    for t in range(start, end, 12):
        h = min(c["horizon"], end - t)
        paths, _ = model.paths(points[t - start], t, frame.timestamp.iloc[t], h)
        actual = truth[t : t + h]
        crps = ensemble_crps(paths, actual)
        for method in c["interval_methods"]:
            lo, hi = np.quantile(paths, [0.125, 0.875], axis=0, method=method)
            for j, signal in enumerate(["price", "solar"]):
                rows.append(
                    {
                        "decision_index": t,
                        "origin": str(frame.timestamp.iloc[t]),
                        "variant": variant,
                        "signal": signal,
                        "interval_method": method,
                        "leads": h,
                        "coverage_75": float(
                            (
                                (actual[:, j] >= lo[:, j]) & (actual[:, j] <= hi[:, j])
                            ).mean()
                        ),
                        "width": float((hi[:, j] - lo[:, j]).mean()),
                        "crps": float(crps[:, j].mean()),
                        "normalized_crps": float(crps[:, j].mean() / scales[j]),
                        "point_mae": float(
                            np.abs(points[t - start, :h, j] - actual[:, j]).mean()
                        ),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(model.trace)


def main():
    OUT.mkdir(exist_ok=True)
    c = json.loads((ROOT / "configs/calibration.json").read_text())
    b = Battery(**c["battery"])
    source = [
        Path(__file__),
        ROOT / "configs/calibration.json",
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
            raise ValueError("Changed core experiment; preserve run before replacing")
    else:
        (OUT / "run_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    train = c["train_days"] * 288
    cal = train + c["calibration_days"] * 288
    val = cal + c["validation_days"] * 288
    if (OUT / "selected.json").exists():
        selected = json.loads((OUT / "selected.json").read_text())
    else:
        frame = load(c["selection_window"])
        scores = []
        records = []
        for variant in c["calibration_candidates"]:
            diagnostics, trace = forecast_scores(frame, c, variant, cal, val)
            part = diagnostics[
                diagnostics.interval_method == c["primary_interval_method"]
            ]
            score = float(np.average(part.normalized_crps, weights=part.leads))
            scores.append({"variant": variant, "normalized_empirical_crps": score})
            records.append(diagnostics)
            trace.to_csv(OUT / ("validation_" + variant + "_maturity.csv"), index=False)
            print("VALIDATION forecast", variant, score, flush=True)
        pd.concat(records, ignore_index=True).to_csv(
            OUT / "validation_forecast_scores.csv", index=False
        )
        pd.DataFrame(scores).to_csv(
            OUT / "validation_calibration_selection.csv", index=False
        )
        rules = []
        mark = float(frame.RRP.iloc[:cal].median())
        for low in c["rule_low_quantiles"]:
            for high in c["rule_high_quantiles"]:
                _, _, metrics, _ = simulate_risk(
                    frame,
                    cal,
                    val,
                    b,
                    fit_model(frame, c, "fixed"),
                    "rule_tuned",
                    mark,
                    quantiles=(low, high),
                    record_diagnostics=False,
                )
                metrics["utility"] = validation_utility(
                    metrics, c["validation_daily_risk_weight"]
                )
                rules.append(metrics)
        pd.DataFrame(rules).to_csv(OUT / "validation_rule_selection.csv", index=False)
        best_rule = max(rules, key=lambda r: r["utility"])
        best = min(scores, key=lambda r: r["normalized_empirical_crps"])
        selected = {
            "calibration_variant": best["variant"],
            "normalized_empirical_crps": best["normalized_empirical_crps"],
            "low_quantile": best_rule["low_quantile"],
            "high_quantile": best_rule["high_quantile"],
            "risk_weight": c["risk_weight"],
            "selection_window": c["selection_window"],
            "forecast_selection_uses_revenue": False,
        }
        (OUT / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
        print("FROZEN SELECTION", selected, flush=True)
    all_metrics = []
    all_daily = []
    all_forecasts = []
    for window in c["windows"]:
        name = window["name"]
        frame = load(name)
        end = val + window["test_days"] * 288
        if len(frame) != end:
            raise ValueError("Unexpected interval count")
        target = OUT / name
        target.mkdir(exist_ok=True)
        mark = float(frame.RRP.iloc[:val].median())
        cases = [
            ("rule", "fixed", "rule_tuned"),
            ("point", "fixed", "point"),
            ("fixed", "fixed", "scenario_risk"),
            ("rolling", "rolling", "scenario_risk"),
            ("ecc", "ecc", "scenario_risk"),
            ("oracle", "fixed", "oracle"),
        ]
        for label, variant, kind in cases:
            completion = target / (label + "_metrics.json")
            daily_path = target / (label + "_daily.csv")
            if completion.exists():
                metrics = json.loads(completion.read_text())
                daily = pd.read_csv(daily_path)
            else:
                model = fit_model(frame, c, variant)
                tr, daily, metrics, _ = simulate_risk(
                    frame,
                    val,
                    end,
                    b,
                    model,
                    kind,
                    mark,
                    c["risk_weight"],
                    (selected["low_quantile"], selected["high_quantile"]),
                    c["cvar_alpha"],
                    record_diagnostics=False,
                    progress=lambda i, n: print(name, label, i, n, flush=True),
                )
                metrics.update(
                    {
                        "kind": label,
                        "base_kind": kind,
                        "variant": variant,
                        "window": name,
                        "role": window["role"],
                        "test_days": window["test_days"],
                        "test_start": str(frame.timestamp.iloc[val]),
                        "test_end": str(frame.timestamp.iloc[end - 1]),
                    }
                )
                tr.to_csv(target / (label + "_trajectory.csv"), index=False)
                daily.to_csv(daily_path, index=False)
                if len(model.trace):
                    pd.DataFrame(model.trace).to_csv(
                        target / (label + "_maturity.csv"), index=False
                    )
                completion.write_text(json.dumps(metrics, indent=2) + "\n")
            daily["window"] = name
            daily["method"] = label
            all_metrics.append(metrics)
            all_daily.append(daily)
            pd.DataFrame(all_metrics).to_csv(OUT / "metrics.csv", index=False)
            pd.concat(all_daily, ignore_index=True).to_csv(
                OUT / "daily_values.csv", index=False
            )
            print(
                name,
                "TEST COMPLETE",
                label,
                round(metrics["net_value_aud"], 2),
                flush=True,
            )
        for variant in c["calibration_candidates"]:
            path = target / ("forecasts_" + variant + ".csv")
            if path.exists():
                diagnostics = pd.read_csv(path)
            else:
                diagnostics, trace = forecast_scores(frame, c, variant, val, end)
                diagnostics.to_csv(path, index=False)
                trace.to_csv(
                    target / ("forecast_" + variant + "_maturity.csv"), index=False
                )
            all_forecasts.append(diagnostics.assign(window=name))
    metrics = pd.DataFrame(all_metrics)
    for name in metrics.window.unique():
        mask = metrics.window == name
        oracle = metrics.loc[mask & (metrics.kind == "oracle"), "net_value_aud"].iloc[0]
        metrics.loc[mask, "regret_aud"] = oracle - metrics.loc[mask, "net_value_aud"]
    if (metrics.regret_aud < -0.05).any():
        raise AssertionError("Hindsight value exceeded")
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(all_forecasts, ignore_index=True).to_csv(
        OUT / "forecast_scores.csv", index=False
    )
    (OUT / "COMPLETE.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "test_days": sum(w["test_days"] for w in c["windows"]),
                "controller_runs": len(metrics),
                "selected": selected,
            },
            indent=2,
        )
        + "\n"
    )
    print("Calibration and stress study complete", flush=True)


if __name__ == "__main__":
    main()
