"""Calendar-month extension with the already-frozen January planner settings."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy
import sklearn
from run_expanded import choose_alpha, load_window
from solar_bidding.experiments import daily_values, ridge_cube, simulate
from solar_bidding.forecast import DirectRidge
from solar_bidding.model import Battery

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/full_months"


def main():
    OUT.mkdir(exist_ok=True)
    config = json.loads((ROOT / "configs/full_months.json").read_text())
    selected = json.loads((ROOT / config["frozen_controller_selection"]).read_text())
    b = Battery(**config["battery"])
    paths = [
        Path(__file__),
        ROOT / "scripts/run_expanded.py",
        ROOT / "configs/full_months.json",
        ROOT / config["frozen_controller_selection"],
        *sorted((ROOT / "src/solar_bidding").glob("*.py")),
    ]
    spec = {
        "config": config,
        "selected": selected,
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
            raise ValueError(
                "Changed experiment source: preserve existing results first"
            )
    else:
        (OUT / "run_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    train = config["train_days"] * 288
    val = train + config["validation_days"] * 288
    all_metrics = []
    all_daily = []
    for window in config["windows"]:
        name = window["name"]
        frame = load_window(name)
        end = val + window["test_days"] * 288
        if len(frame) != end:
            raise ValueError("Wrong interval count")
        target = OUT / name
        target.mkdir(exist_ok=True)
        common = float(frame.RRP.iloc[:val].median())
        thresholds = np.quantile(frame.RRP.iloc[:val], [0.25, 0.75])
        cubes = {}
        tuning = []
        for horizon in sorted({24, selected["horizon"]}):
            alpha, scores = choose_alpha(
                frame, train, val, horizon, config["alpha_grid"]
            )
            cubes[horizon] = ridge_cube(
                DirectRidge(horizon, alpha).fit(frame, val), frame, val, end
            )
            tuning.append(
                {"horizon": horizon, "alpha": alpha, "validation_scores": scores}
            )
        (target / "forecast_tuning.json").write_text(
            json.dumps(tuning, indent=2) + "\n"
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
            path = target / (label + "_trajectory.csv")
            if completion.exists():
                metrics = json.loads(completion.read_text())
                trajectory = pd.read_csv(path)
            else:
                trajectory, metrics = simulate(
                    frame,
                    val,
                    end,
                    b,
                    horizon,
                    common,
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
                        "test_days": window["test_days"],
                    }
                )
                trajectory.to_csv(path, index=False)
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
            all_metrics.append(metrics)
            for day in daily_values(trajectory, b.initial_mwh, common):
                day.update({"window": name, "method": label})
                all_daily.append(day)
            pd.DataFrame(all_metrics).to_csv(OUT / "metrics.csv", index=False)
            pd.DataFrame(all_daily).to_csv(OUT / "daily_values.csv", index=False)
            print(name, "TEST", label, round(metrics["net_value_aud"], 2), flush=True)
    metrics = pd.DataFrame(all_metrics)
    for name in metrics.window.unique():
        mask = metrics.window == name
        oracle = metrics.loc[mask & (metrics.method == "oracle"), "net_value_aud"].iloc[
            0
        ]
        metrics.loc[mask, "regret_aud"] = oracle - metrics.loc[mask, "net_value_aud"]
    if (metrics.regret_aud < -0.05).any():
        raise AssertionError("Hindsight bound exceeded")
    metrics.to_csv(OUT / "metrics.csv", index=False)
    (OUT / "COMPLETE.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "windows": 2,
                "test_days": sum(w["test_days"] for w in config["windows"]),
                "controller_runs": len(metrics),
                "selection": "Frozen from prior January validation",
            },
            indent=2,
        )
        + "\n"
    )
    print("Full-month extension complete", flush=True)


if __name__ == "__main__":
    main()
