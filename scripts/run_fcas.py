"""Frozen conditional FCAS comparison; publication-quality claims remain gated."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from solar_bidding.model import Battery
from solar_bidding.fcas import execute_joint, solve_joint
from solar_bidding.fcas_learning import JointForecaster, JointEnsemble, train_joint_spo
from solar_bidding.calibration import ensemble_crps
from solar_bidding.scenario import empirical_cvar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/fcas"


def activation_trace(frame, case):
    if case == "none":
        return np.zeros(len(frame))
    if case != "synthetic_stress":
        raise ValueError("Unknown activation case")
    stamps = pd.DatetimeIndex(frame.timestamp)
    minutes = stamps.hour * 60 + stamps.minute
    fraction = np.zeros(len(frame))
    fraction[np.isin(minutes, [720, 725, 730])] = 1
    fraction[minutes == 1080] = 57 / 300
    return fraction


def simulate(frame, c, model, start, end, method, case, progress=False):
    b = Battery(**c["battery"])
    energy = b.initial_mwh
    terminal = float(frame.RRP.iloc[: c["train_days"] * 288].median())
    activations = activation_trace(frame, case)
    points = None if method == "rule" else model.point_cube(frame, start, end)
    low, high = frame.RRP.iloc[: c["train_days"] * 288].quantile(c["rule_quantiles"])
    rows = []
    for t in range(start, end):
        h = min(c["horizon"], end - t)
        seconds = gap = 0.0
        if method == "rule":
            previous = frame.RRP.iloc[t - 1]
            charge = (
                min(b.power_mw, (b.capacity_mwh - energy) / (b.eta_charge / 12))
                if previous <= low
                else 0.0
            )
            discharge = (
                min(b.power_mw, energy * b.eta_discharge * 12)
                if previous >= high and not charge
                else 0.0
            )
            remaining = (
                energy + b.eta_charge * charge / 12 - discharge / (12 * b.eta_discharge)
            )
            reserve = (
                min(
                    c["reserve_limit_mw"],
                    b.power_mw - discharge,
                    remaining * b.eta_discharge * 12,
                )
                if not charge
                else 0.0
            )
            control = np.array(
                [charge, discharge, 0.0, remaining, float(charge > 0), reserve]
            )
        else:
            paths = model.paths(points[t - start], t, frame.timestamp.iloc[t], h)
            risk = c["risk_weight"] if method == "B_scenario" else 0.0
            limit = 0.0 if method == "energy_only" else c["reserve_limit_mw"]
            plan = solve_joint(b, energy, paths, terminal, limit, risk, c["cvar_alpha"])
            control = plan.controls[0]
            seconds = plan.seconds
            gap = plan.mip_gap
        row = execute_joint(
            b,
            energy,
            control,
            float(frame.RRP.iloc[t]),
            float(frame.RAISE6SECRRP.iloc[t]),
            float(frame.solar_mw.iloc[t]),
            float(activations[t]),
        )
        energy = row["energy_mwh"]
        row.update(
            timestamp=str(frame.timestamp.iloc[t]), solve_seconds=seconds, mip_gap=gap
        )
        rows.append(row)
        if progress and (t - start + 1) % 288 == 0:
            print(method, case, t - start + 1, end - start, flush=True)
    tr = pd.DataFrame(rows)
    daily = []
    for offset in range(0, len(tr), 288):
        block = tr.iloc[offset : offset + 288]
        if len(block) != 288:
            raise ValueError("Partial day")
        cash = float(block.reward_aud.sum())
        net = cash + terminal * (
            block.energy_mwh.iloc[-1] - block.energy_before_mwh.iloc[0]
        )
        passive = float(
            (block.price * np.minimum(block.solar_mw, b.connection_mw) / 12).sum()
        )
        daily.append(
            dict(
                day_index=offset // 288,
                start=block.timestamp.iloc[0],
                cash_aud=cash,
                net_value_aud=net,
                passive_solar_aud=passive,
                incremental_value_aud=net - passive,
                start_energy_mwh=float(block.energy_before_mwh.iloc[0]),
                end_energy_mwh=float(block.energy_mwh.iloc[-1]),
            )
        )
    daily = pd.DataFrame(daily)
    metrics = dict(
        method=method,
        activation_case=case,
        days=len(tr) // 288,
        net_value_aud=float(daily.net_value_aud.sum()),
        cash_aud=float(tr.reward_aud.sum()),
        incremental_value_aud=float(daily.incremental_value_aud.sum()),
        passive_solar_aud=float(daily.passive_solar_aud.sum()),
        capacity_cash_aud=float(tr.capacity_cash_aud.sum()),
        activation_energy_cash_aud=float(tr.activation_energy_cash_aud.sum()),
        base_energy_cash_aud=float(tr.base_energy_cash_aud.sum()),
        degradation_aud=float(tr.degradation_aud.sum()),
        activation_energy_mwh=float(tr.activation_energy_mwh.sum()),
        enabled_capacity_mw_h=float(tr.enabled_reserve_mw.sum() / 12),
        final_energy_mwh=energy,
        terminal_aud_mwh=terminal,
        worst_daily_incremental_aud=float(daily.incremental_value_aud.min()),
        daily_cvar_loss_75_aud=empirical_cvar(
            -daily.incremental_value_aud, c["cvar_alpha"]
        ),
        mean_solve_ms=float(tr.solve_seconds.mean() * 1000),
        max_mip_gap=float(tr.mip_gap.max()),
        unserved_reserve_mwh=0.0,
        conditional_enablement=True,
        activation_historical=False,
    )
    return tr, daily, metrics


def load(w):
    frame = pd.read_csv(ROOT / "data/expanded" / w["name"] / "market.csv")
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    return frame


def training(frame, c, name):
    target = OUT / name
    target.mkdir(exist_ok=True)
    path = target / "joint_checkpoints.npz"
    if path.exists():
        with np.load(path) as saved:
            return {k: saved[k] for k in saved.files}
    checkpoints, logs, meta = train_joint_spo(
        frame,
        c,
        Battery(**c["battery"]),
        lambda lr, epoch, loss: print(
            name, "TRAIN", lr, epoch, round(loss, 2), flush=True
        ),
    )
    np.savez_compressed(path, **checkpoints)
    pd.DataFrame(logs).to_csv(target / "training_log.csv", index=False)
    (target / "training_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return checkpoints


def scores(frame, c, model, start, end):
    points = model.point_cube(frame, start, end)
    scale = np.maximum(
        frame[["RRP", "RAISE6SECRRP", "solar_mw"]]
        .iloc[: c["train_days"] * 288]
        .std()
        .to_numpy(),
        1e-6,
    )
    actual = frame[["RRP", "RAISE6SECRRP", "solar_mw"]].to_numpy()
    rows = []
    for t in range(start, end - c["horizon"] + 1, 12):
        paths = model.paths(points[t - start], t, frame.timestamp.iloc[t], c["horizon"])
        truth = actual[t : t + c["horizon"]]
        score = ensemble_crps(paths, truth).mean(axis=0)
        error = np.square(paths.mean(axis=0) - truth).mean(axis=0)
        for j, signal in enumerate(["energy_price", "reserve_price", "solar"]):
            rows.append(
                dict(
                    origin_index=t,
                    signal=signal,
                    crps=score[j],
                    normalized_crps=score[j] / scale[j],
                    ensemble_mse=error[j],
                )
            )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    config_path = ROOT / "configs/fcas.json"
    c = json.loads(config_path.read_text())
    sources = [
        Path(__file__),
        config_path,
        *sorted((ROOT / "src/solar_bidding").glob("*.py")),
    ]
    # Guard numerical sources, configuration AND exact processed input data.
    sources += [ROOT / "data/expanded" / w["name"] / "market.csv" for w in c["windows"]]
    spec = dict(
        config=c,
        fingerprints={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        python=sys.version,
        numpy=np.__version__,
        pandas=pd.__version__,
    )
    spec_path = OUT / "run_spec.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text())["fingerprints"] != spec["fingerprints"]:
            raise ValueError("Source/data drift: archive run before replacing")
    else:
        spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    start = (c["train_days"] + c["calibration_days"]) * 288
    end = start + c["validation_days"] * 288
    first = next(w for w in c["windows"] if w["name"] == c["selection_window"])
    frame = load(first)
    checkpoints = training(frame, c, first["name"])
    selected_path = OUT / "selected.json"
    if not selected_path.exists():
        value_rows = []
        for key, weights in checkpoints.items():
            cached = OUT / f"validation_spo_{key}.json"
            if cached.exists():
                row = json.loads(cached.read_text())
            else:
                model = JointForecaster(frame, c, weights)
                values = [
                    simulate(frame, c, model, start, end, "C_joint_spo", case)[2][
                        "net_value_aud"
                    ]
                    for case in c["activation_cases"]
                ]
                forecast = scores(frame, c, model, start, end)
                row = dict(
                    checkpoint=key,
                    mean_validation_value_aud=float(np.mean(values)),
                    price_mse_sum=float(
                        forecast[forecast.signal != "solar"]
                        .groupby("signal")
                        .ensemble_mse.mean()
                        .sum()
                    ),
                )
                cached.write_text(json.dumps(row, indent=2) + "\n")
            value_rows.append(row)
            print("VALIDATE SPO", row, flush=True)
        pd.DataFrame(value_rows).to_csv(OUT / "validation_spo.csv", index=False)
        ridge_rows = []
        for alpha in c["ridge_alpha_candidates"]:
            model = JointForecaster(frame, c, alpha=alpha)
            values = [
                simulate(frame, c, model, start, end, "D_value_ridge", case)[2][
                    "net_value_aud"
                ]
                for case in c["activation_cases"]
            ]
            row = dict(alpha=alpha, mean_validation_value_aud=float(np.mean(values)))
            ridge_rows.append(row)
            print("VALIDATE RIDGE", row, flush=True)
        pd.DataFrame(ridge_rows).to_csv(OUT / "validation_ridge.csv", index=False)
        scenario_rows = []
        for variant in c["calibration_candidates"]:
            model = JointEnsemble(frame, c, variant)
            forecast = scores(frame, c, model, start, end)
            forecast.to_csv(OUT / f"validation_{variant}_scores.csv", index=False)
            pd.DataFrame(model.trace).to_csv(
                OUT / f"validation_{variant}_maturity.csv", index=False
            )
            scenario_rows.append(
                dict(
                    variant=variant,
                    normalized_crps=float(forecast.normalized_crps.mean()),
                )
            )
        pd.DataFrame(scenario_rows).to_csv(OUT / "validation_scenario.csv", index=False)
        selected = dict(
            selection_window=first["name"],
            spo_checkpoint=max(
                value_rows, key=lambda r: r["mean_validation_value_aud"]
            )["checkpoint"],
            ridge_alpha=max(ridge_rows, key=lambda r: r["mean_validation_value_aud"])[
                "alpha"
            ],
            scenario_variant=min(scenario_rows, key=lambda r: r["normalized_crps"])[
                "variant"
            ],
            test_outcomes_used=False,
            activation_cases_for_value_selection=c["activation_cases"],
        )
        selected_path.write_text(json.dumps(selected, indent=2) + "\n")
        print("SELECTION FROZEN", selected, flush=True)
    selected = json.loads(selected_path.read_text())
    all_metrics = []
    all_daily = []
    for window in c["windows"]:
        name = window["name"]
        frame = load(window)
        checkpoints = training(frame, c, name)
        target = OUT / name
        test_start = end
        test_end = end + window["test_days"] * 288
        for method in [
            "energy_only",
            "rule",
            "A_point",
            "B_scenario",
            "C_joint_spo",
            "D_value_ridge",
        ]:
            for case in c["activation_cases"]:
                stem = f"{method}_{case}"
                metrics_path = target / f"{stem}_metrics.json"
                if metrics_path.exists():
                    metrics = json.loads(metrics_path.read_text())
                    daily = pd.read_csv(target / f"{stem}_daily.csv")
                else:
                    if method == "B_scenario":
                        model = JointEnsemble(frame, c, selected["scenario_variant"])
                    elif method == "C_joint_spo":
                        model = JointForecaster(
                            frame, c, checkpoints[selected["spo_checkpoint"]]
                        )
                    elif method == "D_value_ridge":
                        model = JointForecaster(frame, c, alpha=selected["ridge_alpha"])
                    else:
                        model = JointForecaster(frame, c)
                    tr, daily, metrics = simulate(
                        frame,
                        c,
                        model,
                        test_start,
                        test_end,
                        method,
                        case,
                        progress=True,
                    )
                    tr.to_csv(target / f"{stem}_trajectory.csv", index=False)
                    daily.to_csv(target / f"{stem}_daily.csv", index=False)
                    if model.trace:
                        pd.DataFrame(model.trace).to_csv(
                            target / f"{stem}_maturity.csv", index=False
                        )
                    metrics.update(
                        window=name,
                        role=window["role"],
                        test_start=str(frame.timestamp.iloc[test_start]),
                        test_end=str(frame.timestamp.iloc[test_end - 1]),
                    )
                    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
                all_metrics.append(metrics)
                daily = daily.assign(method=method, activation_case=case, window=name)
                all_daily.append(daily)
                print(
                    "TEST COMPLETE",
                    name,
                    stem,
                    round(metrics["net_value_aud"], 2),
                    flush=True,
                )
            pd.DataFrame(all_metrics).to_csv(OUT / "metrics.csv", index=False)
            pd.concat(all_daily, ignore_index=True).to_csv(
                OUT / "daily_values.csv", index=False
            )
        # Separate forecast score artifact, never used to reselect on test.
        for method in ["A_point", "B_scenario", "C_joint_spo", "D_value_ridge"]:
            path = target / f"{method}_forecast_scores.csv"
            if path.exists():
                continue
            if method == "B_scenario":
                model = JointEnsemble(frame, c, selected["scenario_variant"])
            elif method == "C_joint_spo":
                model = JointForecaster(
                    frame, c, checkpoints[selected["spo_checkpoint"]]
                )
            elif method == "D_value_ridge":
                model = JointForecaster(frame, c, alpha=selected["ridge_alpha"])
            else:
                model = JointForecaster(frame, c)
            scores(frame, c, model, test_start, test_end).to_csv(path, index=False)
    (OUT / "COMPLETE.json").write_text(
        json.dumps(
            dict(
                status="complete",
                controller_runs=len(all_metrics),
                test_days=sum(w["test_days"] for w in c["windows"]),
                activation_historical=False,
            ),
            indent=2,
        )
        + "\n"
    )
    print("FCAS EXPERIMENT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
