"""Frozen equal-budget factorial of output coordinates and clipping gradients."""
from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import scipy
from run_fcas import load, simulate
from run_confirmatory import solver_telemetry
from spo_intervention_core import CoordinateAdam, physical_gradient
from solar_bidding.model import Battery
from solar_bidding.fcas import solve_joint, joint_spo_gradient
from solar_bidding.fcas_learning import JointForecaster

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spo_intervention"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(frame, c):
    path = OUT / "training_arrays.npz"
    model = JointForecaster(frame, c)
    with np.load(ROOT / "reports/spo_optimization/seed_42/checkpoints.npz") as original:
        np.testing.assert_array_equal(model.initial_weights, original["init"])
    if path.exists():
        with np.load(path) as saved:
            return {key: saved[key] for key in saved.files}
    end, h = c["train_days"] * 288, c["horizon"]
    origins = np.arange(288, end - h + 1, c["training_origin_stride"])
    x = model.design(frame, origins)
    solar = model.raw_cube(frame, origins)[:, :, 2]
    truth = frame[["RRP", "RAISE6SECRRP"]].to_numpy()[origins[:, None] + np.arange(h)]
    scale = np.maximum(frame[["RRP", "RAISE6SECRRP"]].std().to_numpy(), 1e-6)
    terminal = float(frame.RRP.median())
    energies = np.array(c["training_energy_contexts_mwh"])
    teachers = np.zeros((len(origins), len(energies), h, 6))
    with solver_telemetry() as telemetry:
        for i in range(len(origins)):
            for j, energy in enumerate(energies):
                teachers[i, j] = solve_joint(Battery(**c["battery"]), energy,
                    np.column_stack([truth[i], solar[i]])[None], terminal, c["reserve_limit_mw"]).controls
    assert len(origins) == 52 and len(telemetry) == 156
    pd.DataFrame(telemetry).to_csv(OUT / "teacher_solver.csv", index=False)
    result = dict(origins=origins, x=x, solar=solar, truth=truth, scale=scale,
                  initial=model.initial_weights, teachers=teachers, energies=energies, terminal=np.array(terminal))
    np.savez_compressed(path, **result)
    return result


def train(arrays, c, p, coordinate, rule, rate, seed, folder):
    if (folder / "model.npz").exists():
        return
    scale = arrays["scale"] if coordinate == "training_scaled" else np.ones(2)
    opt = CoordinateAdam(arrays["initial"], scale)
    rng = np.random.default_rng(seed)
    lower, upper = np.array([c["price_floor"], 0.]), c["price_cap"]
    rows, oracle_directions, epoch_weights = [], [], []
    with solver_telemetry() as telemetry:
        for epoch in range(1, p["epochs"] + 1):
            for i in rng.permutation(len(arrays["origins"])):
                j = (i + epoch - 1) % len(arrays["energies"])
                energy = float(arrays["energies"][j])
                weights = opt.weights
                raw = np.einsum("f,fhc->hc", arrays["x"][i], weights)
                predicted = np.clip(raw, lower, upper)
                loss, direction, _ = joint_spo_gradient(predicted, arrays["truth"][i], arrays["solar"][i],
                    Battery(**c["battery"]), energy, float(arrays["terminal"]), c["reserve_limit_mw"], arrays["teachers"][i, j])
                gradient, mask = physical_gradient(arrays["x"][i], raw, direction, weights, arrays["initial"],
                    rule, lower, upper, c["anchor_gradient_weight"])
                norm, coordinate_norm, update = opt.update(gradient, rate, c["gradient_clip_norm"])
                assert np.isfinite(opt.weights).all()
                rows.append(dict(epoch=epoch, step=opt.step, origin_index=int(i), origin=int(arrays["origins"][i]),
                    last_target_index=int(arrays["origins"][i] + c["horizon"] - 1), energy_context_mwh=energy,
                    spo_plus_loss_aud=loss, physical_gradient_norm_before_clip=norm, coordinate_gradient_norm=coordinate_norm,
                    energy_gradient_norm_before_mask=float(np.linalg.norm(direction[:, 0])),
                    reserve_gradient_norm_before_mask=float(np.linalg.norm(direction[:, 1])),
                    reserve_clipped_fraction=float((~mask[:, 1]).mean()), energy_clipped_fraction=float((~mask[:, 0]).mean()),
                    reserve_nonzero_direction_masked_fraction=float(((direction[:, 1] != 0) & ~mask[:, 1]).mean()) if rule == "exact_clip" else 0.,
                    energy_physical_update_norm=float(np.linalg.norm(update[:, :, 0])),
                    reserve_physical_update_norm=float(np.linalg.norm(update[:, :, 1])),
                    physical_weight_displacement_norm=float(np.linalg.norm(opt.weights - arrays["initial"]))))
                oracle_directions.append(direction)
            epoch_weights.append(opt.weights.copy())
            print("TRAIN", folder.name, epoch, np.mean([r["spo_plus_loss_aud"] for r in rows if r["epoch"] == epoch]), flush=True)
    assert len(telemetry) == len(rows) == 156
    pd.DataFrame(rows).to_csv(folder / "training_log.csv", index=False)
    pd.DataFrame(telemetry).to_csv(folder / "training_solver.csv", index=False)
    np.savez_compressed(folder / "model.npz", weights=opt.weights, delta=opt.delta, m=opt.m, v=opt.v,
                        scale=scale, initial=arrays["initial"], epoch_weights=np.stack(epoch_weights),
                        oracle_directions=np.stack(oracle_directions))
    write_json(folder / "fit_metadata.json", dict(coordinate=coordinate, gradient_rule=rule, learning_rate=rate,
        seed=seed, epochs=p["epochs"], updates=opt.step, adversary_calls=len(telemetry),
        teacher_queries_shared=156, max_training_target=int(max(r["last_target_index"] for r in rows)),
        train_rows_available=c["train_days"] * 288,
        gradient_rule_is_exact=rule == "exact_clip", validation_used_for_updates=False, test_rows_available=False))


def main():
    OUT.mkdir(exist_ok=True)
    p = json.loads((ROOT / "configs/spo_intervention.json").read_text())
    c = json.loads((ROOT / p["base_config"]).read_text())
    w = next(w for w in c["windows"] if w["name"] == p["window"])
    train_end = c["train_days"] * 288
    start = (c["train_days"] + c["calibration_days"]) * 288
    end = start + c["validation_days"] * 288
    frame = load(w).iloc[:end].copy()
    training_frame = frame.iloc[:train_end].copy()
    sources = [Path(__file__), ROOT / "scripts/spo_intervention_core.py", ROOT / "scripts/run_fcas.py",
               ROOT / "scripts/run_confirmatory.py", ROOT / "configs/spo_intervention.json", ROOT / p["base_config"],
               ROOT / "docs/spo_intervention_protocol.md", ROOT / "reports/spo_optimization/seed_42/checkpoints.npz",
               ROOT / "data/expanded" / w["name"] / "market.csv", *sorted((ROOT / "src/solar_bidding").glob("*.py"))]
    spec = dict(protocol=p, config=c, source_hashes={str(s.relative_to(ROOT)): digest(s) for s in sources},
                environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
                train_end_exclusive=train_end, validation_start=start, validation_end_exclusive=end, test_evaluations=0)
    path = OUT / "run_spec.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec, "Source/data/environment drift; preserve output before replacing"
    else:
        write_json(path, spec)
        write_json(OUT / "execution_lock.json", dict(frozen_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), spec_sha256=digest(path)))
    arrays = prepare(training_frame, c)
    jobs = []
    for coordinate in p["coordinate_modes"]:
        for rule in p["gradient_rules"]:
            for rate in p["learning_rates"]:
                candidate = f"{coordinate}__{rule}__lr{rate:g}"
                for seed in p["seeds"]:
                    folder = OUT / f"{candidate}__seed{seed}"
                    folder.mkdir(exist_ok=True)
                    train(arrays, c, p, coordinate, rule, rate, seed, folder)
                    jobs.append((candidate, seed, folder))
                    write_json(OUT / "progress.json", dict(stage="training", complete=len(jobs), total=24, latest=folder.name))
    cases, selectors = [], []
    validation_jobs = [("init", None, OUT / "init")] + jobs
    for index, (candidate, seed, folder) in enumerate(validation_jobs):
        folder.mkdir(exist_ok=True)
        if candidate == "init":
            weights = arrays["initial"]
        else:
            with np.load(folder / "model.npz") as stored:
                weights = stored["weights"]
        values = []
        for case in p["activation_cases"]:
            metric_path = folder / f"{case}_metrics.json"
            if metric_path.exists():
                metrics = json.loads(metric_path.read_text())
            else:
                model = JointForecaster(frame, c, weights)
                np.testing.assert_array_equal(model.initial_weights, arrays["initial"])
                with solver_telemetry() as telemetry:
                    tr, daily, metrics = simulate(frame, c, model, start, end, "C_joint_spo", case, progress=True)
                tr.to_csv(folder / f"{case}_trajectory.csv", index=False)
                daily.to_csv(folder / f"{case}_daily.csv", index=False)
                pd.DataFrame(telemetry).to_csv(folder / f"{case}_solver.csv", index=False)
                metrics.update(candidate=candidate, seed=seed, test_evaluations=0)
                write_json(metric_path, metrics)
            values.append(metrics["net_value_aud"])
            cases.append(metrics)
        if candidate == "init":
            for alias_seed in p["seeds"]:
                selectors.append(dict(candidate="init", seed=alias_seed, mean_validation_value_aud=float(np.mean(values)),
                                      actual_run="canonical init, reused", test_evaluations=0))
        else:
            selectors.append(dict(candidate=candidate, seed=seed, mean_validation_value_aud=float(np.mean(values)),
                                  actual_run=folder.name, test_evaluations=0))
        pd.DataFrame(cases).to_csv(OUT / "validation_metrics.csv", index=False)
        pd.DataFrame(selectors).to_csv(OUT / "validation_results.csv", index=False)
        write_json(OUT / "progress.json", dict(stage="validation", complete=(index+1)*2, total=50, latest=folder.name))
    summary = pd.DataFrame(selectors).groupby("candidate").mean_validation_value_aud.agg(["median", "min", "max", "mean", "std"])
    summary.to_csv(OUT / "selection_summary.csv")
    best = float(summary["median"].max())
    ties = sorted(summary.index[np.isclose(summary["median"], best, atol=1e-8, rtol=0)].tolist())
    chosen = "init" if "init" in ties else ties[0]
    write_json(OUT / "selection.json", dict(status="complete", selected_candidate=chosen, criterion=p["selection"],
        median_validation_value_aud=float(summary.loc[chosen, "median"]), initialization_value_aud=float(summary.loc["init", "median"]),
        test_evaluations=0, selected_seed=None, validation_reused=True, independent_generalization=False))
    write_json(OUT / "COMPLETE.json", dict(status="complete", fits=24, validation_runs=50, intervals=100800,
                                          adversary_calls=3744, teacher_calls=156))


if __name__ == "__main__":
    main()
