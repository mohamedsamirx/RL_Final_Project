"""Execute the locked controller study without fitting selectors on its outcomes."""

from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import scipy
import sklearn
from run_fcas import simulate, load
import solar_bidding.fcas as physics
from solar_bidding.fcas_learning import JointForecaster, JointEnsemble

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/confirmatory"


@contextmanager
def solver_telemetry():
    """Observe untouched solver results; restore the original callable on failure."""
    rows = []
    original = physics.milp

    def number(result, name):
        value = getattr(result, name, None)
        return float(value) if value is not None else float("nan")

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        rows.append(
            dict(
                primal_objective_aud=number(result, "fun"),
                dual_bound_aud=number(result, "mip_dual_bound"),
                absolute_gap_aud=abs(
                    number(result, "fun") - number(result, "mip_dual_bound")
                ),
                relative_gap=number(result, "mip_gap"),
                success=bool(result.success),
                status=int(result.status),
            )
        )
        return result

    physics.milp = capture
    try:
        yield rows
    finally:
        physics.milp = original


def model_for(frame, c, method):
    if method == "rule":
        return None
    if method == "B_scenario":
        return JointEnsemble(frame, c, c["fixed_selection"]["scenario_variant"])
    return JointForecaster(
        frame,
        c,
        alpha=c["fixed_selection"]["ridge_alpha"]
        if method == "D_value_ridge"
        else None,
    )


def main():
    OUT.mkdir(exist_ok=True)
    config_path = ROOT / "configs/confirmatory_execution.json"
    c = json.loads(config_path.read_text())
    lock_path = ROOT / "configs/confirmatory_lock.json"
    lock = json.loads(lock_path.read_text())
    assert (
        hashlib.sha256(lock_path.read_bytes()).hexdigest()
        == c["confirmatory_lock_sha256"]
    )
    assert c["windows"] == lock["windows"]
    assert c["fixed_selection"]["spo_checkpoint"] == "init", (
        "A trained checkpoint needs a separately specified local training branch; never silently substitute init"
    )
    for name in ["v3_reproducibility", "fcas_ablation", "spo_optimization"]:
        assert (
            json.loads((ROOT / "reports" / name / "verification.json").read_text())[
                "status"
            ]
            == "passed"
        )
    source = [
        Path(__file__),
        config_path,
        lock_path,
        ROOT / "configs/fcas.json",
        ROOT / "scripts/run_fcas.py",
        ROOT / "scripts/download_confirmatory.py",
        ROOT / "scripts/download_fcas.py",
        ROOT / "scripts/download_data.py",
        ROOT / "reports/fcas/selected.json",
        ROOT / "reports/spo_optimization/selection.json",
        *sorted((ROOT / "src/solar_bidding").glob("*.py")),
    ]
    source += [ROOT / "data/expanded" / w["name"] / "market.csv" for w in c["windows"]]
    spec = dict(
        config=c,
        fingerprints={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source
        },
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            scikit_learn=sklearn.__version__,
        ),
        selection_recomputed=False,
        activation_historical=False,
        capacity_assumed_enabled=True,
    )
    path = OUT / "run_spec.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec, (
            "Source, data or environment drift; archive run before replacing"
        )
    else:
        path.write_text(json.dumps(spec, indent=2) + "\n")
    actual = []
    logical = []
    pairs = []
    for w in c["windows"]:
        frame = load(w)
        folder = OUT / w["name"]
        folder.mkdir(exist_ok=True)
        start = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
        end = start + w["test_days"] * 288
        assert (
            str(frame.timestamp.iloc[start]) == w["test_start"]
            and str(frame.timestamp.iloc[end - 1]) == w["test_end"]
        )
        base = JointForecaster(frame, c)
        weights = {"A_initial": base.initial_weights}
        for seed in c["fixed_selection"]["spo_seeds"]:
            candidate = JointForecaster(frame, dict(c, seed=seed))
            np.testing.assert_array_equal(
                candidate.initial_weights, base.initial_weights
            )
            weights[f"C_seed_{seed}"] = candidate.initial_weights
        weights["D_selected"] = JointForecaster(
            frame, c, alpha=c["fixed_selection"]["ridge_alpha"]
        ).weights
        np.savez_compressed(folder / "local_model_weights.npz", **weights)
        (folder / "local_fit_metadata.json").write_text(
            json.dumps(
                dict(
                    train_end=c["train_days"] * 288,
                    last_training_target=c["train_days"] * 288 - 1,
                    calibration_end=(c["train_days"] + c["calibration_days"]) * 288,
                    selected_spo_checkpoint="init",
                    spo_gradient_updates=0,
                    seed_initializations_verified_equal=c["fixed_selection"][
                        "spo_seeds"
                    ],
                    test_selection_performed=False,
                ),
                indent=2,
            )
            + "\n"
        )
        cases = {}
        for method in ["rule", "A_point", "B_scenario", "D_value_ridge"]:
            for mode, activation in [
                ("off", "none"),
                ("on", "none"),
                ("on", "synthetic_stress"),
            ]:
                key = f"{method}_{mode}_{activation}"
                metrics_path = folder / f"{key}_metrics.json"
                if metrics_path.exists():
                    m = json.loads(metrics_path.read_text())
                else:
                    cfg = dict(
                        c,
                        reserve_limit_mw=0.0
                        if mode == "off"
                        else c["reserve_limit_mw"],
                    )
                    model = model_for(frame, c, method)
                    with solver_telemetry() as diagnostics:
                        tr, daily, m = simulate(
                            frame,
                            cfg,
                            model,
                            start,
                            end,
                            method,
                            activation,
                            progress=True,
                        )
                    assert len(diagnostics) == (0 if method == "rule" else len(tr))
                    tr.to_csv(folder / f"{key}_trajectory.csv", index=False)
                    daily.to_csv(folder / f"{key}_daily.csv", index=False)
                    if diagnostics:
                        diagnostic = pd.DataFrame(diagnostics)
                        diagnostic.insert(0, "timestamp", tr.timestamp)
                        diagnostic.insert(0, "decision_index", np.arange(start, end))
                        diagnostic.to_csv(folder / f"{key}_solver.csv", index=False)
                    if model is not None and model.trace:
                        pd.DataFrame(model.trace).to_csv(
                            folder / f"{key}_maturity.csv", index=False
                        )
                    m.update(
                        window=w["name"],
                        reserve_mode=mode,
                        canonical_case=key,
                        case_kind="actually executed",
                        controller_test_dates_prelocked=True,
                    )
                    metrics_path.write_text(json.dumps(m, indent=2) + "\n")
                cases[key] = m
                actual.append(m)
                print(
                    "COMPLETE", w["name"], key, round(m["net_value_aud"], 2), flush=True
                )
                pd.DataFrame(actual).to_csv(OUT / "metrics.csv", index=False)
        for method, seed, canonical in [
            ("rule", None, "rule"),
            ("A_point", None, "A_point"),
            ("B_scenario", None, "B_scenario"),
            ("D_value_ridge", None, "D_value_ridge"),
        ] + [
            ("C_joint_spo", seed, "A_point")
            for seed in c["fixed_selection"]["spo_seeds"]
        ]:
            for activation in c["activation_cases"]:
                off = cases[f"{canonical}_off_none"]
                on = cases[f"{canonical}_on_{activation}"]
                pairs.append(
                    dict(
                        window=w["name"],
                        method=method,
                        seed=seed,
                        activation_case=activation,
                        off_value_aud=off["net_value_aud"],
                        on_value_aud=on["net_value_aud"],
                        incremental_fcas_value_aud=on["net_value_aud"]
                        - off["net_value_aud"],
                        off_canonical=off["canonical_case"],
                        on_canonical=on["canonical_case"],
                    )
                )
                for mode, metric in [("off", off), ("on", on)]:
                    reason = []
                    if mode == "off" and activation != "none":
                        reason.append("r=0: activation has no physical/economic effect")
                    if method == "C_joint_spo":
                        reason.append(
                            "selected init is seed invariant and equals A; locally checked"
                        )
                    logical.append(
                        dict(
                            window=w["name"],
                            method=method,
                            seed=seed,
                            reserve_mode=mode,
                            activation_case=activation,
                            canonical_case=metric["canonical_case"],
                            net_value_aud=metric["net_value_aud"],
                            equivalence_reason="; ".join(reason),
                        )
                    )
        pd.DataFrame(logical).to_csv(OUT / "logical_metrics.csv", index=False)
        pd.DataFrame(pairs).to_csv(OUT / "matched_comparison.csv", index=False)
    (OUT / "COMPLETE.json").write_text(
        json.dumps(
            dict(
                status="complete",
                actual_controller_runs=len(actual),
                actual_controller_intervals=sum(m["days"] * 288 for m in actual),
                logical_cells=len(logical),
                matched_method_seed_activation_pairs=len(pairs),
                selected_checkpoint="init",
                seeds_evaluated_via_proved_equivalence=c["fixed_selection"][
                    "spo_seeds"
                ],
                selection_recomputed=False,
            ),
            indent=2,
        )
        + "\n"
    )
    print("LOCKED CONFIRMATORY EXECUTION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
