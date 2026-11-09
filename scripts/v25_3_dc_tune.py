"""Tune the V25.3 dual-calibrated price-contingent shield on Feb/Oct 2025.

The DC-PCIS update is a projected fixed-point/feedback rule:

    R_k <- R_k + eta * step * tanh((lambda_k + kappa*sigma_k - reference_k
                                    - gamma*(R_k - R0_k)) / scale)

with a one-sided scarcity override (never relax when the interval price is
above the spike threshold) and a trust region around the baseline ladder.
The full method uses the LP reserve-row dual as ``reference``; the price-only
ablation uses the current-price market opportunity; kappa=0 is the dual-only
ablation.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from v25_common import THRESHOLDS, evaluate_event, project_reserves, score
from v25_3_tune import SHIELD, V253_OUT


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    event_row, _, _ = evaluate_event(
        job["event"], job["controller"], collect_diagnostics=False
    )
    return dict(
        candidate=job["candidate"],
        event=job["event"],
        incremental_battery_aud=float(event_row["incremental_battery_aud"]),
        infeasible_intervals=int(event_row["infeasible_intervals"]),
    )


def _run(jobs: list[dict], workers: int) -> pd.DataFrame:
    if workers <= 1:
        return pd.DataFrame([_job(job) for job in jobs])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(_job, jobs)))


def _controller(
    *,
    name: str,
    baseline_ladder,
    critic_paths,
    mode: str,
    kappa: float,
    eta: float,
    cadence: int,
    step_cap: float,
    gamma: float = 10.0,
    max_delta: float = 3.0,
) -> dict:
    return dict(
        name=name,
        kind="dc_pcis",
        value="critic_ensemble",
        critic_paths=critic_paths,
        baseline_ladder=[[float(a), float(b)] for a, b in baseline_ladder],
        beta_cvar=0.05,
        dc_mode=mode,
        dc_value_mode="risk_only" if mode == "dual" else "mean",
        dc_kappa=float(kappa),
        dc_eta=float(eta),
        dc_cadence=int(cadence),
        dc_step_cap=float(step_cap),
        dc_scale=50.0,
        dc_gamma=float(gamma),
        dc_max_delta=float(max_delta),
    )


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for candidate, group in raw.groupby("candidate"):
        values = group.incremental_battery_aud.tolist()
        rows.append(
            dict(
                candidate=candidate,
                mean=float(np.mean(values)),
                minimum=float(np.min(values)),
                score=score(values),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    return pd.DataFrame(rows)


def main(workers: int = 4) -> None:
    tuning = json.loads((V253_OUT / "v25_3_tuning.json").read_text())
    # Keep a small positive floor at the highest threshold so its reserve row
    # exists and can be calibrated; a zero row is skipped by the LP diagnostics.
    raw_reserves = [
        max(0.25, float(reserve)) for _, reserve in tuning["continuous"]["ladder"]
    ]
    baseline_ladder = list(zip(THRESHOLDS, project_reserves(raw_reserves)))
    critic_paths = tuning["critic_paths"]
    events = list(SHIELD)

    configs = []
    for mode in ("dual", "price"):
        for kappa in (0.0, 2.0, 5.0, 10.0, 20.0, 50.0):
            for eta in (0.5, 1.0):
                for cadence in (12, 288):
                    name = f"{mode}_k{kappa}_e{eta}_c{cadence}_s0.5_g10_d3"
                    configs.append(
                        dict(
                            candidate=name,
                            mode=mode,
                            kappa=kappa,
                            eta=eta,
                            cadence=cadence,
                            step_cap=0.5,
                            gamma=10.0,
                            max_delta=3.0,
                        )
                    )
    jobs = [
        dict(
            candidate=config["candidate"],
            event=event,
            controller=_controller(
                name=config["candidate"],
                baseline_ladder=baseline_ladder,
                critic_paths=critic_paths,
                **{key: value for key, value in config.items() if key != "candidate"},
            ),
        )
        for config in configs
        for event in events
    ]
    raw = _run(jobs, workers)
    table = _summarize(raw)
    base_map = {config["candidate"]: config for config in configs}
    table["cadence"] = table.candidate.map(
        lambda name: int(base_map[name]["cadence"])
    )

    # Local refinement around the best full and dual-only configurations.
    # Headline selection is on the predeclared hourly operating cadence.  The
    # 24 h arm is a frequency ablation; under the power-unconstrained gate it
    # never activates, so including it in the headline argmax would select a
    # static no-op.
    dual_rows = table[
        table.candidate.str.startswith("dual_")
        & (table.cadence == 12)
    ]
    full_rows = dual_rows[~dual_rows.candidate.str.contains("_k0.0_")]
    best_full = full_rows.sort_values("score", ascending=False).iloc[0]
    base_config = next(
        config for config in configs if config["candidate"] == best_full.candidate
    )
    refine_configs = []
    for step_cap in (0.25, 0.75):
        for gamma in (5.0, 20.0):
            name = (
                f"refine_{base_config['mode']}_k{base_config['kappa']}_"
                f"e{base_config['eta']}_c{base_config['cadence']}_"
                f"s{step_cap}_g{gamma}_d3"
            )
            refine_configs.append(
                dict(
                    candidate=name,
                    mode=base_config["mode"],
                    kappa=base_config["kappa"],
                    eta=base_config["eta"],
                    cadence=base_config["cadence"],
                    step_cap=step_cap,
                    gamma=gamma,
                    max_delta=3.0,
                )
            )
    refine_jobs = [
        dict(
            candidate=config["candidate"],
            event=event,
            controller=_controller(
                name=config["candidate"],
                baseline_ladder=baseline_ladder,
                critic_paths=critic_paths,
                **{key: value for key, value in config.items() if key != "candidate"},
            ),
        )
        for config in refine_configs
        for event in events
    ]
    refine_raw = _run(refine_jobs, workers)
    table = pd.concat([table, _summarize(refine_raw)], ignore_index=True)
    config_map = {
        config["candidate"]: config for config in configs + refine_configs
    }
    table["cadence"] = table.candidate.map(
        lambda name: int(config_map[name]["cadence"]) if name in config_map else 0
    )
    table = table.sort_values("score", ascending=False).reset_index(drop=True)
    table.to_csv(V253_OUT / "v25_3_dc_tuning.csv", index=False)

    # Static ensemble shield for comparison.
    static_jobs = [
        dict(
            candidate="static_ensemble",
            event=event,
            controller=dict(
                name="static_ensemble",
                kind="lp",
                value="critic_ensemble",
                critic_paths=critic_paths,
                ladder=[[float(a), float(b)] for a, b in baseline_ladder],
                reserve_mwh=0.0,
                beta_cvar=0.05,
            ),
        )
        for event in events
    ]
    static_raw = _run(static_jobs, workers)
    static_summary = _summarize(static_raw).iloc[0].to_dict()

    def config_from_name(name: str) -> dict:
        match = table[table.candidate == name].iloc[0]
        config = dict(config_map[name])
        config["value_mode"] = (
            "risk_only" if config["mode"] == "dual" else "mean"
        )
        config.update(
            validation_score=float(match.score),
            validation_mean=float(match["mean"]),
            validation_min=float(match.minimum),
        )
        return config

    full_mask = (
        (
            table.candidate.str.startswith("dual_")
            | table.candidate.str.startswith("refine_dual_")
        )
        & ~table.candidate.str.contains("_k0.0_")
        & (table.cadence == 12)
    )
    dual_mask = (
        table.candidate.str.startswith("dual_")
        & table.candidate.str.contains("_k0.0_")
        & (table.cadence == 12)
    )
    price_mask = table.candidate.str.startswith("price_") & (table.cadence == 12)
    full_name = table[full_mask].iloc[0].candidate
    dual_name = table[dual_mask].iloc[0].candidate
    price_name = table[price_mask].iloc[0].candidate
    cadence_rows = []
    for cadence in (12, 288):
        group = table[table.cadence == cadence]
        if group.empty:
            continue
        cadence_rows.append(
            dict(
                cadence=cadence,
                n_configurations=int(len(group)),
                n_distinct_scores=int(group.score.round(6).nunique()),
                best_score=float(group.score.max()),
                best_candidate=str(group.sort_values("score", ascending=False).iloc[0].candidate),
                static_tie=bool(
                    np.isclose(
                        float(group.score.max()),
                        float(static_summary["score"]),
                        rtol=0.0,
                        atol=1e-6,
                    )
                ),
            )
        )
    payload = dict(
        baseline_ladder=[[float(a), float(b)] for a, b in baseline_ladder],
        critic_paths=critic_paths,
        operating_cadence=12,
        cadence_ablation=cadence_rows,
        static=dict(**static_summary),
        full=config_from_name(full_name),
        dual_only=config_from_name(dual_name),
        price_only=config_from_name(price_name),
        table=table.to_dict("records"),
    )
    (V253_OUT / "v25_3_dc_tuning.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({key: payload[key] for key in ("static", "full", "dual_only", "price_only")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
