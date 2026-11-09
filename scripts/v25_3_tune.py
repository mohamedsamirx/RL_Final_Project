"""V25.3 tuning with a severe pre-cutoff shield-validation block.

Train: Jan/Apr 2025.
Baseline validation: Jun/Jul 2025.
Shield validation: Feb/Oct 2025 (February contains >15,000 AUD/MWh spikes).
Test: the same post-cutoff panel as V25.2.

The learned shield is tuned for five critic seeds and for the ten-critic
ensemble.  The severe February block is never used in critic training or in
baseline hyperparameter selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import (
    TEST_EVENTS,
    THRESHOLDS,
    project_reserves,
    score,
    write_json,
)
from v25_tune import (
    _candidate_scores,
    _hand_controller,
    _run,
    _select_ladder,
    continuous_candidates,
    discrete_candidates,
)

V253_OUT = Path(__file__).resolve().parents[1] / "reports/v25_3"
TRAIN = ("jan_2025", "apr_2025")
BASELINE = ("jun_2025", "jul_2025")
SHIELD = ("feb_2025", "oct_2025")
SEEDS = [42, 43, 44, 45, 46]
ENSEMBLE_SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
CHECKPOINT_DIR = V253_OUT / "checkpoints"
N_TOP = 3
N_LEARNED = 8


def critic_path(seed: int) -> str:
    return str(CHECKPOINT_DIR / f"critic_seed_{seed}.pt")


def _candidate_ladder(candidate: dict) -> list[tuple[float, float]]:
    if "ladder" in candidate:
        return [tuple(item) for item in candidate["ladder"]]
    return [tuple(item) for item in json.loads(candidate["ladder_json"])]


def _ladder_payload(candidate: dict) -> list[list[float]]:
    return [[float(a), float(b)] for a, b in _candidate_ladder(candidate)]


def main(workers: int = 4) -> None:
    V253_OUT.mkdir(parents=True, exist_ok=True)
    baseline_events = TRAIN + BASELINE

    # 1. Hand value at neutral R=6.
    hand_rows = []
    hand_jobs = [
        dict(
            candidate=f"base{base}_scarcity{scarcity}",
            event=event,
            controller=_hand_controller(base, scarcity, reserve_mwh=6.0),
        )
        for base in (50.0, 80.0, 110.0, 140.0)
        for scarcity in (40.0, 85.0, 120.0)
        for event in baseline_events
    ]
    hand_raw = _run(hand_jobs, workers)
    for base in (50.0, 80.0, 110.0, 140.0):
        for scarcity in (40.0, 85.0, 120.0):
            group = hand_raw[hand_raw.candidate == f"base{base}_scarcity{scarcity}"]
            values = group.incremental_battery_aud.tolist()
            hand_rows.append(
                dict(
                    base_value=base,
                    scarcity_value=scarcity,
                    mean=float(np.mean(values)),
                    minimum=float(np.min(values)),
                    score=score(values),
                    values_json=json.dumps(values),
                    infeasible=int(group.infeasible_intervals.sum()),
                )
            )
    hand_table = pd.DataFrame(hand_rows).sort_values("score", ascending=False)
    hand_table.to_csv(V253_OUT / "v25_3_hand_value_tuning.csv", index=False)
    best_hand = hand_table.iloc[0]
    base = float(best_hand.base_value)
    scarcity = float(best_hand.scarcity_value)

    # 2. Scalar reserve.
    scalar_rows = []
    scalar_jobs = [
        dict(
            candidate=f"R{reserve}",
            event=event,
            controller=_hand_controller(base, scarcity, reserve_mwh=reserve),
        )
        for reserve in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)
        for event in baseline_events
    ]
    scalar_raw = _run(scalar_jobs, workers)
    for reserve in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0):
        group = scalar_raw[scalar_raw.candidate == f"R{reserve}"]
        values = group.incremental_battery_aud.tolist()
        scalar_rows.append(
            dict(
                reserve_mwh=reserve,
                mean=float(np.mean(values)),
                minimum=float(np.min(values)),
                score=score(values),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    scalar_table = pd.DataFrame(scalar_rows).sort_values("score", ascending=False)
    scalar_table.to_csv(V253_OUT / "v25_3_scalar_tuning.csv", index=False)
    best_scalar = float(scalar_table.iloc[0].reserve_mwh)

    # 3. Discrete and continuous ladders: rank on train, select on Feb/Oct.
    discrete_pool = discrete_candidates()
    continuous_pool = continuous_candidates()
    discrete, discrete_train, discrete_valid = _select_ladder(
        discrete_pool, base, scarcity, workers, SHIELD, train_events=TRAIN
    )
    continuous, continuous_train, continuous_valid = _select_ladder(
        continuous_pool, base, scarcity, workers, SHIELD, train_events=TRAIN
    )
    discrete_train.to_csv(V253_OUT / "v25_3_discrete_train.csv", index=False)
    discrete_valid.to_csv(V253_OUT / "v25_3_discrete_validation.csv", index=False)
    continuous_train.to_csv(V253_OUT / "v25_3_continuous_train.csv", index=False)
    continuous_valid.to_csv(V253_OUT / "v25_3_continuous_validation.csv", index=False)

    # 4. Quantile baseline.
    quantile_specs = [
        dict(q_level=q, trigger=1000.0, r_high=high, r_low=low)
        for q in (0.95, 0.99)
        for high in (6.0, 9.0)
        for low in (0.0, 3.0)
    ]
    for spec in quantile_specs:
        spec["name"] = f"q{spec['q_level']}_h{spec['r_high']}_l{spec['r_low']}"
    quantile_jobs = [
        dict(
            candidate=spec["name"],
            event=event,
            controller=dict(
                name=spec["name"],
                kind="quantile",
                value="hand",
                base_value=base,
                scarcity_value=scarcity,
                q_level=float(spec["q_level"]),
                trigger=float(spec["trigger"]),
                r_high=float(spec["r_high"]),
                r_low=float(spec["r_low"]),
                beta_cvar=0.05,
            ),
        )
        for spec in quantile_specs
        for event in baseline_events
    ]
    quantile_raw = _run(quantile_jobs, workers)
    quantile_rows = []
    for spec in quantile_specs:
        group = quantile_raw[quantile_raw.candidate == spec["name"]]
        values = group.incremental_battery_aud.tolist()
        quantile_rows.append(
            dict(
                **spec,
                mean=float(np.mean(values)),
                minimum=float(np.min(values)),
                score=score(values),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    quantile_table = pd.DataFrame(quantile_rows).sort_values("score", ascending=False)
    quantile_table.to_csv(V253_OUT / "v25_3_quantile_tuning.csv", index=False)
    best_quantile = quantile_table.iloc[0].to_dict()

    # 5. Fixed-threshold baseline.
    fixed_specs = [
        dict(charge_price=charge, ordinary_price=ordinary, spike_price=spike)
        for charge in (0.0, 30.0, 50.0)
        for ordinary in (200.0, 300.0, 500.0)
        for spike in (1500.0, 5000.0, 15000.0)
    ]
    fixed_jobs = [
        dict(
            candidate=f"c{spec['charge_price']}_o{spec['ordinary_price']}_s{spec['spike_price']}",
            event=event,
            controller=dict(name="fixed", kind="fixed", reserve_mwh=6.0, **spec),
        )
        for spec in fixed_specs
        for event in baseline_events
    ]
    fixed_raw = _run(fixed_jobs, workers)
    fixed_rows = []
    for spec in fixed_specs:
        key = f"c{spec['charge_price']}_o{spec['ordinary_price']}_s{spec['spike_price']}"
        group = fixed_raw[fixed_raw.candidate == key]
        values = group.incremental_battery_aud.tolist()
        fixed_rows.append(
            dict(
                **spec,
                mean=float(np.mean(values)),
                minimum=float(np.min(values)),
                score=score(values),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    fixed_table = pd.DataFrame(fixed_rows).sort_values("score", ascending=False)
    fixed_table.to_csv(V253_OUT / "v25_3_fixed_tuning.csv", index=False)
    best_fixed = fixed_table.iloc[0].to_dict()

    # 6. Per-seed learned shield.
    seed_rows = []
    seed_ladders = []
    for seed in SEEDS:
        combined = []
        seen = set()
        for candidate in discrete_train.head(N_LEARNED).to_dict("records") + continuous_train.head(
            N_LEARNED
        ).to_dict("records"):
            ladder = _candidate_ladder(candidate)
            key = json.dumps([[float(a), float(b)] for a, b in ladder], sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            combined.append(dict(candidate=candidate["candidate"], ladder=ladder))
        controllers = {
            candidate["candidate"]: dict(
                name=candidate["candidate"],
                kind="lp",
                value="critic",
                critic_path=critic_path(seed),
                ladder=candidate["ladder"],
                reserve_mwh=0.0,
                beta_cvar=0.05,
            )
            for candidate in combined
        }
        learned_train = _candidate_scores(combined, controllers, TRAIN, workers)
        top_names = learned_train.head(N_TOP).candidate.tolist()
        learned_valid = _candidate_scores(
            [candidate for candidate in combined if candidate["candidate"] in top_names],
            controllers,
            SHIELD,
            workers,
        )
        chosen = next(
            candidate
            for candidate in combined
            if candidate["candidate"] == learned_valid.iloc[0].candidate
        )
        chosen_train = learned_train[
            learned_train.candidate == chosen["candidate"]
        ].iloc[0]
        seed_rows.append(
            dict(
                seed=seed,
                candidate=chosen["candidate"],
                ladder_json=json.dumps(_ladder_payload(chosen)),
                train_score=float(chosen_train.score),
                train_rank=int(chosen_train.name) + 1,
                validation_score=float(learned_valid.iloc[0].score),
                validation_mean=float(learned_valid.iloc[0]["mean"]),
                validation_min=float(learned_valid.iloc[0].minimum),
            )
        )
        seed_ladders.append(_candidate_ladder(chosen))
    seed_table = pd.DataFrame(seed_rows)
    seed_table.to_csv(V253_OUT / "v25_3_learned_seeds.csv", index=False)

    # 7. Ensemble critic: evaluate the per-seed selected ladders and the
    # consensus ladder on the shield-validation block.
    ensemble_paths = [critic_path(seed) for seed in ENSEMBLE_SEEDS]
    unique_ladders = []
    seen = set()
    for ladder in seed_ladders:
        key = json.dumps([[float(a), float(b)] for a, b in ladder], sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique_ladders.append(ladder)
    consensus_reserves = project_reserves(
        np.mean(
            np.array([[reserve for _, reserve in ladder] for ladder in seed_ladders]),
            axis=0,
        ).tolist()
    )
    consensus_ladder = [
        (threshold, float(reserve))
        for threshold, reserve in zip(THRESHOLDS, consensus_reserves)
    ]
    unique_ladders.append(consensus_ladder)
    ensemble_candidates = [
        dict(candidate=f"ensemble_{index}", ladder=ladder)
        for index, ladder in enumerate(unique_ladders)
    ]
    ensemble_controllers = {
        candidate["candidate"]: dict(
            name=candidate["candidate"],
            kind="lp",
            value="critic_ensemble",
            critic_paths=ensemble_paths,
            ladder=candidate["ladder"],
            reserve_mwh=0.0,
            beta_cvar=0.05,
        )
        for candidate in ensemble_candidates
    }
    ensemble_valid = _candidate_scores(
        ensemble_candidates, ensemble_controllers, SHIELD, workers
    )
    ensemble_rows = ensemble_valid.to_dict("records")
    ensemble_table = pd.DataFrame(ensemble_rows)
    ensemble_table.to_csv(V253_OUT / "v25_3_learned_ensemble.csv", index=False)
    best_ensemble_name = str(ensemble_valid.iloc[0].candidate)
    best_ensemble_ladder = next(
        ladder
        for candidate, ladder in zip(ensemble_candidates, unique_ladders)
        if candidate["candidate"] == best_ensemble_name
    )

    payload = dict(
        cutoff="2025-11-01T00:00:00+10:00",
        train_events=list(TRAIN),
        baseline_validation_events=list(BASELINE),
        shield_validation_events=list(SHIELD),
        validation_events=list(BASELINE) + list(SHIELD),
        tuning_events=list(TRAIN) + list(BASELINE),
        test_events=list(TEST_EVENTS),
        hand_value=dict(
            base_value=base,
            scarcity_value=scarcity,
            score=float(best_hand.score),
            mean=float(best_hand["mean"]),
            minimum=float(best_hand.minimum),
        ),
        scalar=dict(
            reserve_mwh=best_scalar,
            score=float(scalar_table.iloc[0].score),
            mean=float(scalar_table.iloc[0]["mean"]),
            minimum=float(scalar_table.iloc[0].minimum),
        ),
        discrete=dict(
            candidate=discrete["candidate"],
            ladder=_ladder_payload(discrete),
            validation_score=float(discrete_valid.iloc[0].score),
            validation_mean=float(discrete_valid.iloc[0]["mean"]),
            validation_min=float(discrete_valid.iloc[0].minimum),
        ),
        continuous=dict(
            candidate=continuous["candidate"],
            ladder=_ladder_payload(continuous),
            validation_score=float(continuous_valid.iloc[0].score),
            validation_mean=float(continuous_valid.iloc[0]["mean"]),
            validation_min=float(continuous_valid.iloc[0].minimum),
        ),
        quantile=dict(
            q_level=float(best_quantile["q_level"]),
            trigger=float(best_quantile["trigger"]),
            r_high=float(best_quantile["r_high"]),
            r_low=float(best_quantile["r_low"]),
            score=float(best_quantile["score"]),
            mean=float(best_quantile["mean"]),
            minimum=float(best_quantile["minimum"]),
        ),
        fixed=dict(
            charge_price=float(best_fixed["charge_price"]),
            ordinary_price=float(best_fixed["ordinary_price"]),
            spike_price=float(best_fixed["spike_price"]),
            score=float(best_fixed["score"]),
            mean=float(best_fixed["mean"]),
            minimum=float(best_fixed["minimum"]),
        ),
        learned_seeds=seed_table.to_dict("records"),
        learned_ensemble=dict(
            candidate=str(ensemble_valid.iloc[0].candidate),
            ladder=[[float(a), float(b)] for a, b in best_ensemble_ladder],
            validation_score=float(ensemble_valid.iloc[0].score),
            validation_mean=float(ensemble_valid.iloc[0]["mean"]),
            validation_min=float(ensemble_valid.iloc[0].minimum),
        ),
        critic_paths=ensemble_paths,
        consensus_ladder=[[float(a), float(b)] for a, b in consensus_ladder],
    )
    write_json(V253_OUT / "v25_3_tuning.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
