"""V26 strict chronological tuning.

Train: January 2025.
Baseline validation: June/July 2025.
Shield validation: February, April, October 2025 (two severe events).
Test: unchanged 14 post-cutoff windows.

Every selection rule is applied on pre-cutoff data only.  The ensemble pool is
predeclared from the hand candidate pool; it is not built from per-seed
selections.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from v25_common import THRESHOLDS, project_reserves, write_json
from v25_tune import (
    _candidate_scores,
    _hand_controller,
    _run,
    _select_ladder,
    continuous_candidates,
    discrete_candidates,
)
from v26_common import (
    BASELINE,
    OUT,
    SEEDS,
    SHIELD,
    TEST,
    TRAIN,
    assert_chronology,
    critic_path,
    sha256_json,
)

N_TOP = 3
N_LEARNED = 8


def _ladder_payload(candidate: dict) -> list[list[float]]:
    return [[float(a), float(b)] for a, b in candidate["ladder"]]


def _ladder(candidate: dict) -> list[tuple[float, float]]:
    return [tuple(item) for item in candidate["ladder"]]


def main(workers: int = 4) -> None:
    assert_chronology()
    OUT.mkdir(parents=True, exist_ok=True)
    tuning_events = TRAIN + BASELINE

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
        for event in tuning_events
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
                    score=float(np.mean(values) + 0.25 * np.min(values)),
                    values_json=json.dumps(values),
                    infeasible=int(group.infeasible_intervals.sum()),
                )
            )
    hand_table = pd.DataFrame(hand_rows).sort_values("score", ascending=False)
    hand_table.to_csv(OUT / "v26_hand_value_tuning.csv", index=False)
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
        for event in tuning_events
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
                score=float(np.mean(values) + 0.25 * np.min(values)),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    scalar_table = pd.DataFrame(scalar_rows).sort_values("score", ascending=False)
    scalar_table.to_csv(OUT / "v26_scalar_tuning.csv", index=False)
    best_scalar = float(scalar_table.iloc[0].reserve_mwh)

    # 3. Discrete and continuous ladders: rank on January, select on Feb/Apr/Oct.
    discrete_pool = discrete_candidates()
    continuous_pool = continuous_candidates()
    discrete, discrete_train, discrete_valid = _select_ladder(
        discrete_pool, base, scarcity, workers, SHIELD, train_events=TRAIN
    )
    continuous, continuous_train, continuous_valid = _select_ladder(
        continuous_pool, base, scarcity, workers, SHIELD, train_events=TRAIN
    )
    for name, frame in (
        ("discrete_train", discrete_train),
        ("discrete_validation", discrete_valid),
        ("continuous_train", continuous_train),
        ("continuous_validation", continuous_valid),
    ):
        frame.to_csv(OUT / f"v26_{name}.csv", index=False)

    # 4. Relative quantile baseline: recent 24 h q95 vs trailing 3-day q95.
    quantile_specs = [
        dict(q_level=q, r_high=high, r_low=0.0, ratio=ratio, mode="relative", long_window=864)
        for q in (0.95, 0.99)
        for high in (3.0, 6.0, 9.0)
        for ratio in (0.9, 1.0, 1.1)
    ]
    for spec in quantile_specs:
        spec["name"] = f"q{spec['q_level']}_h{spec['r_high']}_r{spec['ratio']}"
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
                trigger=1000.0,
                r_high=float(spec["r_high"]),
                r_low=0.0,
                beta_cvar=0.05,
                mode=spec["mode"],
                long_window=int(spec["long_window"]),
                ratio=float(spec["ratio"]),
            ),
        )
        for spec in quantile_specs
        for event in BASELINE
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
                score=float(np.mean(values) + 0.25 * np.min(values)),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    quantile_table = pd.DataFrame(quantile_rows).sort_values("score", ascending=False)
    quantile_table.to_csv(OUT / "v26_quantile_tuning.csv", index=False)
    best_quantile = json.loads(quantile_table.iloc[0].to_json())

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
        for event in BASELINE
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
                score=float(np.mean(values) + 0.25 * np.min(values)),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    fixed_table = pd.DataFrame(fixed_rows).sort_values("score", ascending=False)
    fixed_table.to_csv(OUT / "v26_fixed_tuning.csv", index=False)
    best_fixed = json.loads(fixed_table.iloc[0].to_json())

    # 6. Per-seed learned shield: top-8 discrete + top-8 continuous.
    combined_candidates = []
    seen = set()
    for candidate in (
        discrete_train.head(N_LEARNED).to_dict("records")
        + continuous_train.head(N_LEARNED).to_dict("records")
    ):
        ladder = [
            tuple(item) for item in json.loads(candidate["ladder_json"])
        ]
        key = json.dumps([[float(a), float(b)] for a, b in ladder], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        combined_candidates.append(
            dict(candidate=candidate["candidate"], ladder=ladder)
        )
    seed_rows = []
    seed_ladders = []
    for seed in SEEDS:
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
            for candidate in combined_candidates
        }
        learned_train = _candidate_scores(
            combined_candidates, controllers, TRAIN, workers
        )
        top_names = learned_train.head(N_TOP).candidate.tolist()
        learned_valid = _candidate_scores(
            [
                candidate
                for candidate in combined_candidates
                if candidate["candidate"] in top_names
            ],
            controllers,
            SHIELD,
            workers,
        )
        chosen_name = str(learned_valid.iloc[0].candidate)
        chosen = next(
            candidate
            for candidate in combined_candidates
            if candidate["candidate"] == chosen_name
        )
        chosen_train = learned_train[
            learned_train.candidate == chosen_name
        ].iloc[0]
        seed_rows.append(
            dict(
                seed=seed,
                candidate=chosen_name,
                ladder_json=json.dumps(_ladder_payload(chosen)),
                train_score=float(chosen_train.score),
                train_rank=int(chosen_train.name) + 1,
                validation_score=float(learned_valid.iloc[0].score),
                validation_mean=float(learned_valid.iloc[0]["mean"]),
                validation_min=float(learned_valid.iloc[0].minimum),
            )
        )
        seed_ladders.append(_ladder(chosen))
    seed_table = pd.DataFrame(seed_rows)
    seed_table.to_csv(OUT / "v26_learned_seeds.csv", index=False)

    # 7. Ensemble candidate pool: predeclared, not built from per-seed ladders.
    pool = []
    seen = set()
    for candidate in (
        discrete_train.head(N_LEARNED).to_dict("records")
        + continuous_train.head(N_LEARNED).to_dict("records")
    ):
        ladder = [tuple(item) for item in json.loads(candidate["ladder_json"])]
        key = json.dumps([[float(a), float(b)] for a, b in ladder], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        pool.append(dict(candidate=f"pool_{len(pool)}", ladder=ladder))
    consensus = project_reserves(
        np.mean(
            np.array(
                [[float(reserve) for _, reserve in candidate["ladder"]] for candidate in pool]
            ),
            axis=0,
        ).tolist()
    )
    pool.append(
        dict(
            candidate=f"pool_{len(pool)}_consensus",
            ladder=[
                (float(threshold), float(reserve))
                for threshold, reserve in zip(THRESHOLDS, consensus)
            ],
        )
    )
    ensemble_paths = [critic_path(seed) for seed in range(42, 52)]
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
        for candidate in pool
    }
    ensemble_valid = _candidate_scores(pool, ensemble_controllers, SHIELD, workers)
    ensemble_valid.to_csv(OUT / "v26_learned_ensemble.csv", index=False)
    chosen_ensemble_name = str(ensemble_valid.iloc[0].candidate)
    chosen_ensemble = next(
        candidate for candidate in pool if candidate["candidate"] == chosen_ensemble_name
    )

    payload = dict(
        cutoff="2025-11-01T00:00:00+10:00",
        train_events=list(TRAIN),
        baseline_validation_events=list(BASELINE),
        shield_validation_events=list(SHIELD),
        validation_events=list(BASELINE) + list(SHIELD),
        tuning_events=list(TRAIN) + list(BASELINE),
        test_events=list(TEST),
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
        quantile=best_quantile,
        fixed=best_fixed,
        learned_seeds=seed_table.to_dict("records"),
        learned_ensemble=dict(
            candidate=chosen_ensemble_name,
            ladder=_ladder_payload(chosen_ensemble),
            validation_score=float(ensemble_valid.iloc[0].score),
            validation_mean=float(ensemble_valid.iloc[0]["mean"]),
            validation_min=float(ensemble_valid.iloc[0].minimum),
        ),
        critic_paths=ensemble_paths,
        candidate_pool_sha256=sha256_json(
            [[[float(a), float(b)] for a, b in candidate["ladder"]] for candidate in pool]
        ),
        split_sha256=sha256_json(
            dict(
                train=list(TRAIN),
                baseline=list(BASELINE),
                shield=list(SHIELD),
                test=list(TEST),
            )
        ),
    )
    write_json(OUT / "v26_tuning.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
