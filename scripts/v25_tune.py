"""V25 chronological tuning: every parameter is selected before the cutoff.

Train windows: Jan/Feb/Apr 2025.
Validation windows: Jun/Jul/Oct 2025.
Test windows: every event whose start is on or after 2025-11-01.

The script tunes, in order:

1. the hand-designed concave value (base, scarcity) at a neutral R=6;
2. the scalar reserve;
3. a discrete four-threshold ladder and a continuous-parameter four-threshold
   ladder with the same candidate-evaluation budget and selection rule;
4. a quantile-triggered reserve baseline;
5. a fixed-threshold rule baseline;
6. the learned-critic shield, using the same candidate pool and a critic-only
   re-ranking step.

No test event is read until the final `tuning.json` is written.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from v25_common import (
    OUT,
    TEST_EVENTS,
    THRESHOLDS,
    TRAIN_EVENTS,
    VALID_BASELINE_EVENTS,
    VALID_EVENTS,
    VALID_SHIELD_EVENTS,
    curve_from_logits,
    evaluate_event,
    score,
    write_json,
)

BASES = [35.0, 50.0, 80.0, 110.0]
SCARCITIES = [40.0, 85.0, 120.0]
RESERVES = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
DISCRETE_LEVELS = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
SEED = 20261108
N_CANDIDATES = 24
N_TOP = 3
N_LEARNED = 8
V25_CRITIC = OUT / "checkpoints/critic_v25_seed_42.pt"


def _eval_job(job: dict) -> dict:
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
        rows = [_eval_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_eval_job, jobs))
    return pd.DataFrame(rows)


def _hand_controller(
    base: float,
    scarcity: float,
    *,
    ladder=None,
    reserve_mwh: float = 0.0,
    beta_cvar: float = 0.05,
    name: str = "hand",
) -> dict:
    return dict(
        name=name,
        kind="lp",
        value="hand",
        base_value=float(base),
        scarcity_value=float(scarcity),
        ladder=ladder,
        reserve_mwh=float(reserve_mwh),
        beta_cvar=float(beta_cvar),
    )


def _duplicate_ladder(ladder, seen: set[str]) -> bool:
    key = json.dumps([[float(a), float(b)] for a, b in ladder], sort_keys=True)
    if key in seen:
        return True
    seen.add(key)
    return False


def discrete_candidates(seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    seeds = [
        [16.0, 12.0, 8.0, 4.0],
        [12.0, 8.0, 4.0, 0.0],
        [10.0, 6.0, 2.0, 0.0],
        [8.0, 8.0, 8.0, 8.0],
        [6.0, 4.0, 2.0, 0.0],
        [4.0, 4.0, 4.0, 4.0],
        [12.0, 6.0, 0.0, 0.0],
        [20.0, 0.0, 0.0, 0.0],
    ]
    candidates = []
    seen = set()
    for index, reserves in enumerate(seeds):
        ladder = [(threshold, reserve) for threshold, reserve in zip(THRESHOLDS, reserves)]
        if not _duplicate_ladder(ladder, seen):
            candidates.append(dict(candidate=f"discrete_seed_{index}", ladder=ladder))
    while len(candidates) < N_CANDIDATES:
        reserves = sorted(
            rng.choice(DISCRETE_LEVELS, size=4, replace=True).tolist(), reverse=True
        )
        ladder = [(threshold, reserve) for threshold, reserve in zip(THRESHOLDS, reserves)]
        if not _duplicate_ladder(ladder, seen):
            candidates.append(dict(candidate=f"discrete_random_{len(candidates)}", ladder=ladder))
    return candidates


def continuous_candidates(seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed + 1)
    seeds = [
        [16.0, 12.0, 8.0, 4.0],
        [12.0, 8.0, 4.0, 0.0],
        [10.0, 6.0, 2.0, 0.0],
        [8.0, 8.0, 8.0, 8.0],
        [6.0, 4.0, 2.0, 0.0],
        [4.0, 4.0, 4.0, 4.0],
    ]
    candidates = []
    seen = set()
    for index, reserves in enumerate(seeds):
        ladder = [(threshold, reserve) for threshold, reserve in zip(THRESHOLDS, reserves)]
        if not _duplicate_ladder(ladder, seen):
            candidates.append(dict(candidate=f"continuous_seed_{index}", ladder=ladder))
    while len(candidates) < N_CANDIDATES:
        logits = rng.normal(0.0, 1.2, len(THRESHOLDS) + 1)
        ladder = curve_from_logits(logits)
        if not _duplicate_ladder(ladder, seen):
            candidates.append(
                dict(
                    candidate=f"continuous_random_{len(candidates)}",
                    ladder=ladder,
                    logits=logits.tolist(),
                )
            )
    return candidates


def _candidate_scores(
    candidates: list[dict],
    controllers: dict[str, dict],
    events: tuple[str, ...],
    workers: int,
) -> pd.DataFrame:
    jobs = [
        dict(candidate=candidate["candidate"], event=event, controller=controllers[candidate["candidate"]])
        for candidate in candidates
        for event in events
    ]
    raw = _run(jobs, workers)
    rows = []
    for candidate in candidates:
        group = raw[raw.candidate == candidate["candidate"]]
        values = group.incremental_battery_aud.tolist()
        rows.append(
            dict(
                candidate=candidate["candidate"],
                ladder_json=json.dumps([[float(a), float(b)] for a, b in candidate["ladder"]]),
                mean=float(np.mean(values)),
                minimum=float(np.min(values)),
                score=score(values),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def _select_ladder(
    pool: list[dict],
    base: float,
    scarcity: float,
    workers: int,
    validation_events: tuple[str, ...],
    train_events: tuple[str, ...] = TRAIN_EVENTS,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    controllers = {
        candidate["candidate"]: _hand_controller(
            base, scarcity, ladder=candidate["ladder"], name=candidate["candidate"]
        )
        for candidate in pool
    }
    train_scores = _candidate_scores(pool, controllers, train_events, workers)
    top_names = train_scores.head(N_TOP).candidate.tolist()
    top_pool = [candidate for candidate in pool if candidate["candidate"] in top_names]
    validation_scores = _candidate_scores(
        top_pool, controllers, validation_events, workers
    )
    chosen_name = validation_scores.iloc[0].candidate
    chosen = next(candidate for candidate in pool if candidate["candidate"] == chosen_name)
    return chosen, train_scores, validation_scores


def main(workers: int = 4) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not any(event in TEST_EVENTS for event in TRAIN_EVENTS + VALID_EVENTS)
    baseline_events = TRAIN_EVENTS + VALID_BASELINE_EVENTS
    assert set(baseline_events).isdisjoint(VALID_SHIELD_EVENTS)

    # 1. Hand value at a neutral R=6.
    hand_jobs = [
        dict(
            candidate=f"base{base}_scarcity{scarcity}",
            event=event,
            controller=_hand_controller(base, scarcity, reserve_mwh=6.0),
        )
        for base in BASES
        for scarcity in SCARCITIES
        for event in baseline_events
    ]
    hand_raw = _run(hand_jobs, workers)
    hand_rows = []
    for base in BASES:
        for scarcity in SCARCITIES:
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
    hand_table.to_csv(OUT / "v25_hand_value_tuning.csv", index=False)
    best_hand = hand_table.iloc[0]
    base = float(best_hand.base_value)
    scarcity = float(best_hand.scarcity_value)

    # 2. Scalar reserve with the selected hand value.
    scalar_jobs = [
        dict(
            candidate=f"R{reserve}",
            event=event,
            controller=_hand_controller(base, scarcity, reserve_mwh=reserve),
        )
        for reserve in RESERVES
        for event in baseline_events
    ]
    scalar_raw = _run(scalar_jobs, workers)
    scalar_rows = []
    for reserve in RESERVES:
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
    scalar_table.to_csv(OUT / "v25_scalar_tuning.csv", index=False)
    best_scalar = float(scalar_table.iloc[0].reserve_mwh)

    # 3. Discrete and continuous ladders with the same budget and rule.
    discrete_pool = discrete_candidates()
    continuous_pool = continuous_candidates()
    discrete, discrete_train, discrete_valid = _select_ladder(
        discrete_pool, base, scarcity, workers, VALID_SHIELD_EVENTS
    )
    continuous, continuous_train, continuous_valid = _select_ladder(
        continuous_pool, base, scarcity, workers, VALID_SHIELD_EVENTS
    )
    discrete_train.to_csv(OUT / "v25_discrete_train.csv", index=False)
    discrete_valid.to_csv(OUT / "v25_discrete_validation.csv", index=False)
    continuous_train.to_csv(OUT / "v25_continuous_train.csv", index=False)
    continuous_valid.to_csv(OUT / "v25_continuous_validation.csv", index=False)

    # 4. Quantile-triggered reserve baseline.
    quantile_specs = []
    for q_level in (0.95, 0.99):
        for trigger in (300.0, 1000.0):
            for r_high in (6.0, 9.0):
                for r_low in (0.0, 3.0):
                    quantile_specs.append(
                        dict(
                            q_level=q_level,
                            trigger=trigger,
                            r_high=r_high,
                            r_low=r_low,
                            name=f"q{q_level}_t{trigger}_h{r_high}_l{r_low}",
                        )
                    )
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
                q_level=spec["q_level"],
                trigger=spec["trigger"],
                r_high=spec["r_high"],
                r_low=spec["r_low"],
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
    quantile_table.to_csv(OUT / "v25_quantile_tuning.csv", index=False)
    best_quantile = quantile_table.iloc[0].to_dict()

    # 5. Fixed-threshold rule baseline.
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
            controller=dict(
                name="fixed",
                kind="fixed",
                reserve_mwh=6.0,
                **spec,
            ),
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
    fixed_table.to_csv(OUT / "v25_fixed_tuning.csv", index=False)
    best_fixed = fixed_table.iloc[0].to_dict()

    # 6. Learned-critic shield.  Re-rank the top hand candidates with the
    # critic on train events, then validate the top three.
    combined = []
    seen = set()
    for candidate in discrete_train.head(N_LEARNED).to_dict("records") + continuous_train.head(
        N_LEARNED
    ).to_dict("records"):
        ladder = [tuple(item) for item in json.loads(candidate["ladder_json"])]
        key = json.dumps([[float(a), float(b)] for a, b in ladder], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        combined.append(dict(candidate=candidate["candidate"], ladder=ladder))
    learned_controllers = {
        candidate["candidate"]: dict(
            name=candidate["candidate"],
            kind="lp",
            value="critic",
            critic_path=str(V25_CRITIC),
            ladder=candidate["ladder"],
            reserve_mwh=0.0,
            beta_cvar=0.05,
        )
        for candidate in combined
    }
    learned_train = _candidate_scores(combined, learned_controllers, TRAIN_EVENTS, workers)
    top_names = learned_train.head(N_TOP).candidate.tolist()
    learned_valid = _candidate_scores(
        [candidate for candidate in combined if candidate["candidate"] in top_names],
        learned_controllers,
        VALID_SHIELD_EVENTS,
        workers,
    )
    chosen_learned_name = learned_valid.iloc[0].candidate
    chosen_learned = next(
        candidate for candidate in combined if candidate["candidate"] == chosen_learned_name
    )
    learned_train.to_csv(OUT / "v25_learned_train.csv", index=False)
    learned_valid.to_csv(OUT / "v25_learned_validation.csv", index=False)

    payload = dict(
        cutoff="2025-11-01T00:00:00+10:00",
        train_events=list(TRAIN_EVENTS),
        validation_events=list(VALID_EVENTS),
        baseline_validation_events=list(VALID_BASELINE_EVENTS),
        shield_validation_events=list(VALID_SHIELD_EVENTS),
        test_events=list(TEST_EVENTS),
        tuning_events=list(baseline_events),
        hand_value=dict(
            base_value=base,
            scarcity_value=scarcity,
            training_score=float(best_hand.score),
            training_mean=float(best_hand["mean"]),
            training_min=float(best_hand.minimum),
        ),
        scalar=dict(
            reserve_mwh=best_scalar,
            score=float(scalar_table.iloc[0].score),
            mean=float(scalar_table.iloc[0]["mean"]),
            minimum=float(scalar_table.iloc[0].minimum),
        ),
        discrete=dict(
            candidate=discrete["candidate"],
            ladder=[[float(a), float(b)] for a, b in discrete["ladder"]],
            validation_score=float(discrete_valid.iloc[0].score),
            validation_mean=float(discrete_valid.iloc[0]["mean"]),
            validation_min=float(discrete_valid.iloc[0].minimum),
        ),
        continuous=dict(
            candidate=continuous["candidate"],
            ladder=[[float(a), float(b)] for a, b in continuous["ladder"]],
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
        learned_shield=dict(
            candidate=chosen_learned["candidate"],
            ladder=[[float(a), float(b)] for a, b in chosen_learned["ladder"]],
            validation_score=float(learned_valid.iloc[0].score),
            validation_mean=float(learned_valid.iloc[0]["mean"]),
            validation_min=float(learned_valid.iloc[0].minimum),
        ),
    )
    write_json(OUT / "v25_tuning.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
