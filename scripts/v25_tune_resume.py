"""Resume V25 tuning after the hand/scalar/ladder stages.

The full tuner writes the hand, scalar, discrete and continuous artifacts
before the quantile/fixed/learned stages.  This script loads those artifacts,
extends the scalar grid, runs the remaining stages and writes the same
``v25_tuning.json`` payload as ``v25_tune.py``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from v25_common import (
    OUT,
    TEST_EVENTS,
    TRAIN_EVENTS,
    VALID_BASELINE_EVENTS,
    VALID_SHIELD_EVENTS,
    score,
    write_json,
)
from v25_tune import (
    N_LEARNED,
    N_TOP,
    V25_CRITIC,
    _candidate_scores,
    _hand_controller,
    _run,
)

EXTRA_RESERVES = [16.0, 18.0, 20.0]


def _load_ladder_table(path: str) -> pd.DataFrame:
    frame = pd.read_csv(OUT / path)
    frame["ladder"] = frame.ladder_json.map(
        lambda value: [tuple(item) for item in json.loads(value)]
    )
    return frame


def main(workers: int = 4) -> None:
    hand_table = pd.read_csv(OUT / "v25_hand_value_tuning.csv").sort_values(
        "score", ascending=False
    )
    best_hand = hand_table.iloc[0]
    base = float(best_hand.base_value)
    scarcity = float(best_hand.scarcity_value)

    scalar_table = pd.read_csv(OUT / "v25_scalar_tuning.csv")
    baseline_events = tuple(TRAIN_EVENTS) + tuple(VALID_BASELINE_EVENTS)
    extra_jobs = [
        dict(
            candidate=f"R{reserve}",
            event=event,
            controller=_hand_controller(base, scarcity, reserve_mwh=reserve),
        )
        for reserve in EXTRA_RESERVES
        for event in baseline_events
    ]
    extra_raw = _run(extra_jobs, workers)
    extra_rows = []
    for reserve in EXTRA_RESERVES:
        group = extra_raw[extra_raw.candidate == f"R{reserve}"]
        values = group.incremental_battery_aud.tolist()
        extra_rows.append(
            dict(
                reserve_mwh=reserve,
                mean=float(np.mean(values)),
                minimum=float(np.min(values)),
                score=score(values),
                values_json=json.dumps(values),
                infeasible=int(group.infeasible_intervals.sum()),
            )
        )
    scalar_table = (
        pd.concat([scalar_table, pd.DataFrame(extra_rows)], ignore_index=True)
        .drop_duplicates(subset=["reserve_mwh"], keep="last")
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )
    scalar_table.to_csv(OUT / "v25_scalar_tuning.csv", index=False)
    best_scalar = float(scalar_table.iloc[0].reserve_mwh)

    discrete_train = _load_ladder_table("v25_discrete_train.csv")
    discrete_valid = _load_ladder_table("v25_discrete_validation.csv")
    continuous_train = _load_ladder_table("v25_continuous_train.csv")
    continuous_valid = _load_ladder_table("v25_continuous_validation.csv")

    def chosen(table: pd.DataFrame, pool: pd.DataFrame) -> dict:
        candidate = table.iloc[0].candidate
        match = pool[pool.candidate == candidate].iloc[0]
        return dict(
            candidate=candidate,
            ladder=[[float(a), float(b)] for a, b in match.ladder],
            validation_score=float(table.iloc[0].score),
            validation_mean=float(table.iloc[0]["mean"]),
            validation_min=float(table.iloc[0].minimum),
        )

    discrete = chosen(discrete_valid, discrete_train)
    continuous = chosen(continuous_valid, continuous_train)

    # Quantile baseline.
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

    # Fixed-threshold baseline.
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
    fixed_table.to_csv(OUT / "v25_fixed_tuning.csv", index=False)
    best_fixed = fixed_table.iloc[0].to_dict()

    # Learned-critic shield with the fresh pre-cutoff critic.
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
    chosen_learned = next(
        candidate
        for candidate in combined
        if candidate["candidate"] == learned_valid.iloc[0].candidate
    )
    learned_train.to_csv(OUT / "v25_learned_train.csv", index=False)
    learned_valid.to_csv(OUT / "v25_learned_validation.csv", index=False)

    payload = dict(
        cutoff="2025-11-01T00:00:00+10:00",
        train_events=list(TRAIN_EVENTS),
        validation_events=list(VALID_BASELINE_EVENTS) + list(VALID_SHIELD_EVENTS),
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
        discrete=discrete,
        continuous=continuous,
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
