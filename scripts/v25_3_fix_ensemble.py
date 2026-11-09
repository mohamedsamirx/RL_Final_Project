"""Repair the V25.3 ensemble selection without using per-seed selections.

The base tuner originally built the ensemble candidate pool from the per-seed
selected ladders.  That is validation double-dipping.  This script rebuilds the
pool from the predeclared top hand candidates (ranked on train only), adds a
consensus ladder, selects one candidate on Feb/Oct with the ten-critic
ensemble, and updates ``v25_3_tuning.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from v25_common import THRESHOLDS, project_reserves, write_json
from v25_tune import _candidate_scores
from v25_3_tune import SHIELD, V253_OUT


def _ladder(candidate: dict) -> list[tuple[float, float]]:
    return [tuple(item) for item in json.loads(candidate["ladder_json"])]


def _hash(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def main(workers: int = 4) -> None:
    tuning = json.loads((V253_OUT / "v25_3_tuning.json").read_text())
    paths = tuning["critic_paths"]
    pool = []
    seen = set()
    for path in ("v25_3_discrete_train.csv", "v25_3_continuous_train.csv"):
        frame = pd.read_csv(V253_OUT / path).head(8)
        for row in frame.to_dict("records"):
            ladder = _ladder(row)
            key = json.dumps([[float(a), float(b)] for a, b in ladder], sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            pool.append(dict(candidate=f"pool_{len(pool)}", ladder=ladder))
    reserves_matrix = np.array(
        [[float(reserve) for _, reserve in candidate["ladder"]] for candidate in pool]
    )
    consensus = project_reserves(reserves_matrix.mean(axis=0).tolist())
    pool.append(
        dict(
            candidate=f"pool_{len(pool)}_consensus",
            ladder=[
                (float(threshold), float(reserve))
                for threshold, reserve in zip(THRESHOLDS, consensus)
            ],
        )
    )
    controllers = {
        candidate["candidate"]: dict(
            name=candidate["candidate"],
            kind="lp",
            value="critic_ensemble",
            critic_paths=paths,
            ladder=candidate["ladder"],
            reserve_mwh=0.0,
            beta_cvar=0.05,
        )
        for candidate in pool
    }
    table = _candidate_scores(pool, controllers, SHIELD, workers)
    table.to_csv(V253_OUT / "v25_3_learned_ensemble_repaired.csv", index=False)
    chosen_name = str(table.iloc[0].candidate)
    chosen = next(candidate for candidate in pool if candidate["candidate"] == chosen_name)
    tuning["learned_ensemble"] = dict(
        candidate=chosen_name,
        ladder=[[float(a), float(b)] for a, b in chosen["ladder"]],
        validation_score=float(table.iloc[0].score),
        validation_mean=float(table.iloc[0]["mean"]),
        validation_min=float(table.iloc[0].minimum),
    )
    tuning["candidate_pool_sha256"] = _hash(
        [[[float(a), float(b)] for a, b in candidate["ladder"]] for candidate in pool]
    )
    tuning["split_sha256"] = _hash(
        dict(
            train=tuning["train_events"],
            baseline=tuning["baseline_validation_events"],
            shield=tuning["shield_validation_events"],
            test=tuning["test_events"],
        )
    )
    write_json(V253_OUT / "v25_3_tuning.json", tuning)
    print(json.dumps(tuning["learned_ensemble"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
