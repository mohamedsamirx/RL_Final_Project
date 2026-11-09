"""Patch the selected candidate's train score into the V25.3 seed table."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from v25_tune import _candidate_scores
from v25_3_tune import TRAIN, V253_OUT


def main(workers: int = 4) -> None:
    tuning = json.loads((V253_OUT / "v25_3_tuning.json").read_text())
    rows = tuning["learned_seeds"]
    jobs = []
    for row in rows:
        ladder = [tuple(item) for item in json.loads(row["ladder_json"])]
        candidate = dict(candidate=f"seed_{row['seed']}", ladder=ladder)
        controller = {
            candidate["candidate"]: dict(
                name=candidate["candidate"],
                kind="lp",
                value="critic",
                critic_path=str(
                    V253_OUT / "checkpoints" / f"critic_seed_{row['seed']}.pt"
                ),
                ladder=ladder,
                reserve_mwh=0.0,
                beta_cvar=0.05,
            )
        }
        jobs.append((row, [candidate], controller))
    for row, pool, controllers in jobs:
        table = _candidate_scores(pool, controllers, TRAIN, workers)
        row["train_score"] = float(table.iloc[0].score)
    tuning["learned_seeds"] = rows
    (V253_OUT / "v25_3_tuning.json").write_text(
        json.dumps(tuning, indent=2) + "\n"
    )
    pd.DataFrame(rows).to_csv(V253_OUT / "v25_3_learned_seeds.csv", index=False)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
