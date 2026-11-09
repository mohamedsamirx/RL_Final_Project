"""Leave-one-shield-event-out selection sensitivity for the hand ladder.

The main V26 ladder is selected on February + April + October 2025.  This
script re-selects the same top-3 train candidates on each pair of shield
events, records the held-out event value, and writes the three LOO ladders for
the frozen test.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from v25_tune import _candidate_scores, _hand_controller
from v26_common import OUT, SHIELD


def _score(values) -> float:
    return float(np.mean(values) + 0.25 * np.min(values))


def main(workers: int = 4) -> None:
    tuning_path = OUT / "v26_tuning.json"
    if tuning_path.exists():
        tuning = json.loads(tuning_path.read_text())
        base = float(tuning["hand_value"]["base_value"])
        scarcity = float(tuning["hand_value"]["scarcity_value"])
    else:
        hand = pd.read_csv(OUT / "v26_hand_value_tuning.csv").iloc[0]
        base = float(hand.base_value)
        scarcity = float(hand.scarcity_value)

    pool = []
    seen = set()
    for path in ("v26_discrete_train.csv", "v26_continuous_train.csv"):
        frame = pd.read_csv(OUT / path).head(3)
        for row in frame.to_dict("records"):
            ladder = [tuple(item) for item in json.loads(row["ladder_json"])]
            key = json.dumps([[float(a), float(b)] for a, b in ladder], sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            pool.append(
                dict(
                    candidate=row["candidate"],
                    ladder=ladder,
                    train_score=float(row["score"]),
                )
            )
    controllers = {
        candidate["candidate"]: _hand_controller(
            base, scarcity, ladder=candidate["ladder"], name=candidate["candidate"]
        )
        for candidate in pool
    }
    scores = _candidate_scores(pool, controllers, SHIELD, workers)
    values = {
        row.candidate: json.loads(row.values_json)
        for row in scores.itertuples(index=False)
    }
    pairs = [
        ("loo_febapr", ("feb_2025_long", "apr_2025"), "oct_2025"),
        ("loo_feboct", ("feb_2025_long", "oct_2025"), "apr_2025"),
        ("loo_aprioct", ("apr_2025", "oct_2025"), "feb_2025_long"),
    ]
    selected = {}
    rows = []
    for name, train_pair, heldout in pairs:
        ranking = []
        for candidate in pool:
            pair_values = [
                values[candidate["candidate"]][SHIELD.index(event)]
                for event in train_pair
            ]
            ranking.append(
                dict(
                    candidate=candidate["candidate"],
                    ladder=candidate["ladder"],
                    train_score=candidate["train_score"],
                    pair_score=_score(pair_values),
                )
            )
        ranking.sort(key=lambda item: item["pair_score"], reverse=True)
        winner = ranking[0]
        selected[name] = [[float(a), float(b)] for a, b in winner["ladder"]]
        heldout_value = values[winner["candidate"]][SHIELD.index(heldout)]
        rows.append(
            dict(
                name=name,
                train_events=list(train_pair),
                heldout_event=heldout,
                candidate=winner["candidate"],
                ladder_json=json.dumps(selected[name]),
                pair_score=float(winner["pair_score"]),
                heldout_value=float(heldout_value),
                rank1_candidate=ranking[1]["candidate"],
                rank1_pair_score=float(ranking[1]["pair_score"]),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "v26_loo.csv", index=False)
    payload = dict(
        selected_ladders=selected,
        table=table.to_dict("records"),
        candidate_scores=scores.to_dict("records"),
    )
    (OUT / "v26_loo.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
