"""V24 RL refinement: choose the continuous shield with the learned critic.

The hand-value candidate search in ``v24_continuous_pcis.py`` is a warm start.
Here the top hand-value curves are re-ranked on training events using the
learned concave critic (approximate dynamic programming), validated on newer
events, and tested on the independent-event set.

This is the explicit RL + control method:

- RL: learned concave value critic + policy search over the shield parameters.
- Control: six-band scenario LP, battery dynamics, power/connection limits and
  the conditional inventory shield.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from v24_continuous_pcis import (
    AUDIT,
    GRID4,
    OUT,
    SCALAR_R8,
    TEST_EVENTS,
    TRAIN_EVENTS,
    VALID_EVENTS,
    _evaluate_event,
)

STRESS = {"oct_stress_2026", "jun_stress_2025", "dec_2025", "apr_2025", "feb_2026"}


def _curve_job(job: dict) -> dict:
    values = []
    infeasible = 0
    for event in job["events"]:
        result = _evaluate_event(event, job["ladder"], "learned")
        values.append(result["incremental_battery_aud"])
        infeasible += result["infeasible_intervals"]
    return dict(
        candidate=job["candidate"],
        ladder=job["ladder"],
        mean=float(np.mean(values)),
        minimum=float(np.min(values)),
        score=float(np.mean(values) + 0.25 * np.min(values)),
        values=values,
        infeasible=infeasible,
    )


def _test_job(job: dict) -> dict:
    return _evaluate_event(job["event"], job["ladder"], "learned")


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(OUT / "v24_candidates.csv").head(8)
    curve_candidates = [
        dict(
            candidate=row.candidate,
            ladder=json.loads(row.ladder_json),
        )
        for row in candidates.itertuples(index=False)
    ]
    curve_candidates.extend(
        [
            dict(candidate="grid4", ladder=GRID4),
            dict(candidate="audit", ladder=AUDIT),
            dict(candidate="scalar_R8", ladder=SCALAR_R8),
        ]
    )
    train_jobs = [
        dict(**candidate, events=TRAIN_EVENTS) for candidate in curve_candidates
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        trained = list(pool.map(_curve_job, train_jobs))
    trained.sort(key=lambda item: item["score"], reverse=True)
    validation_jobs = [
        dict(**candidate, events=VALID_EVENTS) for candidate in trained[:3]
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        validated = list(pool.map(_curve_job, validation_jobs))
    validated.sort(key=lambda item: item["score"], reverse=True)
    chosen = validated[0]
    test_jobs = [dict(event=event, ladder=chosen["ladder"]) for event in TEST_EVENTS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        test_rows = list(pool.map(_test_job, test_jobs))
    test = pd.DataFrame(test_rows)
    test["controller"] = "RL_CPCIS"
    test.to_csv(OUT / "v24_rl_test.csv", index=False)
    stress = test[test.event.isin(STRESS)].incremental_battery_aud.sum()
    calm = test[~test.event.isin(STRESS)].incremental_battery_aud.sum()
    summary = dict(
        method="RL-CPCIS",
        rl_component="learned concave value critic + policy search",
        control_component="six-band scenario LP + battery dynamics + shield",
        train_events=TRAIN_EVENTS,
        validation_events=VALID_EVENTS,
        test_events=TEST_EVENTS,
        chosen_candidate=chosen["candidate"],
        chosen_curve=chosen["ladder"],
        train_mean=chosen["mean"],
        train_min=chosen["minimum"],
        train_score=chosen["score"],
        validation=validated,
        test=dict(
            stress_total=float(stress),
            calm_total=float(calm),
            mean=float(test.incremental_battery_aud.mean()),
            worst=float(test.incremental_battery_aud.min()),
            infeasible=int(test.infeasible_intervals.sum()),
        ),
    )
    (OUT / "v24_rl_curve.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
