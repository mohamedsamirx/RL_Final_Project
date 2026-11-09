"""V26 objective factorial: mean vs pinball vs tail-weighted critics.

For each arm, the same predeclared hand candidate pool is ranked on the three
shield-validation events with the arm's ten-critic ensemble.  The selected
ladder is then evaluated on the frozen test panel.  This isolates whether the
critic's under-protection is caused by the risk-neutral training objective.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from v25_common import EVENT_REGIME, THRESHOLDS, evaluate_event, project_reserves
from v26_common import OUT, SHIELD, TEST

TAGS = ("mean", "expanded", "pinball", "tail", "pinball_tail", "aug")


def _job(job: dict) -> dict:
    event_row, _, _ = evaluate_event(
        job["event"], job["controller"], collect_diagnostics=False
    )
    return dict(
        tag=job["tag"],
        candidate=job["candidate"],
        event=job["event"],
        revenue=float(event_row["incremental_battery_aud"]),
        min_revenue=float(event_row["incremental_battery_aud"]),
        infeasible=int(event_row["infeasible_intervals"]),
    )


def _run(jobs: list[dict], workers: int) -> pd.DataFrame:
    if workers <= 1:
        return pd.DataFrame([_job(job) for job in jobs])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(_job, jobs)))


def _score(values) -> float:
    return float(np.mean(values) + 0.25 * np.min(values))


def _pool(tuning: dict) -> list[dict]:
    pool = []
    seen = set()
    for path in ("v26_discrete_train.csv", "v26_continuous_train.csv"):
        frame = pd.read_csv(OUT / path).head(8)
        for row in frame.to_dict("records"):
            ladder = [tuple(item) for item in json.loads(row["ladder_json"])]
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
    return pool


def main(workers: int = 4) -> None:
    tuning_path = OUT / "v26_tuning.json"
    tuning = json.loads(tuning_path.read_text()) if tuning_path.exists() else {}
    pool = _pool(tuning)
    rows = []
    selected = {}
    for tag in TAGS:
        paths = [str(OUT / "checkpoints" / f"{tag}_seed_{seed}.pt") for seed in range(42, 52)]
        if not all((OUT / "checkpoints" / f"{tag}_seed_{seed}.pt").exists() for seed in range(42, 52)):
            continue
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
        valid_jobs = [
            dict(
                tag=tag,
                candidate=candidate["candidate"],
                event=event,
                controller=controllers[candidate["candidate"]],
            )
            for candidate in pool
            for event in SHIELD
        ]
        valid_raw = _run(valid_jobs, workers)
        valid = (
            valid_raw.groupby("candidate").revenue.agg(["mean", "min"]).reset_index()
        )
        valid["score"] = valid["mean"] + 0.25 * valid["min"]
        valid = valid.sort_values("score", ascending=False)
        winner = str(valid.iloc[0].candidate)
        ladder = next(
            candidate["ladder"] for candidate in pool if candidate["candidate"] == winner
        )
        selected[tag] = dict(
            candidate=winner,
            ladder=[[float(a), float(b)] for a, b in ladder],
            validation=valid.iloc[0].to_dict(),
            validation_table=valid.to_dict("records"),
        )
        test_jobs = [
            dict(
                tag=tag,
                candidate=winner,
                event=event,
                controller=controllers[winner],
            )
            for event in TEST
        ]
        test_raw = _run(test_jobs, workers)
        regimes = test_raw.event.map(EVENT_REGIME)
        selected[tag]["test"] = dict(
            mean=float(test_raw.revenue.mean()),
            min=float(test_raw.revenue.min()),
            stress=float(test_raw.loc[regimes == "stress", "revenue"].sum()),
            calm=float(test_raw.loc[regimes == "calm", "revenue"].sum()),
            values=test_raw.revenue.tolist(),
        )
        rows.append(
            dict(
                tag=tag,
                candidate=winner,
                ladder=ladder,
                validation_score=float(valid.iloc[0].score),
                validation_mean=float(valid.iloc[0]["mean"]),
                validation_min=float(valid.iloc[0]["min"]),
                test_mean=float(test_raw.revenue.mean()),
                test_min=float(test_raw.revenue.min()),
                test_stress=float(test_raw.loc[regimes == "stress", "revenue"].sum()),
                test_calm=float(test_raw.loc[regimes == "calm", "revenue"].sum()),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "v26_factorial.csv", index=False)
    (OUT / "v26_factorial.json").write_text(
        json.dumps(dict(selected=selected, table=table.to_dict("records")), indent=2)
        + "\n"
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
