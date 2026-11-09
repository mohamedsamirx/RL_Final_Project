"""V26 information-protection substitution sweep.

For a scalar reserve R, the same scenario LP is evaluated with a spectrum of
continuation-value models: no value, four hand values, a high-scarcity hand
value, and the ten-critic learned ensemble.  The spread across models is the
economic value of the continuation value at that protection depth.

Prediction (V26 theorem): the spread and the learned-vs-hand gap shrink as R
grows, because a binding reserve row pins the bid price and removes the critic
from the stationarity condition.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from v25_common import evaluate_event
from v26_common import OUT, SHIELD, TEST

RESERVES = [0.0, 4.0, 8.0, 12.0, 20.0]
HAND_MODELS = {
    "zero": (0.0, 0.0),
    "hand35": (35.0, 40.0),
    "hand80": (80.0, 40.0),
    "hand110": (110.0, 40.0),
    "hand140": (140.0, 40.0),
    "hand110s120": (110.0, 120.0),
}


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    event_row, _, _ = evaluate_event(
        job["event"], job["controller"], collect_diagnostics=False
    )
    return dict(
        model=job["model"],
        reserve_mwh=float(job["reserve_mwh"]),
        event=job["event"],
        revenue=float(event_row["incremental_battery_aud"]),
        infeasible=int(event_row["infeasible_intervals"]),
    )


def _run(jobs: list[dict], workers: int) -> pd.DataFrame:
    if workers <= 1:
        return pd.DataFrame([_job(job) for job in jobs])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(_job, jobs)))


def _controllers(reserve: float) -> dict[str, dict]:
    controllers = {}
    for name, (base, scarcity) in HAND_MODELS.items():
        controllers[name] = dict(
            name=name,
            kind="lp",
            value="hand",
            base_value=float(base),
            scarcity_value=float(scarcity),
            reserve_mwh=float(reserve),
            ladder=None,
            beta_cvar=0.05,
        )
    controllers["learned_mean"] = dict(
        name="learned_mean",
        kind="lp",
        value="critic_ensemble",
        critic_paths=[str(OUT / "checkpoints" / f"expanded_seed_{seed}.pt") for seed in range(42, 52)],
        reserve_mwh=float(reserve),
        ladder=None,
        beta_cvar=0.05,
    )
    return controllers


def main(workers: int = 4, events: tuple[str, ...] = SHIELD) -> None:
    jobs = [
        dict(
            model=model,
            reserve_mwh=reserve,
            event=event,
            controller=controller,
        )
        for reserve in RESERVES
        for model, controller in _controllers(reserve).items()
        for event in events
    ]
    raw = _run(jobs, workers)
    raw.to_csv(OUT / "v26_information_sweep.csv", index=False)
    event_mean = (
        raw.groupby(["reserve_mwh", "model"]).revenue.mean().unstack("model")
    )
    rows = []
    for reserve, row in event_mean.iterrows():
        hand_values = [row[name] for name in HAND_MODELS if name != "zero"]
        rows.append(
            dict(
                reserve_mwh=float(reserve),
                spread=float(row.max() - row.min()),
                hand_spread=float(max(hand_values) - min(hand_values)),
                value_of_any_value=float(row.max() - row["zero"]),
                learned_vs_hand=float(row["learned_mean"] - np.mean(hand_values)),
                learned_vs_best=float(row["learned_mean"] - max(hand_values)),
                **{f"mean_{name}": float(row[name]) for name in row.index},
            )
        )
    summary = pd.DataFrame(rows).sort_values("reserve_mwh")
    summary.to_csv(OUT / "v26_information_sweep_summary.csv", index=False)
    payload = dict(
        events=list(events),
        reserves=RESERVES,
        table=summary.to_dict("records"),
        raw_event_mean={
            str(reserve): {k: float(v) for k, v in row.items()}
            for reserve, row in event_mean.iterrows()
        },
        prediction=(
            "spread and learned_vs_hand are non-increasing in reserve depth"
        ),
    )
    (OUT / "v26_information_sweep.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--events", choices=["shield", "test"], default="shield")
    args = parser.parse_args()
    main(
        workers=args.workers,
        events=SHIELD if args.events == "shield" else TEST,
    )
