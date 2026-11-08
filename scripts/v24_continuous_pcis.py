"""V24: continuous price-contingent inventory shield (C-PCIS).

A monotone reserve curve

    R_k = C * sum_{j>k} pi_j,   pi = softmax(theta)

is evaluated through the existing six-band scenario LP. The curve is learned by
a parallel stochastic search on older real stress events, validated on newer
events, and tested on events that are not used for training or validation.

This is a low-dimensional policy-class search, not a neural policy. The point
is to test whether continuous reserve levels improve on the discrete V22
ladders before adding a larger model.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.baseline_bids import GRID6, heuristic_value_cuts
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import solve_hypograph_continuation_scenario_lp_bid

from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v24_continuous_pcis"
THRESHOLDS = [350.0, 1500.0, 5000.0, 15000.0]
CAPACITY = 20.0
SEED = 20261108
CHECKPOINT = ROOT / "reports/v19_stress_dfl/checkpoints/qp_grid6_seed_42.pt"
GRID4 = [(350.0, 12.0), (1500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)]
AUDIT = [(500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)]
SCALAR_R8 = [(5000.0, 8.0)]
TRAIN_EVENTS = ["jan_2025", "feb_2025", "aug_2026"]
VALID_EVENTS = ["jan_2026", "oct_2025", "mar_2026"]
TEST_EVENTS = [
    "oct_stress_2026",
    "jun_stress_2025",
    "dec_2025",
    "jul_2025",
    "fresh_nov_2026",
    "apr_2025",
    "feb_2026",
    "oct_2026",
]
STRESS_EVENTS = {
    "oct_stress_2026",
    "jun_stress_2025",
    "dec_2025",
    "apr_2025",
    "feb_2026",
}
NEW_EVENTS = {
    "jan_2025": dict(
        path="data/expanded/reserve_validation_2025_01/market.csv",
        start="2025-01-15",
        steps=2304,
    ),
    "feb_2025": dict(
        path="data/expanded/inventory_february_2025/market.csv",
        start="2025-02-01",
        steps=2304,
    ),
    "apr_2025": dict(
        path="data/expanded/reserve_validation_2025_04/market.csv",
        start="2025-04-05",
        steps=2016,
    ),
    "jan_2026": dict(
        path="data/expanded/january/market.csv",
        start="2026-01-05",
        steps=2016,
    ),
    "feb_2026": dict(
        path="data/expanded/february/market.csv",
        start="2026-02-01",
        steps=2016,
    ),
    "oct_2025": dict(
        path="data/expanded/october_fcas_fresh/market.csv",
        start="2025-10-05",
        steps=2016,
    ),
}


def _battery() -> Battery:
    return Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )


def _load_critic():
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4)
    critic.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False))
    critic.eval()
    return critic


def _event(name: str):
    if name in REGIMES:
        frame = load_frame(name)
        entry = REGIMES[name]
        return frame, entry["start"], entry["steps"], terminal_mark(frame, name), entry["label"]
    spec = NEW_EVENTS[name]
    frame = pd.read_csv(ROOT / spec["path"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    target = pd.Timestamp(spec["start"], tz="Etc/GMT-10")
    start = int(frame.index[frame.timestamp >= target][0])
    steps = int(spec["steps"])
    if start + steps > len(frame):
        raise ValueError(f"{name} window exceeds data")
    terminal = float(frame.RRP.iloc[:start].median())
    return frame, start, steps, terminal, name


def curve_from_logits(logits: np.ndarray) -> list[tuple[float, float]]:
    shifted = logits - np.max(logits)
    pi = np.exp(shifted) / np.sum(np.exp(shifted))
    reserves = [CAPACITY * float(np.sum(pi[k + 1 :])) for k in range(len(THRESHOLDS))]
    return [
        (float(threshold), float(reserve))
        for threshold, reserve in zip(THRESHOLDS, reserves)
    ]


def logits_from_reserves(reserves: list[float]) -> np.ndarray:
    r = [float(value) for value in reserves]
    pi = np.array(
        [
            1.0 - r[0] / CAPACITY,
            (r[0] - r[1]) / CAPACITY,
            (r[1] - r[2]) / CAPACITY,
            (r[2] - r[3]) / CAPACITY,
            r[3] / CAPACITY,
        ]
    )
    pi = np.clip(pi, 1e-4, None)
    pi = pi / pi.sum()
    return np.log(pi)


def _evaluate_event(name: str, ladder, kind: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    frame, start, steps, terminal, label = _event(name)
    battery = _battery()
    device = torch.device("cpu")
    critic = None
    slopes = intercepts = None
    if kind == "learned":
        critic = _load_critic()
    else:
        slopes, intercepts = heuristic_value_cuts(
            battery, base_value=80.0, scarcity_value=40.0
        )

    def builder(fr, t, energy, battery, cap):
        return solve_hypograph_continuation_scenario_lp_bid(
            fr,
            t,
            energy,
            battery,
            cap,
            critic=critic,
            device=device if critic is not None else None,
            slopes=slopes,
            intercepts=intercepts,
            beta_cvar=0.05,
            reserve_ladder=ladder,
            reserve_price_threshold=5000.0,
            p_d_grid=np.asarray(GRID6, dtype=float),
        )

    summary, _ = evaluate_with_trajectory(
        None,
        frame,
        start,
        steps,
        battery,
        device,
        terminal=terminal,
        reserve_mwh=0.0,
        p_d_grid=GRID6,
        bid_builder=builder,
    )
    return dict(
        event=name,
        label=label,
        kind=kind,
        incremental_battery_aud=float(summary["incremental_battery_aud"]),
        infeasible_intervals=int(summary["infeasible_intervals"]),
        ladder_json=json.dumps(ladder),
    )


def _candidate_job(job: dict) -> dict:
    logits = np.asarray(job["logits"], dtype=float)
    ladder = curve_from_logits(logits)
    values = []
    infeasible = 0
    for event in job["events"]:
        result = _evaluate_event(event, ladder, "hand")
        values.append(result["incremental_battery_aud"])
        infeasible += result["infeasible_intervals"]
    return dict(
        candidate=job["candidate"],
        logits=logits.tolist(),
        ladder=ladder,
        mean=float(np.mean(values)),
        minimum=float(np.min(values)),
        score=float(np.mean(values) + 0.25 * np.min(values)),
        values=values,
        infeasible=infeasible,
    )


def _eval_job(job: dict) -> dict:
    return _evaluate_event(job["event"], job["ladder"], job["kind"])


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    seeds = [
        logits_from_reserves([8.0, 8.0, 4.0, 1.0]),
        logits_from_reserves([10.0, 6.0, 3.0, 0.0]),
        logits_from_reserves([12.0, 8.0, 4.0, 1.0]),
        logits_from_reserves([6.0, 6.0, 6.0, 6.0]),
        logits_from_reserves([8.0, 8.0, 8.0, 8.0]),
    ]
    candidates = [
        dict(candidate=f"seed_{i}", logits=value.tolist())
        for i, value in enumerate(seeds)
    ]
    for index in range(9):
        candidates.append(
            dict(candidate=f"random_{index}", logits=rng.normal(0.0, 1.2, 5).tolist())
        )
    stage1_jobs = [
        dict(**candidate, events=TRAIN_EVENTS) for candidate in candidates
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stage1 = list(pool.map(_candidate_job, stage1_jobs))
    stage1.sort(key=lambda item: item["score"], reverse=True)
    local_jobs = []
    for rank, best in enumerate(stage1[:3]):
        center = np.asarray(best["logits"], dtype=float)
        for offset in range(2):
            local_jobs.append(
                dict(
                    candidate=f"local_{rank}_{offset}",
                    logits=(center + rng.normal(0.0, 0.6, 5)).tolist(),
                    events=TRAIN_EVENTS,
                )
            )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        local = list(pool.map(_candidate_job, local_jobs))
    all_candidates = stage1 + local
    all_candidates.sort(key=lambda item: item["score"], reverse=True)
    candidate_frame = pd.DataFrame(
        [
            {
                "candidate": item["candidate"],
                "logits_json": json.dumps(item["logits"]),
                "ladder_json": json.dumps(item["ladder"]),
                "train_mean": item["mean"],
                "train_min": item["minimum"],
                "train_score": item["score"],
                "train_values_json": json.dumps(item["values"]),
                "infeasible": item["infeasible"],
            }
            for item in all_candidates
        ]
    )
    candidate_frame.to_csv(OUT / "v24_candidates.csv", index=False)

    validation_jobs = [
        dict(candidate=item["candidate"], logits=item["logits"], events=VALID_EVENTS)
        for item in all_candidates[:3]
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        validation = list(pool.map(_candidate_job, validation_jobs))
    validation.sort(key=lambda item: item["score"], reverse=True)
    validation_frame = pd.DataFrame(
        [
            {
                "candidate": item["candidate"],
                "ladder_json": json.dumps(item["ladder"]),
                "validation_mean": item["mean"],
                "validation_min": item["minimum"],
                "validation_score": item["score"],
                "validation_values_json": json.dumps(item["values"]),
            }
            for item in validation
        ]
    )
    validation_frame.to_csv(OUT / "v24_validation.csv", index=False)
    chosen = validation[0]

    controllers = {
        "continuous": curve_from_logits(np.asarray(chosen["logits"])),
        "grid4": GRID4,
        "audit": AUDIT,
        "scalar_R8": SCALAR_R8,
    }
    test_jobs = [
        dict(event=event, ladder=ladder, kind=kind)
        for name, ladder in controllers.items()
        for kind in ("hand", "learned")
        for event in TEST_EVENTS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        test_rows = list(pool.map(_eval_job, test_jobs))
    test_frame = pd.DataFrame(test_rows)
    test_frame["controller"] = [
        next(
            name
            for name, ladder in controllers.items()
            if json.loads(row.ladder_json) == [[float(a), float(b)] for a, b in ladder]
        )
        for row in test_frame.itertuples(index=False)
    ]
    test_frame.to_csv(OUT / "v24_test.csv", index=False)
    summary = (
        test_frame.groupby(["controller", "kind"])
        .agg(
            stress_total=(
                "incremental_battery_aud",
                lambda values: float(
                    values[test_frame.loc[values.index, "event"].isin(STRESS_EVENTS)].sum()
                ),
            ),
            calm_total=(
                "incremental_battery_aud",
                lambda values: float(
                    values[~test_frame.loc[values.index, "event"].isin(STRESS_EVENTS)].sum()
                ),
            ),
            mean=("incremental_battery_aud", "mean"),
            worst=("incremental_battery_aud", "min"),
            infeasible=("infeasible_intervals", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "v24_summary.csv", index=False)
    payload = dict(
        thresholds=THRESHOLDS,
        train_events=TRAIN_EVENTS,
        validation_events=VALID_EVENTS,
        test_events=TEST_EVENTS,
        chosen_candidate=chosen["candidate"],
        chosen_logits=chosen["logits"],
        chosen_curve=chosen["ladder"],
        validation=validation_frame.to_dict("records"),
        summary=summary.to_dict("records"),
        total_infeasible=int(test_frame.infeasible_intervals.sum()),
    )
    (OUT / "v24_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
