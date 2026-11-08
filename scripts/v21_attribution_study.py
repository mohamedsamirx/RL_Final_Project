"""V21 learning-versus-optimization attribution study.

Same battery, six-band action space, dates and reserve constraint.  The four
axes are:

1. fixed price threshold + reserve (rule, no optimization, no learning);
2. scenario LP + hand-designed concave inventory value + reserve;
3. scenario LP + learned concave critic + reserve;
4. learned critic without reserve.

The comparison separates the reserve constraint, the scenario optimization,
and the learned value function.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.baseline_bids import fixed_threshold_bid, heuristic_value_bid
from solar_bidding.dab_net_v2 import ConcaveValueCritic

from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_stress_regime, evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v21_attribution"
SEEDS = [42, 43, 44, 45, 46]
WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
STRESS_WINDOWS = {"oct_stress_2026", "jun_stress_2025"}
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)

CONTROLLERS = {
    "fixed_threshold_R0": dict(kind="fixed", reserve=0.0),
    "fixed_threshold_R6": dict(kind="fixed", reserve=6.0),
    "heuristic_value_R0": dict(kind="heuristic", reserve=0.0),
    "heuristic_value_R6": dict(kind="heuristic", reserve=6.0),
    "learned_critic_R0": dict(kind="learned", reserve=0.0),
    "learned_critic_R6": dict(kind="learned", reserve=6.0),
}


def _battery():
    from solar_bidding.model import Battery

    return Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )


def _worker(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    kind = job["kind"]
    reserve = float(job["reserve"])
    critic = None
    bid_builder = None
    if kind == "learned":
        critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
        critic.load_state_dict(
            torch.load(job["path"], map_location=device, weights_only=False)
        )
        critic.eval()
    elif kind == "fixed":
        def bid_builder(frame, t, energy, battery, cap):
            return fixed_threshold_bid(
                frame, t, energy, battery, cap, reserve_mwh=reserve
            )
    elif kind == "heuristic":
        def bid_builder(frame, t, energy, battery, cap):
            return heuristic_value_bid(
                frame, t, energy, battery, cap, reserve_mwh=reserve
            )
    else:
        raise ValueError(kind)

    entry = REGIMES[job["window"]]
    if job["window"] in STRESS_WINDOWS:
        result = evaluate_stress_regime(
            critic,
            job["window"],
            device,
            threshold=5000.0,
            reserve_mwh=reserve if kind == "learned" else 0.0,
            p_d_grid=GRID6 if kind == "learned" else None,
            bid_builder=bid_builder,
        )
        result["incremental_battery_aud"] = result["policy_incremental_battery_aud"]
        result["cycles_efc"] = result["policy_cycles_efc"]
    else:
        frame = load_frame(job["window"])
        mark = terminal_mark(frame, job["window"])
        summary, _ = evaluate_with_trajectory(
            critic,
            frame,
            entry["start"],
            entry["steps"],
            _battery(),
            device,
            terminal=mark,
            reserve_mwh=reserve if kind == "learned" else 0.0,
            p_d_grid=GRID6 if kind == "learned" else None,
            bid_builder=bid_builder,
        )
        result = summary
        result["battery_capture_ratio"] = np.nan
        result["hybrid_capture_ratio"] = np.nan
        result["soc_before_first_spike_mwh"] = np.nan
        result["missed_spike_intervals"] = np.nan
    result.update(job)
    return result


def _paired(frame: pd.DataFrame, a: str, b: str, window: str, metric: str) -> dict:
    left = frame[(frame.controller == a) & (frame.window == window)].sort_values("seed")[metric].to_numpy()
    right = frame[(frame.controller == b) & (frame.window == window)].sort_values("seed")[metric].to_numpy()
    if len(left) == 1 and len(right) > 1:
        left = np.repeat(left, len(right))
    elif len(right) == 1 and len(left) > 1:
        right = np.repeat(right, len(left))
    diff = left - right
    n = len(diff)
    from scipy import stats

    crit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
    se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return dict(
        controller_a=a,
        controller_b=b,
        window=window,
        metric=metric,
        mean=float(np.mean(diff)),
        std=float(np.std(diff, ddof=1)) if n > 1 else 0.0,
        ci95_low=float(np.mean(diff) - crit * se),
        ci95_high=float(np.mean(diff) + crit * se),
        positive_seeds=int((diff > 0).sum()),
        per_seed=diff.tolist(),
    )


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for controller, config in CONTROLLERS.items():
        seeds = SEEDS if config["kind"] == "learned" else [0]
        for seed in seeds:
            path = None
            if config["kind"] == "learned":
                path = str(
                    ROOT
                    / f"reports/v19_stress_dfl/checkpoints/qp_grid6_seed_{seed}.pt"
                )
            for window in WINDOWS:
                jobs.append(
                    dict(
                        controller=controller,
                        kind=config["kind"],
                        reserve=config["reserve"],
                        seed=seed,
                        path=path,
                        window=window,
                    )
                )
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(_worker, jobs), 1):
            rows.append(result)
            if index % 10 == 0 or index == len(jobs):
                print(f"evaluated {index}/{len(jobs)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v21_attribution.csv", index=False)

    per_window = (
        frame.groupby(["controller", "window"])
        .agg(
            mean_incremental_aud=("incremental_battery_aud", "mean"),
            std_incremental_aud=("incremental_battery_aud", "std"),
            mean_battery_capture=("battery_capture_ratio", "mean"),
            mean_hybrid_incremental=("spike_incremental_hybrid_aud", "mean"),
            mean_soc_before_spike=("soc_before_first_spike_mwh", "mean"),
            mean_missed_spikes=("missed_spike_intervals", "mean"),
            mean_cycles=("cycles_efc", "mean"),
            total_infeasible=("infeasible_intervals", "sum"),
        )
        .reset_index()
    )
    per_window.to_csv(OUT / "v21_per_window.csv", index=False)
    pivot = per_window.pivot(
        index="controller", columns="window", values="mean_incremental_aud"
    )
    summary = pd.DataFrame(index=pivot.index)
    summary["stress_gain_oct_jun"] = (
        pivot["oct_stress_2026"] + pivot["jun_stress_2025"]
    )
    summary["calm_total_dec_jul_nov"] = (
        pivot["dec_2025"] + pivot["jul_2025"] + pivot["fresh_nov_2026"]
    )
    summary["five_window_mean"] = pivot.mean(axis=1)
    summary["worst_window"] = pivot.min(axis=1)
    summary["oct_incremental"] = pivot["oct_stress_2026"]
    summary["jun_incremental"] = pivot["jun_stress_2025"]
    capture = per_window.pivot(
        index="controller", columns="window", values="mean_battery_capture"
    )
    summary["oct_battery_capture"] = capture["oct_stress_2026"]
    summary["jun_battery_capture"] = capture["jun_stress_2025"]
    summary = summary.reset_index()
    summary.to_csv(OUT / "v21_summary.csv", index=False)

    contrasts = []
    for a, b in [
        ("fixed_threshold_R6", "fixed_threshold_R0"),
        ("heuristic_value_R6", "heuristic_value_R0"),
        ("learned_critic_R6", "learned_critic_R0"),
        ("heuristic_value_R6", "fixed_threshold_R6"),
        ("learned_critic_R6", "heuristic_value_R6"),
        ("learned_critic_R6", "fixed_threshold_R6"),
    ]:
        for window in WINDOWS:
            contrasts.append(
                _paired(frame, a, b, window, "incremental_battery_aud")
            )
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame.to_csv(OUT / "v21_contrasts.csv", index=False)

    output = dict(
        seeds=SEEDS,
        windows=WINDOWS,
        controllers=list(CONTROLLERS),
        summary=summary.to_dict("records"),
        per_window=per_window.to_dict("records"),
        contrasts=contrasts,
        infeasibility=dict(
            total=int(frame.infeasible_intervals.sum()),
            by_controller=frame.groupby("controller").infeasible_intervals.sum().to_dict(),
        ),
    )
    (OUT / "v21_summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
