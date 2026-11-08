"""V22: price-contingent inventory shielding (PCIS) study.

The audit's first V22 experiment: replace the single reserve with a
price-conditioned ladder of inventory floors and compare it against the scalar
reserve frontier on the same five windows.

Ladders are validated by the scenario LP.  The hand-designed and learned
controllers use the same six-band action space; no critic is retrained.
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
from v19_evaluation import evaluate_stress_regime, evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v22_pcis"
SEEDS = [42, 43, 44, 45, 46]
WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
STRESS_WINDOWS = {"oct_stress_2026", "jun_stress_2025"}

LADDERS = {
    "pcis_audit": [(500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)],
    "pcis_grid3": [(350.0, 10.0), (1500.0, 6.0), (5000.0, 3.0)],
    "pcis_grid4": [(350.0, 12.0), (1500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)],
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


def _worker(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    battery = _battery()
    kind = job["kind"]
    ladder = [tuple(item) for item in job["ladder"]]
    critic = None
    slopes = intercepts = None
    if kind == "learned":
        critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
        critic.load_state_dict(
            torch.load(job["path"], map_location=device, weights_only=False)
        )
        critic.eval()
    elif kind == "hand":
        slopes, intercepts = heuristic_value_cuts(battery)
    else:
        raise ValueError(kind)

    def bid_builder(frame, t, energy, battery, cap):
        return solve_hypograph_continuation_scenario_lp_bid(
            frame,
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

    regime = job["window"]
    if regime in STRESS_WINDOWS:
        result = evaluate_stress_regime(
            None,
            regime,
            device,
            threshold=5000.0,
            reserve_mwh=0.0,
            p_d_grid=GRID6,
            bid_builder=bid_builder,
        )
        result["incremental_battery_aud"] = result["policy_incremental_battery_aud"]
        result["cycles_efc"] = result["policy_cycles_efc"]
    else:
        frame = load_frame(regime)
        mark = terminal_mark(frame, regime)
        summary, _ = evaluate_with_trajectory(
            None,
            frame,
            REGIMES[regime]["start"],
            REGIMES[regime]["steps"],
            battery,
            device,
            terminal=mark,
            reserve_mwh=0.0,
            p_d_grid=GRID6,
            bid_builder=bid_builder,
        )
        result = summary
        result["battery_capture_ratio"] = np.nan
        result["hybrid_capture_ratio"] = np.nan
        result["spike_incremental_hybrid_aud"] = np.nan
        result["soc_before_first_spike_mwh"] = np.nan
        result["missed_spike_intervals"] = np.nan
    result.update(
        {
            "controller": job["controller"],
            "kind": kind,
            "ladder_id": job["ladder_id"],
            "ladder_json": json.dumps(ladder),
            "seed": job["seed"],
            "window": regime,
        }
    )
    return result


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ladder_id, ladder in LADDERS.items():
        for kind in ("hand", "learned"):
            seeds = SEEDS if kind == "learned" else [0]
            for seed in seeds:
                path = None
                if kind == "learned":
                    path = str(
                        ROOT
                        / f"reports/v19_stress_dfl/checkpoints/qp_grid6_seed_{seed}.pt"
                    )
                for window in WINDOWS:
                    jobs.append(
                        dict(
                            controller=f"{kind}_pcis_{ladder_id}",
                            kind=kind,
                            ladder_id=ladder_id,
                            ladder=ladder,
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
    frame.to_csv(OUT / "v22_pcis_results.csv", index=False)

    per_window = (
        frame.groupby(["controller", "kind", "ladder_id", "window"])
        .agg(
            mean_incremental_aud=("incremental_battery_aud", "mean"),
            std_incremental_aud=("incremental_battery_aud", "std"),
            mean_battery_capture=("battery_capture_ratio", "mean"),
            total_infeasible=("infeasible_intervals", "sum"),
        )
        .reset_index()
    )
    per_window.to_csv(OUT / "v22_pcis_per_window.csv", index=False)
    pivot = per_window.pivot(
        index=["controller", "kind", "ladder_id"],
        columns="window",
        values="mean_incremental_aud",
    )
    summary = pd.DataFrame(index=pivot.index)
    summary["oct_stress"] = pivot["oct_stress_2026"]
    summary["jun_stress"] = pivot["jun_stress_2025"]
    summary["stress_total"] = (
        pivot["oct_stress_2026"] + pivot["jun_stress_2025"]
    )
    summary["calm_total"] = (
        pivot["dec_2025"] + pivot["jul_2025"] + pivot["fresh_nov_2026"]
    )
    summary["five_window_mean"] = pivot.mean(axis=1)
    summary["worst_window"] = pivot.min(axis=1)
    summary["total_infeasible"] = per_window.groupby(
        ["controller", "kind", "ladder_id"]
    ).total_infeasible.sum()
    summary = summary.reset_index()
    summary.to_csv(OUT / "v22_pcis_summary.csv", index=False)

    payload = dict(
        seeds=SEEDS,
        windows=WINDOWS,
        ladders=LADDERS,
        summary=summary.to_dict("records"),
        total_infeasible=int(frame.infeasible_intervals.sum()),
    )
    (OUT / "v22_pcis_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
