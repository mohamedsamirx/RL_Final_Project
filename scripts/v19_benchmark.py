"""V19 five-seed benchmark: stress reserve versus no reserve.

Models:
- frozen V17 Method C and V18 factorial C1_B0 baselines (5 seeds each);
- V19 stress_base: 5-band grid, no reserve;
- V19 qp_grid6: 6-band spike grid, no reserve (isolates the extra band);
- V19 qp_reserve4 / qp_reserve6: 6-band grid with a 4/6 MWh carve-out.

Windows:
- real October 2026 NEM stress (10 and 12 October events);
- December 2025 and July 2025 development weeks;
- untouched November 2026 calm window.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.dab_net import extract_causal_features
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.model import Battery
from solar_bidding.stress import StressGenerator, stress_summary

from train_differentiable_hypograph_critic import load_training_data
from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_stress_regime, evaluate_with_trajectory
from v19_stress_dfl import VARIANTS, train_v19

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v19_stress_dfl"
SEEDS = [42, 43, 44, 45, 46]
WINDOWS = ["oct_stress_2026", "dec_2025", "jul_2025", "fresh_nov_2026"]
BENCHMARK_VARIANTS = ["stress_base", "qp_grid6", "qp_reserve4", "qp_reserve6"]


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
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
    critic.load_state_dict(
        torch.load(job["path"], map_location=device, weights_only=False)
    )
    critic.eval()
    regime = job["regime"]
    entry = REGIMES[regime]
    if regime == "oct_stress_2026":
        result = evaluate_stress_regime(
            critic,
            regime,
            device,
            threshold=5000.0,
            reserve_mwh=job["reserve_mwh"],
            p_d_grid=job["p_d_grid"],
        )
        result["incremental_battery_aud"] = result["policy_incremental_battery_aud"]
        result["cycles_efc"] = result["policy_cycles_efc"]
        result["net_val_aud"] = result["policy_net_val_aud"]
        return dict(job, **result)
    frame = load_frame(regime)
    mark = terminal_mark(frame, regime)
    summary, _trajectory = evaluate_with_trajectory(
        critic,
        frame,
        entry["start"],
        entry["steps"],
        _battery(),
        device,
        terminal=mark,
        reserve_mwh=job["reserve_mwh"],
        p_d_grid=job["p_d_grid"],
    )
    return dict(job, **summary)


def _paired(frame: pd.DataFrame, a: str, b: str, metric: str, window: str) -> dict:
    left = (
        frame[(frame.model == a) & (frame.regime == window)]
        .sort_values("seed")[metric]
        .to_numpy()
    )
    right = (
        frame[(frame.model == b) & (frame.regime == window)]
        .sort_values("seed")[metric]
        .to_numpy()
    )
    diff = left - right
    n = len(diff)
    from scipy import stats

    crit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
    se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return dict(
        model_a=a,
        model_b=b,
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
    device = torch.device("cpu")
    torch.set_num_threads(1)
    historical = load_training_data()
    generator = StressGenerator(historical)
    stress = generator.generate(
        56, seed=20261107, spike_probability=0.35, magnitude_scale=1.2
    )
    combined = pd.concat([historical, stress], ignore_index=True)
    feats = np.stack(
        [extract_causal_features(combined, t) for t in range(len(combined))]
    )
    prices = combined.RRP.to_numpy(dtype=np.float32)

    (OUT / "stress_data_summary.json").write_text(
        json.dumps(
            dict(
                historical=stress_summary(historical, "historical"),
                synthetic=stress_summary(stress, "synthetic"),
                generator=dict(
                    tail_threshold=generator.tail.threshold,
                    tail_shape=generator.tail.shape,
                    tail_scale=generator.tail.scale,
                    n_exceedances=generator.tail.n_exceedances,
                ),
            ),
            indent=2,
        )
        + "\n"
    )

    # 1. Train/load V19 variants.
    models = []
    for name in BENCHMARK_VARIANTS:
        config = VARIANTS[name]
        for seed in SEEDS:
            path = OUT / "checkpoints" / f"{name}_seed_{seed}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                critic, history, kkt = train_v19(
                    combined,
                    feats,
                    prices,
                    _battery(),
                    device,
                    seed=seed,
                    epochs=30,
                    **config,
                )
                torch.save(critic.state_dict(), path)
                history.to_csv(
                    OUT / f"training_curve_{name}_seed_{seed}.csv", index=False
                )
                print(
                    f"trained {name} seed {seed}, kkt failures {kkt}", flush=True
                )
            else:
                print(f"loaded {name} seed {seed}", flush=True)
            models.append(
                dict(
                    model=name,
                    seed=seed,
                    path=str(path),
                    reserve_mwh=float(config.get("reserve_qp_mwh", 0.0)),
                    p_d_grid=config.get("p_d_grid"),
                )
            )

    # Frozen baselines.
    for seed in SEEDS:
        models.append(
            dict(
                model="V17 C",
                seed=seed,
                path=str(
                    ROOT
                    / f"reports/v17_training_study/critic_combined_seed_{seed}.pt"
                ),
                reserve_mwh=0.0,
                p_d_grid=None,
            )
        )
        models.append(
            dict(
                model="V18 C1_B0",
                seed=seed,
                path=str(
                    ROOT
                    / f"reports/v18_validation/factorial/checkpoints/D1_C1_B0_seed_{seed}.pt"
                ),
                reserve_mwh=0.0,
                p_d_grid=None,
            )
        )

    # 2. Evaluate every model/window.
    jobs = []
    for model in models:
        for regime in WINDOWS:
            jobs.append(dict(model, regime=regime))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(_worker, jobs), 1):
            rows.append(result)
            if index % 10 == 0 or index == len(jobs):
                print(f"evaluated {index}/{len(jobs)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v19_benchmark.csv", index=False)

    # 3. Summaries.
    per_model_window = (
        frame.groupby(["model", "regime"])
        .agg(
            mean_incremental_aud=("incremental_battery_aud", "mean"),
            std_incremental_aud=("incremental_battery_aud", "std"),
            mean_cycles=("cycles_efc", "mean"),
        )
        .reset_index()
    )
    per_model_window.to_csv(OUT / "v19_per_model_window.csv", index=False)

    # Aggregate four-window value: stress + Dec + Jul + fresh.
    agg = (
        frame.groupby(["model", "seed"])
        .agg(
            four_window_incremental_aud=("incremental_battery_aud", "sum"),
            four_window_cycles=("cycles_efc", "sum"),
        )
        .reset_index()
    )
    agg.to_csv(OUT / "v19_four_window_totals.csv", index=False)

    contrasts = []
    for a, b in [
        ("qp_grid6", "stress_base"),
        ("qp_reserve4", "qp_grid6"),
        ("qp_reserve6", "qp_grid6"),
        ("qp_reserve4", "stress_base"),
        ("qp_reserve6", "stress_base"),
        ("qp_reserve4", "V18 C1_B0"),
        ("qp_reserve6", "V18 C1_B0"),
        ("qp_reserve4", "V17 C"),
        ("qp_reserve6", "V17 C"),
    ]:
        for window in WINDOWS:
            for metric in ["incremental_battery_aud", "spike_revenue_aud"]:
                if metric == "spike_revenue_aud" and window != "oct_stress_2026":
                    continue
                contrasts.append(_paired(frame, a, b, metric, window))
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame.to_csv(OUT / "v19_contrasts.csv", index=False)

    summary = dict(
        seeds=SEEDS,
        windows=WINDOWS,
        per_model_window=per_model_window.to_dict("records"),
        aggregate=agg.groupby("model").agg(
            mean_four_window_incremental_aud=("four_window_incremental_aud", "mean"),
            std_four_window_incremental_aud=("four_window_incremental_aud", "std"),
            mean_four_window_cycles=("four_window_cycles", "mean"),
        ).reset_index().to_dict("records"),
        contrasts=contrasts,
    )
    (OUT / "v19_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
