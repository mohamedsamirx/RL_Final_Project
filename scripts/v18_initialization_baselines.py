"""V18 initialization-matched baselines across the six frozen regimes.

The V17 random baseline used seeds 942-946, not the initial parameters from
which seeds 42-46 actually started.  This script:
1. reconstructs and saves the exact initial critic for each training seed;
2. evaluates initial critics, the old mismatched random critics, and the
   deterministic heuristic on all six regimes;
3. computes per-seed training deltas for the frozen V17 checkpoints on the
   two V17 evaluation weeks.
"""

from __future__ import annotations

import json

import pandas as pd
import torch

from v18_evaluation_core import (
    ROOT,
    SIX_REGIMES,
    evaluate_jobs,
    make_initial_critic,
)

OUT = ROOT / "reports/v18_validation/initialization"
CKPT_DIR = OUT / "initial_checkpoints"
SEEDS = [42, 43, 44, 45, 46]
METHODS = {
    "bellman_only": "Method A: Bellman Regression Only",
    "decision_only": "Method B: Decision Loss Only",
    "combined": "Method C: Combined Grounded Loss",
}


def save_initial_checkpoints() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        path = CKPT_DIR / f"critic_initial_seed_{seed}.pt"
        if path.exists():
            continue
        model = make_initial_critic(seed, torch.device("cpu"))
        torch.save(model.state_dict(), path)


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    save_initial_checkpoints()

    jobs = []
    for regime in SIX_REGIMES:
        for seed in SEEDS:
            jobs.append(dict(model="init", seed=seed, regime=regime, method="Initial critic (matched)"))
            jobs.append(dict(model="random", seed=seed, regime=regime, method="Random critic (mismatched seeds 942-946)"))
        jobs.append(dict(model="heuristic", seed=0, regime=regime, method="Calibrated SOC Heuristic"))

    frame = evaluate_jobs(jobs, workers=workers)
    frame.to_csv(OUT / "initialization_benchmark.csv", index=False)

    # Training deltas on the two V17 weeks.
    v17 = pd.read_csv(ROOT / "reports/v17_training_study/ablation_benchmark_results.csv")
    init = frame[frame.method == "Initial critic (matched)"].copy()
    init_lookup = {
        (int(row.seed), row.regime): row
        for row in init.itertuples(index=False)
    }
    delta_rows = []
    for mode, label in METHODS.items():
        trained = v17[v17.method == label].sort_values("seed")
        for row in trained.itertuples(index=False):
            seed = int(row.seed)
            for regime, column in [("dec_2025", "dec_incremental_aud"), ("jul_2025", "jul_incremental_aud")]:
                base = init_lookup[(seed, regime)]
                delta_rows.append(
                    dict(
                        method=mode,
                        seed=seed,
                        regime=regime,
                        trained_incremental_aud=float(getattr(row, column)),
                        initial_incremental_aud=float(base.incremental_battery_aud),
                        delta_incremental_aud=float(getattr(row, column) - base.incremental_battery_aud),
                        trained_net_aud=float(row.dec_total_rev_aud if regime == "dec_2025" else row.jul_total_rev_aud),
                        initial_net_aud=float(base.net_val_aud),
                        delta_net_aud=float((row.dec_total_rev_aud if regime == "dec_2025" else row.jul_total_rev_aud) - base.net_val_aud),
                    )
                )
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(OUT / "training_deltas.csv", index=False)

    summary = {"seeds": SEEDS, "methods": {}}
    for mode in METHODS:
        sub = deltas[deltas.method == mode]
        combined = (
            sub.groupby("seed")[["delta_incremental_aud", "delta_net_aud"]].sum()
        )
        summary["methods"][mode] = dict(
            n_seeds=int(len(combined)),
            mean_delta_incremental_aud=float(combined.delta_incremental_aud.mean()),
            std_delta_incremental_aud=float(combined.delta_incremental_aud.std(ddof=1)),
            positive_seeds=int((combined.delta_incremental_aud > 0).sum()),
            mean_delta_net_aud=float(combined.delta_net_aud.mean()),
            std_delta_net_aud=float(combined.delta_net_aud.std(ddof=1)),
        )

    # Initialization noise: matched initial vs mismatched random.
    init_agg = (
        frame[frame.method == "Initial critic (matched)"]
        .groupby("seed")["incremental_battery_aud"]
        .sum()
    )
    rand_agg = (
        frame[frame.method == "Random critic (mismatched seeds 942-946)"]
        .groupby("seed")["incremental_battery_aud"]
        .sum()
    )
    summary["initialization_noise"] = dict(
        matched_initial_six_regime_mean_aud=float(init_agg.mean()),
        matched_initial_six_regime_std_aud=float(init_agg.std(ddof=1)),
        mismatched_random_six_regime_mean_aud=float(rand_agg.mean()),
        mismatched_random_six_regime_std_aud=float(rand_agg.std(ddof=1)),
        mean_matched_minus_random_aud=float((init_agg - rand_agg).mean()),
        matched_vs_random_positive_seeds=int(((init_agg - rand_agg) > 0).sum()),
    )

    # Per-regime means, for the report.
    summary["regime_means"] = {}
    for regime in SIX_REGIMES:
        sub = frame[frame.regime == regime]
        summary["regime_means"][regime] = {
            method: float(group.incremental_battery_aud.mean())
            for method, group in sub.groupby("method")
        }

    (OUT / "initialization_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
