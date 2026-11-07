"""Evaluate the frozen V17 checkpoints on all six V14 regimes.

This script changes nothing about the checkpoints or the market data.  It only
measures robustness of the already-reported V17 methods outside the two V17
evaluation weeks.
"""

from __future__ import annotations

import json

import numpy as np

from v18_evaluation_core import ROOT, SIX_REGIMES, evaluate_jobs

OUT = ROOT / "reports/v18_validation/six_regime"
SEEDS = [42, 43, 44, 45, 46]
METHODS = {
    "bellman_only": "Method A: Bellman Regression Only",
    "decision_only": "Method B: Decision Loss Only",
    "combined": "Method C: Combined Grounded Loss",
}
FACTORIAL_CELLS = ["D1_C1_B0", "D1_C0_B0"]


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for mode in METHODS:
        for seed in SEEDS:
            path = ROOT / f"reports/v17_training_study/critic_{mode}_seed_{seed}.pt"
            if not path.exists():
                raise FileNotFoundError(path)
            for regime in SIX_REGIMES:
                jobs.append(
                    dict(
                        model="checkpoint",
                        path=str(path),
                        regime=regime,
                        method=mode,
                        seed=seed,
                    )
                )
    for cell in FACTORIAL_CELLS:
        for seed in SEEDS:
            path = (
                ROOT
                / f"reports/v18_validation/factorial/checkpoints/{cell}_seed_{seed}.pt"
            )
            if not path.exists():
                raise FileNotFoundError(path)
            for regime in SIX_REGIMES:
                jobs.append(
                    dict(
                        model="checkpoint",
                        path=str(path),
                        regime=regime,
                        method=f"V18 factorial {cell}",
                        seed=seed,
                    )
                )
    frame = evaluate_jobs(jobs, workers=workers)
    frame.to_csv(OUT / "v17_six_regime.csv", index=False)

    per_regime = (
        frame.groupby(["method", "regime"])
        .agg(
            mean_incremental_aud=("incremental_battery_aud", "mean"),
            std_incremental_aud=("incremental_battery_aud", "std"),
            mean_cycles=("cycles_efc", "mean"),
            mean_net_aud=("net_val_aud", "mean"),
        )
        .reset_index()
    )
    per_regime.to_csv(OUT / "v17_six_regime_by_regime.csv", index=False)

    total = (
        frame.groupby(["method", "seed"])
        .agg(
            six_regime_incremental_aud=("incremental_battery_aud", "sum"),
            six_regime_net_aud=("net_val_aud", "sum"),
            six_regime_cycles=("cycles_efc", "sum"),
        )
        .reset_index()
    )
    total.to_csv(OUT / "v17_six_regime_totals.csv", index=False)

    summary = {
        "regimes": list(SIX_REGIMES),
        "method_totals": {},
        "paired_contrasts": {},
        "per_regime": per_regime.to_dict("records"),
    }
    for mode in METHODS:
        sub = total[total.method == mode]
        summary["method_totals"][mode] = dict(
            mean_six_regime_incremental_aud=float(sub.six_regime_incremental_aud.mean()),
            std_six_regime_incremental_aud=float(sub.six_regime_incremental_aud.std(ddof=1)),
            mean_six_regime_cycles=float(sub.six_regime_cycles.mean()),
        )
    for left, right in [
        ("combined", "bellman_only"),
        ("combined", "decision_only"),
        ("decision_only", "bellman_only"),
        ("V18 factorial D1_C1_B0", "V18 factorial D1_C0_B0"),
    ]:
        a = total[total.method == left].sort_values("seed").six_regime_incremental_aud.to_numpy()
        b = total[total.method == right].sort_values("seed").six_regime_incremental_aud.to_numpy()
        diff = a - b
        n = len(diff)
        from scipy import stats

        crit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
        se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        summary["paired_contrasts"][f"{left}_minus_{right}"] = dict(
            mean=float(np.mean(diff)),
            std=float(np.std(diff, ddof=1)) if n > 1 else 0.0,
            ci95_low=float(np.mean(diff) - crit * se),
            ci95_high=float(np.mean(diff) + crit * se),
            positive_seeds=int((diff > 0).sum()),
            per_seed=diff.tolist(),
        )
    (OUT / "v17_six_regime_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
