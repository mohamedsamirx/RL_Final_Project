"""Evaluate pre-specified V18 variants on the untouched November 2026 window.

The fresh window was acquired and frozen before any V18 model result.  This
script does not select a hyperparameter on the fresh window: it evaluates the
frozen V17 methods, their identical initializations, and two pre-specified
factorial cells that differ only in the co-state cap at the dev-selected
shared-backbone setting (D1_C1_B0 versus D1_C0_B0).
"""

from __future__ import annotations

import json

import numpy as np

from v18_evaluation_core import ROOT, evaluate_jobs

OUT = ROOT / "reports/v18_validation/fresh_holdout"
SEEDS = [42, 43, 44, 45, 46]
V17_METHODS = {
    "bellman_only": "Method A: Bellman Regression Only",
    "decision_only": "Method B: Decision Loss Only",
    "combined": "Method C: Combined Grounded Loss",
}
FACTORIAL_CELLS = ["D1_C1_B0", "D1_C0_B0"]


def main(workers: int = 3) -> None:
    if (OUT / "fresh_holdout.csv").exists():
        raise RuntimeError(
            "Refusing to overwrite the frozen fresh holdout; evaluate the "
            "untouched window exactly once"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((ROOT / "reports/v18_validation/fresh_window_spec.json").read_text())
    if spec["status"] != "frozen_before_any_v18_model_evaluation":
        raise RuntimeError("Fresh-window protocol was not frozen before evaluation")

    jobs = []
    for mode, label in V17_METHODS.items():
        for seed in SEEDS:
            jobs.append(
                dict(
                    model="checkpoint",
                    path=str(
                        ROOT
                        / f"reports/v17_training_study/critic_{mode}_seed_{seed}.pt"
                    ),
                    regime="fresh_nov_2026",
                    method=f"V17 {label}",
                    seed=seed,
                )
            )
    for cell in FACTORIAL_CELLS:
        for seed in SEEDS:
            jobs.append(
                dict(
                    model="checkpoint",
                    path=str(
                        ROOT
                        / f"reports/v18_validation/factorial/checkpoints/{cell}_seed_{seed}.pt"
                    ),
                    regime="fresh_nov_2026",
                    method=f"V18 factorial {cell}",
                    seed=seed,
                )
            )
    for seed in SEEDS:
        jobs.append(
            dict(
                model="init",
                seed=seed,
                regime="fresh_nov_2026",
                method="Initial critic (matched)",
                seed_label=seed,
            )
        )
    jobs.append(
        dict(
            model="heuristic",
            seed=0,
            regime="fresh_nov_2026",
            method="Calibrated SOC Heuristic",
        )
    )

    frame = evaluate_jobs(jobs, workers=workers)
    # evaluate_jobs returns the job fields plus the regime result; normalize the
    # seed column for the initial-critic jobs that carried an extra label.
    frame["seed"] = frame["seed"].astype(int)
    frame.to_csv(OUT / "fresh_holdout.csv", index=False)

    summary = {"window": spec["window"], "evaluation_rows": len(frame), "methods": {}}
    for method, group in frame.groupby("method"):
        summary["methods"][method] = dict(
            n_seeds=int(len(group)),
            mean_incremental_aud=float(group.incremental_battery_aud.mean()),
            std_incremental_aud=float(group.incremental_battery_aud.std(ddof=1))
            if len(group) > 1
            else 0.0,
            mean_net_aud=float(group.net_val_aud.mean()),
            mean_cycles=float(group.cycles_efc.mean()),
            mean_cap_eff=float(group.incremental_cap_eff.mean()),
        )

    # Paired contrasts on seeds 42-46.
    def paired(a: str, b: str) -> dict:
        left = frame[frame.method == a].sort_values("seed").incremental_battery_aud.to_numpy()
        right = frame[frame.method == b].sort_values("seed").incremental_battery_aud.to_numpy()
        diff = left - right
        n = len(diff)
        from scipy import stats

        crit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
        se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        return dict(
            n=n,
            mean=float(np.mean(diff)),
            std=float(np.std(diff, ddof=1)) if n > 1 else 0.0,
            ci95_low=float(np.mean(diff) - crit * se),
            ci95_high=float(np.mean(diff) + crit * se),
            positive_seeds=int((diff > 0).sum()),
            per_seed=diff.tolist(),
        )

    summary["contrasts"] = {
        "factorial_cap_minus_nocap": paired("V18 factorial D1_C1_B0", "V18 factorial D1_C0_B0"),
        "V17_C_minus_A": paired("V17 Method C: Combined Grounded Loss", "V17 Method A: Bellman Regression Only"),
        "V17_C_minus_B": paired("V17 Method C: Combined Grounded Loss", "V17 Method B: Decision Loss Only"),
        "V17_C_minus_initial": paired("V17 Method C: Combined Grounded Loss", "Initial critic (matched)"),
    }
    (OUT / "fresh_holdout_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
