"""V21b: reserve-level sweep for the learning-versus-optimization attribution.

The V21 attribution compares fixed threshold, hand-designed inventory value and
learned concave critic at R=0 and R=6.  This sweep adds R=2, R=4 and R=8 with
the same battery, six-band action space, dates and evaluation code.  The
existing R=0/R=6 rows are reused from ``v21_attribution.csv`` when reporting.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from v21_attribution_study import (
    OUT,
    ROOT,
    SEEDS,
    WINDOWS,
    _worker,
)

LEVELS = [2.0, 4.0, 8.0]
KINDS = ["fixed", "heuristic", "learned"]
PREFIX = {
    "fixed": "fixed_threshold",
    "heuristic": "heuristic_value",
    "learned": "learned_critic",
}


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for level in LEVELS:
        for kind in KINDS:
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
                            controller=f"{PREFIX[kind]}_R{int(level)}",
                            kind=kind,
                            reserve=level,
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
    frame.to_csv(OUT / "v21_reserve_sweep.csv", index=False)
    print(
        f"wrote {OUT / 'v21_reserve_sweep.csv'} "
        f"({len(frame)} rows, {frame.infeasible_intervals.sum()} infeasible intervals)"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    main(workers=args.workers)
