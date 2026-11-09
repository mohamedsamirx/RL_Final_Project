"""V27 scalar reference returns for paired-difference selection."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event
from v26_common import SHIELD, TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"


def _job(event: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    controller = dict(
        name="scalar",
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        reserve_mwh=16.0,
        ladder=None,
        beta_cvar=0.05,
    )
    row, _, _ = evaluate_event(event, controller, collect_diagnostics=False)
    return dict(
        event=event,
        revenue=float(row["incremental_battery_aud"]),
        infeasible=int(row["infeasible_intervals"]),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events = list(SHIELD) + list(TEST)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(_job, events))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v27_scalar_returns.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
