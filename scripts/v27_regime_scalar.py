"""V27 scalar reference returns on the regime-diverse validation block."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
VALIDATION = (
    "v27_val_2025_02_short",
    "v27_val_2025_03_cluster",
    "v27_val_2025_04_short",
    "v27_val_2025_05_long",
    "v27_val_2025_06_long_highopp",
    "v27_val_2025_10_single20k",
    "sep_2025",
)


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
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(_job, VALIDATION))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v27_regime_scalar.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
