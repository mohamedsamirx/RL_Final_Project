"""V30: run Certified Advantage Bid Shielding (CABS) on the frozen panels.

Controllers: CABS (paired scenario advantages with scalar-baseline abstention),
scalar, and the fixed 4/4/4/0 shield.  Each NSW1 and SA1 event is evaluated
once; interval-level CABS choices are recorded so abstention can be audited.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event
from v27_regime_selection import TEST
from v28_independent10 import EVENTS as NSW_VALIDATION
from v29_sa1_replication import TEST as SA1_TEST
from v29_sa1_replication import VALIDATION as SA1_VALIDATION
from v29_sa1_replication import _register as _register_sa1

OUT = Path(__file__).resolve().parents[1] / "reports/v30"
CONTROLLERS = {
    "cabs_robust": dict(
        name="cabs_robust",
        kind="cabs",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        beta_cvar=0.05,
    ),
    "cabs_mean": dict(
        name="cabs_mean",
        kind="cabs",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        beta_cvar=0.05,
        cabs_epsilon=0.0,
        cabs_state_conditional=False,
    ),
    "scalar": dict(
        name="scalar",
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        reserve_mwh=16.0,
        ladder=None,
        beta_cvar=0.05,
    ),
    "fixed_4_4_4_0": dict(
        name="fixed_4_4_4_0",
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        ladder=[[350.0, 4.0], [1500.0, 4.0], [5000.0, 4.0], [15000.0, 0.0]],
        reserve_mwh=0.0,
        beta_cvar=0.05,
    ),
}


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _register_sa1()
    row, _, intervals = evaluate_event(
        job["event"], job["controller"], collect_diagnostics=job["diag"]
    )
    summary = dict(
        controller=job["name"],
        event=job["event"],
        panel=job["panel"],
        revenue=float(row["incremental_battery_aud"]),
        infeasible=int(row["infeasible_intervals"]),
    )
    if job["diag"] and intervals is not None:
        counts = intervals.cabs_chosen.value_counts().to_dict()
        summary["choice_counts"] = {str(k): int(v) for k, v in counts.items()}
        summary["controller"] = job["name"]
    return summary


def main(workers: int = 6) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    panels = {
        "nsw_test": list(TEST),
        "nsw_validation": list(NSW_VALIDATION),
        "sa1_test": list(SA1_TEST),
        "sa1_validation": list(SA1_VALIDATION),
    }
    for panel, events in panels.items():
        for event in events:
            for name, controller in CONTROLLERS.items():
                jobs.append(
                    dict(
                        name=name,
                        event=event,
                        panel=panel,
                        controller=controller,
                        diag=name.startswith("cabs"),
                    )
                )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_job, jobs))
    frame = pd.DataFrame(
        [{k: v for k, v in row.items() if k != "choice_counts"} for row in rows]
    )
    frame.to_csv(OUT / "v30_cabs_returns.csv", index=False)
    choices = [
        dict(
            controller=row["controller"],
            event=row["event"],
            panel=row["panel"],
            **row["choice_counts"],
        )
        for row in rows
        if "choice_counts" in row
    ]
    pd.DataFrame(choices).fillna(0).to_csv(OUT / "v30_cabs_choices.csv", index=False)
    (OUT / "v30_cabs_run.json").write_text(
        json.dumps(dict(n_jobs=len(jobs), panels={k: len(v) for k, v in panels.items()}), indent=2)
        + "\n"
    )
    pivot = frame.pivot_table(index=["panel", "event"], columns="controller", values="revenue")
    print(pivot.round(1).to_string())


if __name__ == "__main__":
    main()
