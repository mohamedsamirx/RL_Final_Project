"""V29: SA1 out-of-region replication of the ten-event protocol."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from v25_common import EVENTS, EVENT_EXPOSURE, EVENT_REGIME, evaluate_event
from v26_factorial import _pool

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v29"
VALIDATION = [
    "sa1_val_2024_02_21",
    "sa1_val_2024_07_28",
    "sa1_val_2024_08_05",
    "sa1_val_2024_08_06",
    "sa1_val_2024_09_23",
    "sa1_val_2025_02_12",
    "sa1_val_2025_06_12",
    "sa1_val_2025_06_26",
    "sa1_val_2025_04_calm",
]
TEST = [
    "sa1_test_2026_01_06",
    "sa1_test_2026_01_18",
    "sa1_test_2026_01_26",
    "sa1_test_2026_02_07",
    "sa1_test_2026_06_22",
    "sa1_test_2026_07_08",
    "sa1_test_2026_03_calm",
    "sa1_test_2026_05_calm",
]


def _register() -> None:
    starts = {
        "sa1_val_2024_02_21": "2024-02-20",
        "sa1_val_2024_07_28": "2024-07-25",
        "sa1_val_2024_08_05": "2024-08-04",
        "sa1_val_2024_08_06": "2024-08-05",
        "sa1_val_2024_09_23": "2024-09-22",
        "sa1_val_2025_02_12": "2025-02-11",
        "sa1_val_2025_06_12": "2025-06-11",
        "sa1_val_2025_06_26": "2025-06-23",
        "sa1_val_2025_04_calm": "2025-04-07",
        "sa1_test_2026_01_06": "2026-01-05",
        "sa1_test_2026_01_18": "2026-01-17",
        "sa1_test_2026_01_26": "2026-01-25",
        "sa1_test_2026_02_07": "2026-02-06",
        "sa1_test_2026_06_22": "2026-06-21",
        "sa1_test_2026_07_08": "2026-07-07",
        "sa1_test_2026_03_calm": "2026-03-01",
        "sa1_test_2026_05_calm": "2026-05-01",
    }
    for name, start in starts.items():
        EVENTS[name] = dict(
            path=f"data/expanded/{name}/market.csv",
            start=start,
            steps=2016,
            role="v29_sa1",
            label=name,
        )
        EVENT_REGIME[name] = "calm" if "calm" in name else "stress"
        EVENT_EXPOSURE[name] = "V29 SA1 out-of-region replication"


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    row, _, _ = evaluate_event(job["event"], job["controller"], collect_diagnostics=False)
    return dict(
        controller=job["name"],
        event=job["event"],
        revenue=float(row["incremental_battery_aud"]),
        infeasible=int(row["infeasible_intervals"]),
    )


def main(workers: int = 6) -> None:
    _register()
    OUT.mkdir(parents=True, exist_ok=True)
    pool = _pool({})
    controllers = [
        dict(
            name=candidate["candidate"],
            kind="lp",
            value="hand",
            base_value=110.0,
            scarcity_value=40.0,
            ladder=candidate["ladder"],
            reserve_mwh=0.0,
            beta_cvar=0.05,
        )
        for candidate in pool
    ]
    controllers.append(
        dict(
            name="scalar",
            kind="lp",
            value="hand",
            base_value=110.0,
            scarcity_value=40.0,
            ladder=None,
            reserve_mwh=16.0,
            beta_cvar=0.05,
        )
    )
    events = [*VALIDATION, *TEST]
    jobs = [
        dict(name=controller["name"], event=event, controller=controller)
        for controller in controllers
        for event in events
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        raw = pd.DataFrame(list(executor.map(_job, jobs)))
    raw.to_csv(OUT / "v29_sa1_returns.csv", index=False)
    pivot = raw.pivot(index="controller", columns="event", values="revenue")
    validation = pivot[VALIDATION]
    test = pivot[TEST]
    scalar_validation = validation.loc["scalar"]
    scalar_test = test.loc["scalar"]
    norm = validation.div(scalar_validation, axis=1)
    scores = norm.mean(axis=1) + 0.25 * norm.min(axis=1)
    selected = str(scores.idxmax())
    rho, p = spearmanr(scores, test.mean(axis=1))
    rows = []
    for name in scores.index:
        rows.append(
            dict(
                controller=name,
                score=float(scores[name]),
                test_mean=float(test.loc[name].mean()),
                test_gain_scalar=float((test.loc[name] - scalar_test).mean()),
            )
        )
    table = pd.DataFrame(rows).sort_values("test_mean", ascending=False)
    table.to_csv(OUT / "v29_sa1_selection.csv", index=False)
    payload = dict(
        region="SA1",
        validation=VALIDATION,
        test=TEST,
        selected=selected,
        selected_score=float(scores[selected]),
        selected_test_mean=float(test.loc[selected].mean()),
        selected_test_gain=float((test.loc[selected] - scalar_test).mean()),
        scalar_test_mean=float(scalar_test.mean()),
        rank_rho=float(rho),
        rank_p=float(p),
        best_test=str(test.mean(axis=1).idxmax()),
        best_test_mean=float(test.mean(axis=1).max()),
        table=table.to_dict("records"),
    )
    (OUT / "v29_sa1_selection.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("selected", "selected_test_mean", "selected_test_gain", "rank_rho", "best_test")}, indent=2))
    print(table.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
