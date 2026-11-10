"""V30: empirical representation gap between reserve ladders and value models.

At sampled states, compute the reserve-dual step s_b = sum_{tau > p_b} mu_tau
over the active generation bands of a ladder bid.  A nonzero range across active
bands means no state-only continuation value can reproduce the first-order
conditions at that state (Proposition 1 of docs/v30_advantage_equivalence.md).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v25_common import _controller_bid, battery, load_event
from v29_sa1_replication import _register as _register_sa1

OUT = Path(__file__).resolve().parents[1] / "reports/v30"
EVENTS = ["jan_2026", "v27_val_2024_05_long_highopp", "sa1_test_2026_01_26"]
LADDERS = {
    "4_4_4_0": [[350.0, 4.0], [1500.0, 4.0], [5000.0, 4.0], [15000.0, 0.0]],
    "6_4_2_0": [[350.0, 6.0], [1500.0, 4.0], [5000.0, 2.0], [15000.0, 0.0]],
    "12_8_4_0": [[350.0, 12.0], [1500.0, 8.0], [5000.0, 4.0], [15000.0, 0.0]],
}
ENERGIES = (4.0, 8.0, 12.0, 16.0)
STRIDE = 40


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _register_sa1()
    frame, start, _, _, _ = load_event(job["event"])
    controller = dict(
        name=job["ladder_name"],
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        ladder=job["ladder_values"],
        reserve_mwh=0.0,
        beta_cvar=0.05,
    )
    diag: dict = {}
    bid = _controller_bid(
        controller, frame, start + job["offset"], job["energy"], battery(), 20300.0, diag=diag
    )
    duals = {
        float(item["threshold"]): float(item["shadow_price_aud_mwh"])
        for item in diag.get("reserve_duals", [])
    }
    active = [band for band in bid.generation_bands if band.mw > 1e-4]
    steps = [
        sum(mu for tau, mu in duals.items() if tau > float(band.price_aud_mwh) + 1e-9)
        for band in active
    ]
    return dict(
        event=job["event"],
        ladder=job["ladder_name"],
        offset=job["offset"],
        energy=job["energy"],
        n_active=len(active),
        step_range=float(max(steps) - min(steps)) if steps else 0.0,
        positive_duals=sum(1 for value in duals.values() if value > 1e-9),
    )


def main(workers: int = 6) -> None:
    _register_sa1()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for event in EVENTS:
        _, _, steps, _, _ = load_event(event)
        for offset in range(0, steps, STRIDE):
            for energy in ENERGIES:
                for name, ladder in LADDERS.items():
                    jobs.append(
                        dict(
                            event=event,
                            ladder_name=name,
                            ladder_values=ladder,
                            offset=offset,
                            energy=energy,
                        )
                    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_job, jobs))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v30_representation_gap.csv", index=False)
    summary = (
        frame.groupby(["event", "ladder"])
        .agg(
            n=("step_range", "size"),
            nonzero_fraction=("step_range", lambda x: float((x > 1e-9).mean())),
            mean_range=("step_range", "mean"),
            max_range=("step_range", "max"),
            multi_dual_fraction=("positive_duals", lambda x: float((x >= 2).mean())),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "v30_representation_gap_summary.csv", index=False)
    payload = dict(
        events=EVENTS,
        ladders=list(LADDERS),
        energies=list(ENERGIES),
        stride=STRIDE,
        summary=summary.to_dict("records"),
        overall_nonzero_fraction=float((frame.step_range > 1e-9).mean()),
        note=(
            "step_range > 0 means the reserve-dual step differs across active "
            "bid bands; a state-only value model cannot reproduce the first-order "
            "conditions at that state."
        ),
    )
    (OUT / "v30_representation_gap.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))
    print("overall nonzero fraction", round(payload["overall_nonzero_fraction"], 3))


if __name__ == "__main__":
    main()
