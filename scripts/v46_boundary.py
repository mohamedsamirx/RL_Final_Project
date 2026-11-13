"""V46 boundary test: how close is the slope -4.0 rule to a cliff?

The adversarial review found that the selected slope sits one grid point
before a single-event cliff: ``v27_val_2025_06_long_highopp`` gains about
+154 AUD at slope -4.0 and loses about 270 AUD at -5.0.  This script maps the
neighbourhood at quarter-point resolution on all 14 events.

The rule is the same SOC-release control:

    R(E) = clip(16 + slope * max(0, E - 16), 0, 20)

slope = -4.0 empties the reserve exactly at E=20.  slopes below -4.0 saturate
at zero before full charge; slopes above -4.0 leave reserve at full charge.
The script reports where the policy stops dominating the scalar R=16 baseline
on both the five-event panel and the nine-event complement.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import evaluate_event
from v46_reserve_sweep import (
    BASE,
    EVENTS,
    EVENTS_ALL14,
    EVENTS_COMPLEMENT9,
    paired_stats,
    rule_reserve,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v46"
SLOPES = [-1.0, -2.0, -3.0, -3.5, -3.75, -4.0, -4.25, -4.5, -4.75, -5.0]


def controller(slope: float) -> dict:
    return dict(
        BASE,
        reserve_mwh=rule_reserve,
        _rule=dict(kind="soc_linear_floor", base=16.0, slope=slope, e_ref=16.0),
    )


def run_one(task: tuple[str, float | None]) -> dict:
    event, slope = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    name = "scalar_r16" if slope is None else f"slope{slope:+.2f}"
    ctrl = dict(BASE, reserve_mwh=16.0) if slope is None else controller(slope)
    row, daily, _ = evaluate_event(event, ctrl)
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["event"] = event
    daily["controller"] = name
    return dict(
        event=event,
        controller=name,
        slope=0.0 if slope is None else slope,
        revenue=float(row["incremental_battery_aud"]),
        spike=float(row["spike_revenue_aud"]),
        cycles=float(row["cycles_efc"]),
        final_energy=float(row["final_energy_mwh"]),
        infeasible=int(row["infeasible_intervals"]),
        daily=daily[[
            "event", "controller", "date", "total_aud", "operating_aud",
            "terminal_adjustment_aud",
        ]].to_dict("records"),
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    event_path = OUT / "v46_boundary_events.csv"
    day_path = OUT / "v46_boundary_days.csv"
    if args.reuse and event_path.exists() and day_path.exists():
        events = pd.read_csv(event_path)
        days = pd.read_csv(day_path)
        days["date"] = pd.to_datetime(days["date"])
    else:
        tasks = [
            (event, slope)
            for slope in [None, *SLOPES]
            for event in EVENTS_ALL14
        ]
        rows, day_rows = [], []
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_one, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                day_rows.extend(result.pop("daily"))
                rows.append(result)
                print(
                    f"[{index:3d}/{len(tasks)}] {result['event']:38s} "
                    f"{result['controller']:10s} {result['revenue']:10.1f}",
                    flush=True,
                )
        events = pd.DataFrame(rows).sort_values(["event", "controller"])
        days = pd.DataFrame(day_rows)
        days["date"] = pd.to_datetime(days["date"])
        events.to_csv(event_path, index=False)
        days.to_csv(day_path, index=False)

    pivot = events.pivot(index="event", columns="controller", values="revenue")
    base = pivot["scalar_r16"]
    day_pivot = days.pivot_table(
        index=["event", "date"], columns="controller", values="total_aud"
    )
    summary = []
    for slope in SLOPES:
        name = f"slope{slope:+.2f}"
        gain = pivot[name] - base
        dgain = day_pivot[name] - day_pivot["scalar_r16"]
        stats = paired_stats(dgain)
        summary.append(
            dict(
                slope=slope,
                controller=name,
                panel5_mean_gain=float(gain[gain.index.isin(EVENTS)].mean()),
                panel5_min_gain=float(gain[gain.index.isin(EVENTS)].min()),
                panel5_wins=int((gain[gain.index.isin(EVENTS)] > 0).sum()),
                complement9_mean_gain=float(
                    gain[gain.index.isin(EVENTS_COMPLEMENT9)].mean()
                ),
                complement9_min_gain=float(
                    gain[gain.index.isin(EVENTS_COMPLEMENT9)].min()
                ),
                complement9_wins=int(
                    (gain[gain.index.isin(EVENTS_COMPLEMENT9)] > 0).sum()
                ),
                **stats,
            )
        )
    summary_frame = pd.DataFrame(summary).sort_values("slope", ascending=False)
    summary_frame.to_csv(OUT / "v46_boundary_summary.csv", index=False)

    # Locate the cliff event and the slope where each panel first loses.
    per_event = pivot.sub(base, axis=0).drop(columns=["scalar_r16"])
    cliff = {}
    for panel_name, panel_events in (("panel5", EVENTS), ("complement9", EVENTS_COMPLEMENT9)):
        part = per_event.loc[panel_events]
        first_loss = None
        for slope in sorted(SLOPES, reverse=True):
            name = f"slope{slope:+.2f}"
            if (part[name] <= 0.0).any():
                first_loss = slope
                break
        cliff[panel_name] = dict(
            first_nonpositive_slope=first_loss,
            worst_event=(
                None
                if first_loss is None
                else str((part[f"slope{first_loss:+.2f}"]).idxmin())
            ),
            worst_gain=(
                None
                if first_loss is None
                else float(part[f"slope{first_loss:+.2f}"].min())
            ),
        )

    payload = dict(
        rule_family="R(E)=clip(16+slope*max(0,E-16),0,20) at threshold 5000",
        slopes=SLOPES,
        events=EVENTS_ALL14,
        summary=summary_frame.to_dict("records"),
        per_event_gains=per_event.to_dict("index"),
        cliff=cliff,
        conclusion=(
            "Boundary audit: slope -4.0 is the most aggressive member of the "
            "family that still empties at full charge. More negative slopes "
            "saturate at zero earlier and are not supported out-of-sample. "
            "The cliff is reported rather than hidden; it is a limitation of "
            "the selected policy, not evidence of a broader gain."
        ),
        caveats=(
            "Reused V27 validation panel; the slope was selected on five "
            "events, so the complement is out-of-sample only with respect to "
            "parameter selection. No fresh holdout and no FWER claim."
        ),
    )
    (OUT / "v46_boundary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary_frame.to_string(index=False))
    print(json.dumps(cliff, indent=2))
    print(f"seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
