"""V47: baseline-anchored boundary intervention.

The fine constant challenge selects R=15.80 as the best constant on the five
panel events.  This script asks whether adding a boundary-local release on top
of that constant improves the result, or whether the lower constant and the
SOC feedback are substitutes rather than complements.

Predeclared family (small, targeted):

* const_15.80                     R(E)=15.80
* hybrid16_s3/s4/s5               R=15.80 for E<=16; R=15.80+s(E-16) above
* shifted158_s4                   R=clip(15.80-4 max(0,E-15.80),0,20)
* base158_step16                  R=15.80 for E<=16; R=0 above 16

Selection uses the same panel-five no-loss criterion as the scalar challenge.
The complement is reported but is not a fresh holdout.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.model import DT
from v25_common import CAPACITY, battery, evaluate_event
from v46_reserve_sweep import (
    BASE,
    EVENTS,
    EVENTS_ALL14,
    EVENTS_COMPLEMENT9,
    RULE,
    paired_stats,
    rule_reserve,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v47"
_BATTERY = battery()
DELTA = _BATTERY.power_mw * DT / _BATTERY.eta_discharge
E_REF = 16.0


def hybrid_reserve(energy: float, slope: float) -> float:
    e = float(energy)
    if e <= E_REF:
        return 15.80
    if e < E_REF + DELTA:
        return float(np.clip(15.80 + slope * (e - E_REF), 0.0, CAPACITY))
    return 15.80


def shifted_reserve(energy: float) -> float:
    e = float(energy)
    return float(np.clip(15.80 - 4.0 * max(0.0, e - 15.80), 0.0, CAPACITY))


def step_reserve(energy: float) -> float:
    return 15.80 if float(energy) <= E_REF else 0.0


def controller(name: str) -> dict:
    if name == "rule":
        return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))
    if name == "const_15.80":
        return dict(BASE, reserve_mwh=15.80)
    if name == "hybrid16_s3":
        return dict(BASE, reserve_mwh=lambda fr, t, e, b, c: hybrid_reserve(e, -3.0))
    if name == "hybrid16_s4":
        return dict(BASE, reserve_mwh=lambda fr, t, e, b, c: hybrid_reserve(e, -4.0))
    if name == "hybrid16_s5":
        return dict(BASE, reserve_mwh=lambda fr, t, e, b, c: hybrid_reserve(e, -5.0))
    if name == "shifted158_s4":
        return dict(BASE, reserve_mwh=lambda fr, t, e, b, c: shifted_reserve(e))
    if name == "base158_step16":
        return dict(BASE, reserve_mwh=lambda fr, t, e, b, c: step_reserve(e))
    raise ValueError(name)


CONTROLLERS = [
    "const_15.80",
    "hybrid16_s3",
    "hybrid16_s4",
    "hybrid16_s5",
    "shifted158_s4",
    "base158_step16",
    "rule",
]


def run_one(task: tuple[str, str]) -> dict:
    event, name = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    row, daily, _ = evaluate_event(event, controller(name))
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["event"] = event
    daily["controller"] = name
    return dict(
        event=event,
        controller=name,
        revenue=float(row["incremental_battery_aud"]),
        spike=float(row["spike_revenue_aud"]),
        cycles=float(row["cycles_efc"]),
        final_energy=float(row["final_energy_mwh"]),
        infeasible=int(row["infeasible_intervals"]),
        daily=daily[["event", "controller", "date", "total_aud"]].to_dict("records"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    event_path = OUT / "v47_hybrid_events.csv"
    day_path = OUT / "v47_hybrid_days.csv"
    if args.reuse and event_path.exists() and day_path.exists():
        events = pd.read_csv(event_path)
        days = pd.read_csv(day_path)
        days["date"] = pd.to_datetime(days["date"])
    else:
        tasks = [(event, name) for event in EVENTS_ALL14 for name in CONTROLLERS]
        rows, day_rows = [], []
        start = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, task): task for task in tasks}
            for i, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                day_rows.extend(result.pop("daily"))
                rows.append(result)
                print(
                    f"[{i:3d}/{len(tasks)}] {result['event']:38s} "
                    f"{result['controller']:16s} {result['revenue']:10.1f} "
                    f"({time.time()-start:6.1f}s)",
                    flush=True,
                )
        events = pd.DataFrame(rows).sort_values(["event", "controller"])
        days = pd.DataFrame(day_rows)
        days["date"] = pd.to_datetime(days["date"])
        events.to_csv(event_path, index=False)
        days.to_csv(day_path, index=False)

    pivot = events.pivot(index="event", columns="controller", values="revenue")
    day_pivot = days.pivot_table(
        index=["event", "date"], columns="controller", values="total_aud"
    )

    def summarize(panel_events: list[str]) -> pd.DataFrame:
        base = pivot["const_15.80"]
        rows = []
        for name in CONTROLLERS:
            if name == "const_15.80":
                continue
            gain = pivot[name] - base
            part = gain[gain.index.isin(panel_events)]
            day_part = day_pivot[
                day_pivot.index.get_level_values("event").isin(panel_events)
            ]
            stats = paired_stats(day_part[name] - day_part["const_15.80"])
            rows.append(
                dict(
                    controller=name,
                    mean_gain_vs_const=float(part.mean()),
                    min_gain_vs_const=float(part.min()),
                    wins=int((part > 0).sum()),
                    losses=int((part < 0).sum()),
                    **stats,
                )
            )
        return pd.DataFrame(rows).sort_values("mean_gain_vs_const", ascending=False)

    panel = summarize(EVENTS)
    complement = summarize(EVENTS_COMPLEMENT9)
    panel.to_csv(OUT / "v47_hybrid_panel.csv", index=False)
    complement.to_csv(OUT / "v47_hybrid_complement.csv", index=False)
    feasible = panel[
        (panel.min_gain_vs_const >= 0.0) & (panel.mean_gain_vs_const > 0.0)
    ]
    selected = str(feasible.iloc[0].controller) if len(feasible) else "const_15.80"
    payload = dict(
        method="baseline-anchored boundary intervention",
        delta_mwh=float(DELTA),
        baseline="const_15.80",
        controllers=CONTROLLERS,
        panel5=panel.to_dict("records"),
        complement9=complement.to_dict("records"),
        selected=selected,
        selection_rule=(
            "best panel-five mean gain vs const_15.80 with no panel event loss"
        ),
        conclusion=(
            "If a hybrid beats const_15.80 on both panels with no event loss, "
            "the boundary intervention adds value on top of the lower constant. "
            "If not, the constant and the SOC feedback are substitutes."
        ),
        caveats=(
            "The hybrid family is small but proposed after the fine constant "
            "challenge, so the complement is exploratory, not confirmatory. "
            "The panel is reused; no fresh holdout."
        ),
    )
    (OUT / "v47_hybrid.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print("\nPanel (vs const_15.80):")
    print(panel.to_string(index=False))
    print("\nComplement (vs const_15.80):")
    print(complement.to_string(index=False))
    print(f"\nselected={selected}")


if __name__ == "__main__":
    main()
