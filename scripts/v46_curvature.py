"""V46 curvature test: is the linear release the best shape?

The selected rule releases reserve linearly above 16 MWh:

    R(E) = 16 * (20 - E) / 4,  E in [16, 20].

This script holds the endpoints fixed (R=16 at E<=16, R=0 at E=20) and varies
the curvature:

    R(E) = 16 * ((20 - E) / 4) ** p          power family
    R(E) = 16 * (1 - ((E - 16) / 4) ** 2)    quadratic release
    R(E) = 16 * exp(-k * (E - 16))           exponential family

p=1 is the base rule.  p>1 keeps reserve longer near full charge and releases
it sharply near 20; p<1 releases early.  The exponential k=ln(16)/4 matches
the linear endpoints.

All candidates are causal (SOC only).  The same promotion screen as the
enhancement test applies: beat the base rule on the five panel events and the
nine complement events with no event-level loss.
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
from v46_reserve_sweep import BASE, EVENTS, EVENTS_ALL14, EVENTS_COMPLEMENT9, paired_stats

OUT = Path(__file__).resolve().parents[1] / "reports/v46"


def curvature_rule(frame, t, energy, bat, controller) -> float:
    spec = controller["_curve"]
    e = float(energy)
    e_ref = float(spec.get("e_ref", 16.0))
    capacity = float(bat.capacity_mwh)
    span = max(capacity - e_ref, 1e-9)
    frac = float(np.clip((capacity - e) / span, 0.0, 1.0))
    if spec["kind"] == "power":
        value = 16.0 * frac ** float(spec["p"])
    elif spec["kind"] == "quadratic":
        value = 16.0 * (1.0 - ((e - e_ref) / span) ** 2)
    elif spec["kind"] == "exponential":
        value = 16.0 * np.exp(-float(spec["k"]) * max(0.0, e - e_ref))
    else:
        raise ValueError(spec["kind"])
    return float(np.clip(value, 0.0, capacity))


def candidates() -> dict[str, dict]:
    out = {}
    for p in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        out[f"power_{p:g}"] = dict(
            BASE, reserve_mwh=curvature_rule,
            _curve=dict(kind="power", p=p, e_ref=16.0),
        )
    out["quadratic"] = dict(
        BASE, reserve_mwh=curvature_rule,
        _curve=dict(kind="quadratic", e_ref=16.0),
    )
    for k in (0.35, 0.52, 0.6931, 0.87, 1.04):
        out[f"exp_{k:g}"] = dict(
            BASE, reserve_mwh=curvature_rule,
            _curve=dict(kind="exponential", k=k, e_ref=16.0),
        )
    return out


def run_one(task: tuple[str, str, dict]) -> dict:
    event, name, controller = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    row, daily, _ = evaluate_event(event, controller)
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["event"] = event
    daily["controller"] = name
    return dict(
        event=event, controller=name,
        revenue=float(row["incremental_battery_aud"]),
        spike=float(row["spike_revenue_aud"]),
        cycles=float(row["cycles_efc"]),
        infeasible=int(row["infeasible_intervals"]),
        daily=daily[["event", "controller", "date", "total_aud",
                     "operating_aud"]].to_dict("records"),
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    controllers = {"scalar_r16": dict(BASE, reserve_mwh=16.0), **candidates()}
    event_path = OUT / "v46_curvature_events.csv"
    day_path = OUT / "v46_curvature_days.csv"
    if args.reuse and event_path.exists() and day_path.exists():
        events = pd.read_csv(event_path)
        days = pd.read_csv(day_path)
        days["date"] = pd.to_datetime(days["date"])
    else:
        rows, day_rows = [], []
        for label, event_set in (
            ("panel5", EVENTS),
            ("complement9", EVENTS_COMPLEMENT9),
        ):
            tasks = [
                (event, name, ctrl)
                for event in event_set
                for name, ctrl in controllers.items()
            ]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(run_one, task): task for task in tasks}
                for index, future in enumerate(as_completed(futures), start=1):
                    result = future.result()
                    day_rows.extend(result.pop("daily"))
                    result["panel"] = label
                    rows.append(result)
                    print(
                        f"[{label} {index:3d}/{len(tasks)}] "
                        f"{result['event']:38s} "
                        f"{result['controller']:12s} "
                        f"{result['revenue']:10.1f}",
                        flush=True,
                    )
        events = pd.DataFrame(rows)
        days = pd.DataFrame(day_rows)
        days["date"] = pd.to_datetime(days["date"])
        events.to_csv(event_path, index=False)
        days.to_csv(day_path, index=False)

    summary = {}
    combined = None
    for label in ("panel5", "complement9"):
        part = events[events.panel == label]
        pivot = part.pivot(index="event", columns="controller", values="revenue")
        base = pivot["scalar_r16"]
        day_pivot = days[days.event.isin(
            EVENTS if label == "panel5" else EVENTS_COMPLEMENT9
        )].pivot_table(index=["event", "date"], columns="controller",
                       values="total_aud")
        rows_out = []
        for name in pivot.columns:
            if name == "scalar_r16":
                continue
            gain = pivot[name] - base
            stats = paired_stats(day_pivot[name] - day_pivot["scalar_r16"])
            rows_out.append(dict(
                controller=name,
                mean_event_gain=float(gain.mean()),
                min_event_gain=float(gain.min()),
                event_wins=int((gain > 0).sum()),
                event_losses=int((gain < 0).sum()),
                **{f"panel_{k}": v for k, v in stats.items()},
            ))
        frame = pd.DataFrame(rows_out)
        summary[label] = frame
        frame.to_csv(OUT / f"v46_curvature_summary_{label}.csv", index=False)
        combined = frame if combined is None else combined.merge(
            frame, on="controller", suffixes=("_panel5", "_complement9")
        )
    combined.to_csv(OUT / "v46_curvature_summary.csv", index=False)
    base_rule = summary["panel5"].set_index("controller").loc["power_1"]
    base_comp = summary["complement9"].set_index("controller").loc["power_1"]
    promoted = combined[
        (combined.mean_event_gain_panel5 > base_rule["mean_event_gain"])
        & (combined.min_event_gain_panel5 >= 0)
        & (combined.mean_event_gain_complement9 > base_comp["mean_event_gain"])
        & (combined.min_event_gain_complement9 >= 0)
    ]
    payload = dict(
        method="endpoint-preserving curvature test around the linear release rule",
        base="R(E)=16*(20-E)/4, E in [16,20]",
        panel5=summary["panel5"].to_dict("records"),
        complement9=summary["complement9"].to_dict("records"),
        combined=combined.to_dict("records"),
        promoted=list(promoted.controller),
        conclusion=(
            "Curvature is promoted only if it beats the linear rule on both "
            "panels with no event-level loss. If none is promoted, the linear "
            "shape survives within this predeclared family."
        ),
        caveats=(
            "Reused panel; complement is out-of-sample with respect to "
            "parameter selection only. No fresh holdout and no FWER claim."
        ),
    )
    (OUT / "v46_curvature.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary["panel5"].to_string(index=False))
    print(summary["complement9"].to_string(index=False))
    print(f"promoted={list(promoted.controller)}")
    print(f"seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
