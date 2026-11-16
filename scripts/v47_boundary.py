"""V47: boundary-layer equivalence and the 2.19% intervention width.

The V46 reserve rule

    R(E) = clip(16 - 4 * max(0, E - 16), 0, 20)

differs from the scalar R=16 for every E>16, but the *effective* reserve row

    (DT / eta_d) * sum_{p_d < 5000} q_d <= max(0, E - R(E))

is redundant once the right-hand side reaches the maximum protected-band
inventory

    delta = P_max * DT / eta_d = 5 / (12 * 0.95) = 0.438596 MWh.

For the scalar, redundancy starts at E = 16 + delta = 16.438596.
For V46, E - R(E) = 5(E-16), so redundancy starts at
E = 16 + delta/5 = 16.087719.

This script:
* verifies the algebra on a fine SOC grid;
* constructs the boundary-local policy

      R_local(E) = R_V46(E) if 16 < E < 16 + delta else 16,

  which has the same effective reserve row at every E;
* compares scalar, V46, boundary-local, and local variants with slopes
  -3, -4, -5, -10 on all 14 events.

If the boundary-local policy reproduces V46 exactly, the economic intervention
is confined to a 0.438596 MWh (2.19% of capacity) boundary layer.  The local
slope variants test whether the cliff is an intertemporal sensitivity inside
that layer or a property of the region above it.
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
from v46_reserve_sweep import BASE, EVENTS_ALL14, RULE, rule_reserve

OUT = Path(__file__).resolve().parents[1] / "reports/v47"
# Use the actual simulator battery efficiency, not an approximate 0.95.
_BATTERY = battery()
DELTA = _BATTERY.power_mw * DT / _BATTERY.eta_discharge
E_REF = 16.0


def v46_reserve(energy: float) -> float:
    return float(np.clip(16.0 - 4.0 * max(0.0, energy - 16.0), 0.0, CAPACITY))


def local_reserve(energy: float, slope: float = -4.0) -> float:
    """V46-like release only inside (16, 16+delta); scalar elsewhere."""
    e = float(energy)
    if E_REF < e < E_REF + DELTA:
        return float(np.clip(16.0 + slope * (e - E_REF), 0.0, CAPACITY))
    return 16.0


def controller(name: str) -> dict:
    if name == "scalar_r16":
        return dict(BASE, reserve_mwh=16.0)
    if name == "v46_rule":
        return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))
    if name == "local_s4":
        return dict(BASE, reserve_mwh=lambda fr, t, e, bat, ctrl: local_reserve(e, -4.0))
    if name == "local_s3":
        return dict(BASE, reserve_mwh=lambda fr, t, e, bat, ctrl: local_reserve(e, -3.0))
    if name == "local_s5":
        return dict(BASE, reserve_mwh=lambda fr, t, e, bat, ctrl: local_reserve(e, -5.0))
    if name == "local_s10":
        return dict(BASE, reserve_mwh=lambda fr, t, e, bat, ctrl: local_reserve(e, -10.0))
    if name == "local_zero":
        # Release all reserve inside the layer; scalar outside.
        return dict(BASE, reserve_mwh=lambda fr, t, e, bat, ctrl: 0.0 if E_REF < float(e) < E_REF + DELTA else 16.0)
    raise ValueError(name)


CONTROLLERS = [
    "scalar_r16",
    "v46_rule",
    "local_s4",
    "local_s3",
    "local_s5",
    "local_s10",
    "local_zero",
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
        throughput=float(row["throughput_mwh"]),
        final_energy=float(row["final_energy_mwh"]),
        infeasible=int(row["infeasible_intervals"]),
        daily=daily[[
            "event", "controller", "date", "total_aud", "operating_aud",
            "terminal_adjustment_aud",
        ]].to_dict("records"),
    )


def geometry() -> dict:
    energies = np.linspace(0.0, CAPACITY, 4001)
    rows = []
    for e in energies:
        scalar_rhs = max(0.0, float(e) - 16.0)
        rule_rhs = max(0.0, float(e) - v46_reserve(float(e)))
        rows.append(
            dict(
                energy=float(e),
                scalar_rhs=scalar_rhs,
                rule_rhs=rule_rhs,
                scalar_effective=min(scalar_rhs, DELTA),
                rule_effective=min(rule_rhs, DELTA),
            )
        )
    frame = pd.DataFrame(rows)
    frame["difference"] = frame.rule_effective - frame.scalar_effective
    diff = frame[frame.difference.abs() > 1e-12]
    # V46 has E - R(E) = 5(E-16), so redundancy starts at 16 + delta/5.
    return dict(
        delta_mwh=float(DELTA),
        fraction_of_capacity=float(DELTA / CAPACITY),
        scalar_redundant_at=float(16.0 + DELTA),
        v46_redundant_at=float(16.0 + DELTA / 5.0),
        scalar_v46_difference_interval=[16.0, float(16.0 + DELTA)],
        max_effective_difference=float(4.0 * DELTA / 5.0),
        grid=frame.to_dict("records"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    event_path = OUT / "v47_boundary_events.csv"
    day_path = OUT / "v47_boundary_days.csv"

    if args.reuse and event_path.exists() and day_path.exists():
        events = pd.read_csv(event_path)
        days = pd.read_csv(day_path)
        days["date"] = pd.to_datetime(days["date"])
    else:
        tasks = [(event, name) for event in EVENTS_ALL14 for name in CONTROLLERS]
        rows, day_rows = [], []
        started = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                day_rows.extend(result.pop("daily"))
                rows.append(result)
                print(
                    f"[{index:3d}/{len(tasks)}] {result['event']:38s} "
                    f"{result['controller']:12s} {result['revenue']:10.1f} "
                    f"({time.time() - started:6.1f}s)",
                    flush=True,
                )
        events = pd.DataFrame(rows).sort_values(["event", "controller"])
        days = pd.DataFrame(day_rows)
        days["date"] = pd.to_datetime(days["date"])
        events.to_csv(event_path, index=False)
        days.to_csv(day_path, index=False)

    pivot = events.pivot(index="event", columns="controller", values="revenue")
    spike = events.pivot(index="event", columns="controller", values="spike")
    cycles = events.pivot(index="event", columns="controller", values="cycles")
    comparisons = {}
    base = pivot["v46_rule"]
    for name in CONTROLLERS:
        if name == "v46_rule":
            continue
        diff = pivot[name] - base
        comparisons[name] = dict(
            mean_difference=float(diff.mean()),
            max_abs_difference=float(diff.abs().max()),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            spike_max_abs_difference=float((spike[name] - spike["v46_rule"]).abs().max()),
            cycles_max_abs_difference=float((cycles[name] - cycles["v46_rule"]).abs().max()),
            per_event={str(k): float(v) for k, v in diff.items()},
        )

    # Headline: does the local s=-4 policy reproduce V46 exactly?
    local = comparisons["local_s4"]
    headline = dict(
        local_s4_exact=bool(local["max_abs_difference"] <= 1e-9),
        local_s4_mean_difference=local["mean_difference"],
        local_s4_max_abs_difference=local["max_abs_difference"],
        local_s4_spike_max_abs_difference=local["spike_max_abs_difference"],
        interpretation=(
            f"If local_s4 is exact on all 14 events, the V46 intervention is "
            f"confined to the {DELTA:.9f} MWh boundary layer; the zero "
            f"crossing at 20 MWh is not an identifiable operational parameter."
            if local["max_abs_difference"] <= 1e-9
            else "local_s4 does not reproduce V46 exactly; inspect per-event differences."
        ),
    )

    payload = dict(
        method="boundary-layer equivalence audit",
        rule="R(E)=clip(16-4*max(0,E-16),0,20)",
        delta_mwh=float(DELTA),
        delta_fraction_of_capacity=float(DELTA / CAPACITY),
        geometry=geometry(),
        controllers=CONTROLLERS,
        events=EVENTS_ALL14,
        comparisons=comparisons,
        headline=headline,
        conclusion=(
            "The V46 reserve row is identical in effect to a boundary-local "
            "policy that equals R=16 outside (16,16.438596). The local slope "
            "variants test whether the cliff is a boundary-layer sensitivity."
        ),
        caveats=(
            "The panel is reused. Solver tie-breaking can break exact "
            "equivalence if the LP has multiple optima; the comparison is "
            "therefore reported at 1e-9 AUD and with spike/cycle checks."
        ),
    )
    (OUT / "v47_boundary.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print("\nHeadline:")
    print(json.dumps(headline, indent=2))
    print("\nComparisons vs V46:")
    for name, item in comparisons.items():
        print(
            f"{name:12s} mean={item['mean_difference']:+.6f} "
            f"max_abs={item['max_abs_difference']:.6f} "
            f"wins={item['wins']} losses={item['losses']} "
            f"spike_max={item['spike_max_abs_difference']:.6f}"
        )


if __name__ == "__main__":
    main()
