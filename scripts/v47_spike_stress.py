"""V47: delayed-spike stress test of the boundary-layer release.

The historical panel never contains a major spike immediately after the V46
controller releases reserve.  This script constructs such cases causally:

1. Run V46 and scalar on a base event.
2. Find the first interval where their actions diverge (the first boundary
   intervention).
3. Insert a spike at that interval plus a delay of 1, 3, 12, or 36 intervals
   (5 min, 15 min, 1 h, 3 h).
4. Rerun scalar, V46, and the fine-tuned constant R=15.80 on the modified
   price path from the same initial state.  The controller never sees the
   inserted spike before it arrives, because the simulated policy only uses
   trailing prices.

We measure total revenue, spike revenue, SOC at the spike, and the rule's
increment over scalar and over the tuned constant.  These are adversarial
simulator stress tests, not fresh out-of-sample validation.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.model import DT
from v25_common import EVENTS, evaluate_event, load_event
from v46_reserve_sweep import BASE, RULE, rule_reserve

OUT = Path(__file__).resolve().parents[1] / "reports/v47"
STRESS_DIR = Path("/tmp/opencode/v47_spike_stress")
DELTA = 5.0 * DT / 0.95
BASE_EVENTS = [
    "v27_val_2024_05_long_highopp",
    "v27_val_2025_06_long_highopp",
    "v27_val_2024_02_cluster",
]
DELAYS = [1, 3, 12, 36]
SPIKE_PRICES = [5000.0, 10000.0, 20000.0]
POLICIES = ["scalar_r16", "v46_rule", "const_15.80"]


def controller(name: str) -> dict:
    if name == "scalar_r16":
        return dict(BASE, reserve_mwh=16.0)
    if name == "v46_rule":
        return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))
    if name == "const_15.80":
        return dict(BASE, reserve_mwh=15.80)
    raise ValueError(name)


def first_divergence(base: str) -> dict:
    """First interval where V46 and scalar actions differ, plus boundary info."""
    _, _, _, rule_traj = evaluate_event(
        base, controller("v46_rule"), return_trajectory=True
    )
    _, _, _, scalar_traj = evaluate_event(
        base, controller("scalar_r16"), return_trajectory=True
    )
    frame, start, steps, terminal, spec = load_event(base)
    divergence = None
    for i in range(min(len(rule_traj), len(scalar_traj))):
        if (
            abs(float(rule_traj.discharge_mw.iloc[i]) - float(scalar_traj.discharge_mw.iloc[i]))
            > 1e-9
            or abs(float(rule_traj.charge_mw.iloc[i]) - float(scalar_traj.charge_mw.iloc[i]))
            > 1e-9
        ):
            divergence = i
            break
    if divergence is None:
        boundary = rule_traj[
            (rule_traj.energy_before_mwh > 16.0)
            & (rule_traj.energy_before_mwh < 16.0 + DELTA)
        ]
        if boundary.empty:
            raise RuntimeError(f"{base}: no boundary intervention found")
        divergence = int(boundary.index[0])
    t = start + divergence
    return dict(
        base=base,
        divergence_index=int(divergence),
        t=int(t),
        energy_before_mwh=float(rule_traj.energy_before_mwh.iloc[divergence]),
        reserve_mwh=float(rule_traj.reserve_mwh.iloc[divergence]),
        price=float(frame.RRP.iloc[t]),
        start=int(start),
        steps=int(steps),
        terminal=float(terminal),
        spec=spec,
        frame=frame,
    )


def make_stress_frame(info: dict, delay: int, spike_price: float) -> tuple[str, dict, int]:
    spike_idx = int(info["t"] + delay)
    end = int(info["start"] + info["steps"])
    if spike_idx >= end:
        raise RuntimeError("spike is beyond the event window")
    frame = info["frame"].copy()
    frame.loc[spike_idx, "RRP"] = float(spike_price)
    name = (
        f"v47_stress_{info['base']}_d{delay}_p{int(spike_price)}"
    )
    STRESS_DIR.mkdir(parents=True, exist_ok=True)
    path = STRESS_DIR / f"{name}.csv"
    frame.to_csv(path, index=False)
    spec = dict(
        path=str(path),
        start=info["spec"]["start"],
        steps=int(info["steps"]),
        label=f"stress d={delay} p={spike_price}",
        role="stress",
    )
    return name, spec, spike_idx


def run_one(task: tuple[str, dict, str, int, float]) -> dict:
    name, spec, policy, delay, spike_price = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    EVENTS[name] = spec
    row, daily, _ = evaluate_event(name, controller(policy))
    return dict(
        name=name,
        policy=policy,
        base=spec["label"],
        delay=delay,
        spike_price=spike_price,
        revenue=float(row["incremental_battery_aud"]),
        spike_revenue=float(row["spike_revenue_aud"]),
        spike_discharge_mwh=float(row["spike_discharge_mwh"]),
        soc_before_first_spike_mwh=float(row["soc_before_first_spike_mwh"]),
        spike_intervals=int(row["spike_intervals"]),
        cycles=float(row["cycles_efc"]),
        final_energy=float(row["final_energy_mwh"]),
        infeasible=int(row["infeasible_intervals"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--delays", default="1,3,12,36")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    delays = [int(value) for value in args.delays.split(",") if value.strip()]
    suffix = f"_{args.tag}" if args.tag else ""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"v47_spike_stress{suffix}.csv"
    if args.reuse and path.exists():
        events = pd.read_csv(path)
    else:
        infos = {base: first_divergence(base) for base in BASE_EVENTS}
        tasks = []
        metadata = []
        for base, info in infos.items():
            for delay in delays:
                for price in SPIKE_PRICES:
                    try:
                        name, spec, spike_idx = make_stress_frame(info, delay, price)
                    except RuntimeError:
                        continue
                    metadata.append(
                        dict(
                            **{k: info[k] for k in (
                                "base", "t", "energy_before_mwh", "reserve_mwh",
                                "price",
                            )},
                            delay=delay,
                            spike_price=price,
                            spike_idx=spike_idx,
                        )
                    )
                    for policy in POLICIES:
                        tasks.append((name, spec, policy, delay, price))
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                result["base"] = next(
                    base for base in BASE_EVENTS if base in result["name"]
                )
                rows.append(result)
                print(
                    f"[{index:3d}/{len(tasks)}] {result['name']:60s} "
                    f"{result['policy']:12s} {result['revenue']:10.1f}",
                    flush=True,
                )
        events = pd.DataFrame(rows)
        events.to_csv(path, index=False)
        (OUT / f"v47_spike_metadata{suffix}.json").write_text(
            json.dumps(metadata, indent=2, default=str) + "\n"
        )

    pivot = events.pivot_table(
        index=["base", "delay", "spike_price"],
        columns="policy",
        values=["revenue", "spike_revenue", "soc_before_first_spike_mwh", "spike_discharge_mwh"],
    )
    records = []
    for index, row in pivot.iterrows():
        base, delay, price = index
        records.append(
            dict(
                base=base,
                delay=int(delay),
                spike_price=float(price),
                revenue_scalar=float(row[("revenue", "scalar_r16")]),
                revenue_rule=float(row[("revenue", "v46_rule")]),
                revenue_const=float(row[("revenue", "const_15.80")]),
                spike_scalar=float(row[("spike_revenue", "scalar_r16")]),
                spike_rule=float(row[("spike_revenue", "v46_rule")]),
                spike_const=float(row[("spike_revenue", "const_15.80")]),
                soc_scalar=float(row[("soc_before_first_spike_mwh", "scalar_r16")]),
                soc_rule=float(row[("soc_before_first_spike_mwh", "v46_rule")]),
                soc_const=float(row[("soc_before_first_spike_mwh", "const_15.80")]),
                rule_minus_scalar=float(row[("revenue", "v46_rule")] - row[("revenue", "scalar_r16")]),
                rule_minus_const=float(row[("revenue", "v46_rule")] - row[("revenue", "const_15.80")]),
                spike_rule_minus_scalar=float(row[("spike_revenue", "v46_rule")] - row[("spike_revenue", "scalar_r16")]),
                spike_rule_minus_const=float(row[("spike_revenue", "v46_rule")] - row[("spike_revenue", "const_15.80")]),
            )
        )
    table = pd.DataFrame(records)
    table.to_csv(OUT / f"v47_spike_summary{suffix}.csv", index=False)

    worst = table.sort_values("rule_minus_scalar").head(10)
    payload = dict(
        method="causal delayed-spike stress test",
        base_events=BASE_EVENTS,
        delays_intervals=delays,
        spike_prices=SPIKE_PRICES,
        policies=POLICIES,
        rows=table.to_dict("records"),
        rule_minus_scalar_mean=float(table.rule_minus_scalar.mean()),
        rule_minus_scalar_min=float(table.rule_minus_scalar.min()),
        rule_minus_const_mean=float(table.rule_minus_const.mean()),
        rule_minus_const_min=float(table.rule_minus_const.min()),
        spike_rule_minus_scalar_mean=float(table.spike_rule_minus_scalar.mean()),
        spike_rule_minus_scalar_min=float(table.spike_rule_minus_scalar.min()),
        spike_rule_minus_const_mean=float(table.spike_rule_minus_const.mean()),
        spike_rule_minus_const_min=float(table.spike_rule_minus_const.min()),
        worst_cases=worst.to_dict("records"),
        conclusion=(
            "If the rule's total advantage stays positive even when the "
            "inserted spike arrives after a boundary release, the V46 "
            "mechanism is robust to delayed scarcity. If it turns negative, "
            "the frontier in the report must be qualified accordingly."
        ),
        caveats=(
            "Synthetic adversarial modifications of historical price paths; "
            "not fresh out-of-sample data. The policy is causal, but the "
            "inserted spike is not a market forecast."
        ),
    )
    (OUT / f"v47_spike_stress{suffix}.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print("\nWorst rule-minus-scalar cases:")
    print(worst.to_string(index=False))
    print(
        f"\nrule-scalar mean={table.rule_minus_scalar.mean():.3f} "
        f"min={table.rule_minus_scalar.min():.3f}; "
        f"rule-const mean={table.rule_minus_const.mean():.3f} "
        f"min={table.rule_minus_const.min():.3f}"
    )


if __name__ == "__main__":
    main()
