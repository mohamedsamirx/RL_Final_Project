"""V47: fine-grained constant-reserve challenge to the V46 SOC-release rule.

V46's constant sweep used reserves spaced 2 MWh apart (0,2,...,20).  The V46
gain is only 0.238% of revenue, so a finely tuned constant reserve might match
or beat the SOC-feedback rule.  This script runs the predeclared fine grid

    15.00, 15.25, 15.50, 15.75, 15.80, 15.90, 15.95, 16.00,
    16.05, 16.10, 16.25, 16.50, 17.00 MWh

on the five V27 selection events, selects the best constant under the
predeclared criterion

    min event gain >= 0 and mean event gain > 0,

then evaluates the selected constant once on the nine-event complement.  The
V46 rule and the scalar R=16 are rerun in the same harness for a paired
comparison.  All 13 constants are also reported on the complement as a
descriptive table; selection never uses the complement.

The point is not to maximize the reported gain.  It is to decide whether the
V46 result survives a properly tuned constant baseline.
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

from v25_common import DT, evaluate_event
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
CONSTANTS = [
    15.00,
    15.25,
    15.50,
    15.75,
    15.80,
    15.90,
    15.95,
    16.00,
    16.05,
    16.10,
    16.25,
    16.50,
    17.00,
]


def controller(name: str, reserve: float | None = None) -> dict:
    if name == "rule":
        return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))
    if name == "scalar_r16":
        return dict(BASE, reserve_mwh=16.0)
    if reserve is None:
        reserve = float(name.replace("const_", ""))
    return dict(BASE, reserve_mwh=float(reserve))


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
        reserve=16.0 if name in {"rule", "scalar_r16"} and name == "scalar_r16"
        else (float(name.replace("const_", "")) if name.startswith("const_") else np.nan),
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


def summarize(pivot: pd.DataFrame, day_pivot: pd.DataFrame, events: list[str]) -> list[dict]:
    base = pivot["scalar_r16"]
    rows = []
    for name in pivot.columns:
        if name == "scalar_r16":
            continue
        gain = pivot[name] - base
        part = gain[gain.index.isin(events)]
        day_part = day_pivot[
            day_pivot.index.get_level_values("event").isin(events)
        ]
        stats = paired_stats(day_part[name] - day_part["scalar_r16"])
        rows.append(
            dict(
                controller=name,
                mean_event_gain=float(part.mean()),
                min_event_gain=float(part.min()),
                max_event_gain=float(part.max()),
                wins=int((part > 0).sum()),
                losses=int((part < 0).sum()),
                **stats,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    event_path = OUT / "v47_scalar_events.csv"
    day_path = OUT / "v47_scalar_days.csv"

    controllers = [
        "scalar_r16",
        "rule",
        *[f"const_{r:.2f}" for r in CONSTANTS],
    ]
    if args.reuse and event_path.exists() and day_path.exists():
        events = pd.read_csv(event_path)
        days = pd.read_csv(day_path)
        days["date"] = pd.to_datetime(days["date"])
    else:
        tasks = [(event, name) for event in EVENTS_ALL14 for name in controllers]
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
                    f"{result['controller']:14s} {result['revenue']:10.1f} "
                    f"({time.time() - started:6.1f}s)",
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
    panel = summarize(pivot, day_pivot, EVENTS)
    complement = summarize(pivot, day_pivot, EVENTS_COMPLEMENT9)
    panel_frame = pd.DataFrame(panel).sort_values("mean_event_gain", ascending=False)
    complement_frame = pd.DataFrame(complement).sort_values(
        "mean_event_gain", ascending=False
    )
    panel_frame.to_csv(OUT / "v47_scalar_panel_summary.csv", index=False)
    complement_frame.to_csv(OUT / "v47_scalar_complement_summary.csv", index=False)

    # Predeclared selection: best *constant* on panel-five data only, with no
    # event loss and positive mean.  The rule is not in the selection pool.
    constants_only = panel_frame[
        panel_frame.controller.str.startswith("const_")
    ]
    feasible = constants_only[
        (constants_only.min_event_gain >= 0.0)
        & (constants_only.mean_event_gain > 0.0)
    ]
    selected = (
        str(feasible.iloc[0].controller) if len(feasible) else "scalar_r16"
    )
    selected_panel = panel_frame[panel_frame.controller == selected].iloc[0]
    selected_comp = complement_frame[complement_frame.controller == selected].iloc[0]
    rule_panel = panel_frame[panel_frame.controller == "rule"].iloc[0]
    rule_comp = complement_frame[complement_frame.controller == "rule"].iloc[0]

    # Direct head-to-head rule minus selected constant, event and day level.
    rule_minus = pivot["rule"] - pivot[selected]
    rule_minus_days = day_pivot["rule"] - day_pivot[selected]
    head_to_head = dict(
        selected=selected,
        panel_mean=float(rule_minus[rule_minus.index.isin(EVENTS)].mean()),
        panel_min=float(rule_minus[rule_minus.index.isin(EVENTS)].min()),
        panel_wins=int((rule_minus[rule_minus.index.isin(EVENTS)] > 0).sum()),
        complement_mean=float(
            rule_minus[rule_minus.index.isin(EVENTS_COMPLEMENT9)].mean()
        ),
        complement_min=float(
            rule_minus[rule_minus.index.isin(EVENTS_COMPLEMENT9)].min()
        ),
        complement_wins=int(
            (rule_minus[rule_minus.index.isin(EVENTS_COMPLEMENT9)] > 0).sum()
        ),
        day_stats=paired_stats(rule_minus_days),
    )

    # Is a constant enough?  The selected constant's OOS result answers it.
    constant_matches = (
        float(selected_comp.mean_event_gain) >= float(rule_comp.mean_event_gain)
        and int(selected_comp.losses) == 0
    )
    verdict = (
        "constant matches or beats the rule out-of-sample"
        if constant_matches
        else "rule survives the fine constant challenge"
    )
    share_of_rule_panel_gain = (
        float(selected_panel.mean_event_gain)
        / float(rule_panel.mean_event_gain)
        if float(rule_panel.mean_event_gain) != 0.0
        else float("nan")
    )

    payload = dict(
        method="fine-grained constant-reserve challenge",
        constants=CONSTANTS,
        selection_rule=(
            "on the five V27 selection events only: min event gain >= 0 and "
            "mean event gain > 0; choose highest mean event gain"
        ),
        delta_mwh=float(5.0 * DT / 0.95),
        panel5=panel_frame.to_dict("records"),
        complement9=complement_frame.to_dict("records"),
        selected=selected,
        selected_panel=selected_panel.to_dict(),
        selected_complement=selected_comp.to_dict(),
        rule_panel=rule_panel.to_dict(),
        rule_complement=rule_comp.to_dict(),
        share_of_rule_panel_gain_captured_by_constant=float(
            share_of_rule_panel_gain
        ),
        rule_minus_selected=head_to_head,
        verdict=verdict,
        caveats=(
            "The panel is reused and the complement is out-of-sample with "
            "respect to parameter selection only. The constants are a "
            "hand/rule baseline, not a learned policy. No FWER claim."
        ),
    )
    (OUT / "v47_scalar_challenge.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print("\nPanel top:")
    print(panel_frame.head(16).to_string(index=False))
    print("\nComplement top:")
    print(complement_frame.head(16).to_string(index=False))
    print(f"\nselected={selected}")
    print(json.dumps(head_to_head, indent=2, default=str))
    print(f"verdict={verdict}")


if __name__ == "__main__":
    main()
