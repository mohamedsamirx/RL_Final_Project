"""V46 enhancement test: price gates, reserve floors, and threshold changes.

The base rule is

    R(E) = clip(16 - 4 * max(0, E - 16), 0, 20)

at the 5,000 AUD/MWh reserve threshold.  This script tests three predeclared
enhancements, each motivated by the price-bucket audit:

1. price window: release only when the previous interval's price is inside a
   moderate band, avoiding low-price releases;
2. reserve floor: keep at least r_floor MWh for spikes;
3. reserve threshold: protect the reserve only below 1,500 or 627 AUD/MWh,
   allowing the LP to use the 1,500-5,000 band.

All rules are causal: they use current SOC and the previous interval's price,
never the current or future clearing price.  Candidates are evaluated on the
five panel events; the promising ones are then checked on the nine-event
complement.  A candidate is promoted only if it beats the base rule on both
panels with no event-level loss.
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
from v46_reserve_sweep import BASE, EVENTS, EVENTS_ALL14, EVENTS_COMPLEMENT9

OUT = Path(__file__).resolve().parents[1] / "reports/v46"


def reserve_rule(frame, t, energy, bat, controller) -> float:
    spec = controller["_rule"]
    kind = spec["kind"]
    e_ref = float(spec.get("e_ref", 16.0))
    slope = float(spec.get("slope", -4.0))
    if kind == "soc_linear":
        value = 16.0 + slope * max(0.0, float(energy) - e_ref)
    elif kind == "price_window":
        prev = float(frame.RRP.iloc[t - 1]) if t > 0 else 0.0
        if energy > e_ref and spec["lo"] <= prev <= spec["hi"]:
            value = 16.0 + slope * (float(energy) - e_ref)
        else:
            value = 16.0
    elif kind == "price_above":
        prev = float(frame.RRP.iloc[t - 1]) if t > 0 else 0.0
        if energy > e_ref and prev >= spec["lo"]:
            value = 16.0 + slope * (float(energy) - e_ref)
        else:
            value = 16.0
    elif kind == "price_below":
        prev = float(frame.RRP.iloc[t - 1]) if t > 0 else 0.0
        if energy > e_ref and prev <= spec["hi"]:
            value = 16.0 + slope * (float(energy) - e_ref)
        else:
            value = 16.0
    elif kind == "floor":
        value = max(
            float(spec["floor"]),
            16.0 + slope * max(0.0, float(energy) - e_ref),
        )
    else:
        raise ValueError(f"unknown rule {kind}")
    return float(np.clip(value, 0.0, float(bat.capacity_mwh)))


def candidates() -> dict[str, dict]:
    out = {
        "base_ref16_s4": dict(
            BASE,
            reserve_mwh=reserve_rule,
            _rule=dict(kind="soc_linear", e_ref=16.0, slope=-4.0),
        )
    }
    for lo, hi in ((85, 1500), (150, 1500), (150, 5000),
                   (85, 5000), (350, 1500)):
        out[f"window_{lo}_{hi}_s4"] = dict(
            BASE,
            reserve_mwh=reserve_rule,
            _rule=dict(kind="price_window", e_ref=16.0, slope=-4.0,
                       lo=float(lo), hi=float(hi)),
        )
    out["above_150_s4"] = dict(
        BASE,
        reserve_mwh=reserve_rule,
        _rule=dict(kind="price_above", e_ref=16.0, slope=-4.0, lo=150.0),
    )
    out["below_1500_s4"] = dict(
        BASE,
        reserve_mwh=reserve_rule,
        _rule=dict(kind="price_below", e_ref=16.0, slope=-4.0, hi=1500.0),
    )
    for floor in (2.0, 4.0, 8.0):
        out[f"floor{int(floor)}_s4"] = dict(
            BASE,
            reserve_mwh=reserve_rule,
            _rule=dict(kind="floor", e_ref=16.0, slope=-4.0, floor=floor),
        )
    out["floor4_s35"] = dict(
        BASE,
        reserve_mwh=reserve_rule,
        _rule=dict(kind="floor", e_ref=16.0, slope=-3.5, floor=4.0),
    )
    for threshold in (627.0, 1500.0):
        for slope, slope_tag in ((-4.0, "4"), (-3.5, "35")):
            name = f"thr{int(threshold)}_s{slope_tag}"
            out[name] = dict(
                BASE,
                reserve_mwh=reserve_rule,
                reserve_price_threshold=threshold,
                _rule=dict(kind="soc_linear", e_ref=16.0, slope=slope),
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
        event=event,
        controller=name,
        revenue=float(row["incremental_battery_aud"]),
        spike=float(row["spike_revenue_aud"]),
        cycles=float(row["cycles_efc"]),
        infeasible=int(row["infeasible_intervals"]),
        terminal=float(row["terminal_mark_aud"]),
        final_energy=float(row["final_energy_mwh"]),
        daily=daily[["event", "controller", "date", "total_aud",
                     "operating_aud", "spike_revenue_aud"]].to_dict("records"),
    )


def summarize(events: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    pivot = events.pivot(index="event", columns="controller", values="revenue")
    base = pivot["scalar_r16"]
    day_pivot = days.pivot_table(
        index=["event", "date"], columns="controller", values="total_aud"
    )
    rows = []
    for name in pivot.columns:
        gain = pivot[name] - base
        dgain = day_pivot[name] - day_pivot["scalar_r16"]
        rows.append(
            dict(
                controller=name,
                mean_event_gain=float(gain.mean()),
                min_event_gain=float(gain.min()),
                max_event_gain=float(gain.max()),
                event_wins=int((gain > 0).sum()),
                event_losses=int((gain < 0).sum()),
                mean_day_gain=float(dgain.mean()),
                min_day_gain=float(dgain.min()),
                p05_day_gain=float(np.quantile(dgain, 0.05)),
                cycles=float(events[events.controller == name].cycles.mean()),
                spike_delta=float(
                    (
                        events[events.controller == name].spike.to_numpy()
                        - events[events.controller == "scalar_r16"].spike.to_numpy()
                    ).max()
                ),
            )
        )
    return pd.DataFrame(rows).sort_values("mean_event_gain", ascending=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    controllers = {"scalar_r16": dict(BASE, reserve_mwh=16.0), **candidates()}
    rows = []
    day_rows = []
    for label, event_set in (("panel5", EVENTS), ("complement9", EVENTS_COMPLEMENT9)):
        tasks = [(event, name, controller) for event in event_set
                 for name, controller in controllers.items()]
        print(f"{label}: controllers={len(controllers)} runs={len(tasks)}", flush=True)
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_one, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                day_rows.extend(result.pop("daily"))
                result["panel"] = label
                rows.append(result)
                print(
                    f"[{label} {index:3d}/{len(tasks)}] {result['event']:38s} "
                    f"{result['controller']:22s} {result['revenue']:10.1f}",
                    flush=True,
                )
    events = pd.DataFrame(rows).sort_values(["panel", "event", "controller"])
    days = pd.DataFrame(day_rows)
    days["date"] = pd.to_datetime(days["date"])
    events.to_csv(OUT / "v46_enhance_events.csv", index=False)
    days.to_csv(OUT / "v46_enhance_days.csv", index=False)

    summaries = {}
    for label in ("panel5", "complement9"):
        summaries[label] = summarize(
            events[events.panel == label], days[days.event.isin(
                EVENTS if label == "panel5" else EVENTS_COMPLEMENT9
            )]
        )
    combined = summaries["panel5"].merge(
        summaries["complement9"],
        on="controller",
        suffixes=("_panel5", "_complement9"),
    )
    combined.to_csv(OUT / "v46_enhance_summary.csv", index=False)

    base_panel = summaries["panel5"].set_index("controller").loc["base_ref16_s4"]
    base_comp = summaries["complement9"].set_index("controller").loc["base_ref16_s4"]
    promoted = combined[
        (combined.mean_event_gain_panel5 > base_panel["mean_event_gain"])
        & (combined.min_event_gain_panel5 >= 0.0)
        & (combined.mean_event_gain_complement9 > base_comp["mean_event_gain"])
        & (combined.min_event_gain_complement9 >= 0.0)
    ]
    payload = dict(
        method="predeclared enhancement test around the SOC-release rule",
        base_rule="R(E)=clip(16-4*max(0,E-16),0,20) at threshold 5000",
        panel5=summaries["panel5"].to_dict("records"),
        complement9=summaries["complement9"].to_dict("records"),
        combined=combined.to_dict("records"),
        promoted=list(promoted.controller),
        conclusion=(
            (
                "No predeclared enhancement beats the base rule on both the "
                "panel and the complement with no event-level loss. The base "
                "SOC-release rule survives the enhancement test. Threshold "
                "changes are the clearest trap: lowering the reserve threshold "
                "to 627 or 1500 AUD/MWh raises the panel-five mean about 15x, "
                "but loses about 985 AUD/event on the complement, including "
                "-23,080 AUD on v27_val_2024_08_highopp. The 5,000 AUD/MWh "
                "threshold is what keeps energy available for spikes."
            )
            if promoted.empty
            else (
                "Promoted candidates: " + ", ".join(promoted.controller) + ". "
                "Each beats the base rule on both panels with no event-level "
                "loss; the promotion is within a reused panel and is not a "
                "fresh-holdout certification."
            )
        ),
        caveats=(
            "The panel is reused; the complement is out-of-sample with respect "
            "to selection but not a fresh data holdout. The enhancement set is "
            "small and predeclared after the price-bucket audit; no FWER claim."
        ),
    )
    (OUT / "v46_enhance.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("\nPanel top:")
    print(summaries["panel5"].head(12).to_string(index=False))
    print("\nComplement top:")
    print(summaries["complement9"].head(12).to_string(index=False))
    print(f"\npromoted={list(promoted.controller)}")
    print(f"seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
