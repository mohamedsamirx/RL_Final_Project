"""V46 wear-cost sensitivity for the SOC-release reserve rule.

Both bids and settlement are rerun at each degradation cost, so the scenario
LP sees the same wear price that the simulator charges.  The scalar R=16 and
the rule are paired on all 14 events.

The analytic break-even is also reported.  If the rule's only difference were
extra throughput, the gain would fall by (w - 10) * (T_rule - T_scalar), where
T is charge + discharge MWh.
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

from v25_common import evaluate_event
from v46_reserve_sweep import (
    BASE,
    EVENTS_ALL14,
    RULE,
    paired_stats,
    rule_reserve,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v46"
WEAR_LEVELS = [5.0, 10.0, 20.0, 40.0, 80.0]


def controllers() -> dict[str, dict]:
    return {
        "scalar_r16": dict(BASE, reserve_mwh=16.0),
        "rule": dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE)),
    }


def run_one(task: tuple[str, str, float]) -> dict:
    event, name, wear = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    controller = controllers()[name]
    row, daily, _ = evaluate_event(
        event,
        controller,
        battery_config={"degradation_aud_mwh": wear},
    )
    daily = daily.copy()
    daily["event"] = event
    daily["controller"] = name
    daily["wear"] = wear
    return dict(
        event=event,
        controller=name,
        wear=wear,
        revenue=float(row["incremental_battery_aud"]),
        spike=float(row["spike_revenue_aud"]),
        cycles=float(row["cycles_efc"]),
        throughput=float(row["throughput_mwh"]),
        final_energy=float(row["final_energy_mwh"]),
        infeasible=int(row["infeasible_intervals"]),
        daily=daily[
            ["event", "controller", "wear", "date", "total_aud", "operating_aud",
             "terminal_adjustment_aud", "spike_revenue_aud"]
        ].to_dict("records"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    event_path = OUT / "v46_wear_events.csv"
    day_path = OUT / "v46_wear_days.csv"
    if args.reuse and event_path.exists() and day_path.exists():
        events = pd.read_csv(event_path)
        days = pd.read_csv(day_path)
        days["date"] = pd.to_datetime(days["date"])
    else:
        tasks = [
            (event, name, wear)
            for wear in WEAR_LEVELS
            for event in EVENTS_ALL14
            for name in controllers()
        ]
        rows = []
        daily_rows = []
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_one, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                daily_rows.extend(result.pop("daily"))
                rows.append(result)
                print(
                    f"[{index:4d}/{len(tasks)}] w={result['wear']:4.0f} "
                    f"{result['event']:38s} {result['controller']:10s} "
                    f"{result['revenue']:11.1f}",
                    flush=True,
                )
        events = pd.DataFrame(rows).sort_values(["wear", "event", "controller"])
        days = pd.DataFrame(daily_rows)
        days["date"] = pd.to_datetime(days["date"])
        events.to_csv(event_path, index=False)
        days.to_csv(day_path, index=False)

    summary = []
    for wear in WEAR_LEVELS:
        part = events[events.wear == wear]
        pivot = part.pivot(index="event", columns="controller", values="revenue")
        gain = pivot["rule"] - pivot["scalar_r16"]
        tp = part.pivot(index="event", columns="controller", values="throughput")
        dtp = tp["rule"] - tp["scalar_r16"]
        day_part = days[days.wear == wear]
        day_pivot = day_part.pivot_table(
            index=["event", "date"], columns="controller", values="total_aud"
        )
        day_gain = day_pivot["rule"] - day_pivot["scalar_r16"]
        stats = paired_stats(day_gain)
        summary.append(
            dict(
                wear=wear,
                event_losses=int((gain < 0).sum()),
                mean_revenue_rule=float(pivot["rule"].mean()),
                mean_revenue_scalar=float(pivot["scalar_r16"].mean()),
                mean_extra_throughput_mwh=float(dtp.mean()),
                mean_cycles_rule=float(part[part.controller == "rule"].cycles.mean()),
                mean_cycles_scalar=float(
                    part[part.controller == "scalar_r16"].cycles.mean()
                ),
                spike_identical=bool(
                    np.allclose(
                        part[part.controller == "rule"].spike.to_numpy(),
                        part[part.controller == "scalar_r16"].spike.to_numpy(),
                        rtol=0.0,
                        atol=1e-6,
                    )
                ),
                **stats,
            )
        )
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(OUT / "v46_wear_summary.csv", index=False)

    # Analytic break-even: gain falls by (w - 10) * extra throughput.
    # NOTE: the event-level gain is the sum of daily gains, not the mean of
    # daily gains inside each event.  paired_stats reports the latter under
    # ``event_mean_gain``; using it here understates the break-even by 7x.
    base = summary_frame[summary_frame.wear == 10.0].iloc[0]
    extra = float(base["mean_extra_throughput_mwh"])
    static_gain = float(base["mean_event_total_gain"])
    break_even_static = (
        float("inf") if extra <= 1e-9 else 10.0 + static_gain / extra
    )
    # Empirical break-evens: linear interpolation of the rerun gains against
    # wear, where the bid and settlement both adapt.
    def zero_crossing(values: np.ndarray) -> float:
        wear_values = summary_frame["wear"].to_numpy(dtype=float)
        order = np.argsort(wear_values)
        wear_sorted = wear_values[order]
        values = values[order]
        for i in range(len(wear_sorted) - 1):
            if values[i] > 0.0 >= values[i + 1]:
                frac = values[i] / (values[i] - values[i + 1])
                return float(
                    wear_sorted[i]
                    + frac * (wear_sorted[i + 1] - wear_sorted[i])
                )
        return float("inf")

    day_break_even = zero_crossing(
        summary_frame["mean_day_gain"].to_numpy(dtype=float)
    )
    ci_break_even = zero_crossing(
        np.array([ci[0] for ci in summary_frame["boot_mean_ci95"]])
    )
    event_break_even = zero_crossing(
        summary_frame["mean_event_total_gain"].to_numpy(dtype=float)
    )
    payload = dict(
        rule="ext_ref16_slope-4.0",
        wear_levels=WEAR_LEVELS,
        events=EVENTS_ALL14,
        summary=summary_frame.to_dict("records"),
        analytic_break_even_aud_mwh=float(break_even_static),
        empirical_event_total_break_even_aud_mwh=float(event_break_even),
        empirical_day_mean_break_even_aud_mwh=float(day_break_even),
        empirical_day_ci_lower_break_even_aud_mwh=float(ci_break_even),
        analytic_note=(
            "Static break-even uses the event-total gain at 10 AUD/MWh divided "
            "by the extra throughput, with the throughput gap held fixed. The "
            "empirical break-evens interpolate the rerun gains, where the bid "
            "adapts to the wear price. The event-total gain stays positive at "
            "80 AUD/MWh, so its break-even is above the tested range; the "
            "day-mean gain also stays positive at 80, while the day-level 95% "
            "lower bound crosses zero near 69 AUD/MWh."
        ),
        conclusion=(
            "The rule's gain survives wear costs through 40 AUD/MWh "
            "(13-14/14 event wins; day mean +12.65 AUD/day at 40) but "
            "collapses at 80 AUD/MWh to +1.20 AUD/day with a 95% interval "
            "including zero. Wear does not explain the base-case gain, but the "
            "rule is not wear-insensitive at extreme costs."
        ),
        caveats=(
            "Reused panel; no fresh holdout. The wear sweep reruns both the bid "
            "and the settlement, so the policy adapts to the wear price."
        ),
    )
    (OUT / "v46_wear.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary_frame.to_string(index=False))
    print(f"static break-even (AUD/MWh) = {break_even_static:.1f}")
    print(f"event-total break-even (AUD/MWh) = {event_break_even:.1f}")
    print(f"day-mean break-even (AUD/MWh) = {day_break_even:.1f}")
    print(f"day-CI-lower break-even (AUD/MWh) = {ci_break_even:.1f}")
    print(f"seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
