"""Tune the fixed-threshold baseline on periods outside the five V21 windows.

Tuning windows: March 2026, August 2026 and November 2025.
Evaluation windows: October 2026, June 2025, December 2025, July 2025 and
November 2026.

The fixed-threshold rule is cheap, so a full grid can be evaluated.  This does
not tune the LP controllers; it only prevents the rule baseline from being an
untuned strawman.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.baseline_bids import fixed_threshold_bid
from solar_bidding.model import Battery

from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v22_pcis"
TUNING_WINDOWS = ["mar_2026", "aug_2026", "nov_2025"]
EVAL_WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
CHARGE_GRID = [0.0, 20.0, 30.0, 50.0, 80.0]
ORDINARY_GRID = [100.0, 200.0, 300.0, 500.0, 1000.0]
SPIKE_GRID = [1500.0, 5000.0, 15000.0]
RESERVE = 6.0


def _battery() -> Battery:
    return Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )


def _evaluate_window(window, charge, ordinary, spike):
    frame = load_frame(window)
    entry = REGIMES[window]
    mark = terminal_mark(frame, window)

    def builder(fr, t, energy, battery, cap):
        return fixed_threshold_bid(
            fr,
            t,
            energy,
            battery,
            cap,
            reserve_mwh=RESERVE,
            charge_price=charge,
            ordinary_price=ordinary,
            spike_price=spike,
        )

    summary, _ = evaluate_with_trajectory(
        None,
        frame,
        entry["start"],
        entry["steps"],
        _battery(),
        None,
        terminal=mark,
        bid_builder=builder,
    )
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for charge in CHARGE_GRID:
        for ordinary in ORDINARY_GRID:
            for spike in SPIKE_GRID:
                revenues = []
                for window in TUNING_WINDOWS:
                    summary = _evaluate_window(window, charge, ordinary, spike)
                    revenues.append(float(summary["incremental_battery_aud"]))
                rows.append(
                    dict(
                        charge_price=charge,
                        ordinary_price=ordinary,
                        spike_price=spike,
                        tuning_mean=float(np.mean(revenues)),
                        tuning_min=float(np.min(revenues)),
                        tuning_max=float(np.max(revenues)),
                        tuning_revenues_json=json.dumps(revenues),
                    )
                )
    tuning = pd.DataFrame(rows).sort_values("tuning_mean", ascending=False)
    tuning.to_csv(OUT / "fixed_threshold_tuning.csv", index=False)
    best = tuning.iloc[0]
    eval_rows = []
    for window in EVAL_WINDOWS:
        summary = _evaluate_window(
            window,
            float(best.charge_price),
            float(best.ordinary_price),
            float(best.spike_price),
        )
        eval_rows.append(
            dict(
                window=window,
                incremental_battery_aud=float(summary["incremental_battery_aud"]),
                infeasible_intervals=int(summary["infeasible_intervals"]),
            )
        )
    eval_frame = pd.DataFrame(eval_rows)
    eval_frame.to_csv(OUT / "fixed_threshold_tuned_eval.csv", index=False)
    payload = dict(
        tuning_windows=TUNING_WINDOWS,
        evaluation_windows=EVAL_WINDOWS,
        reserve_mwh=RESERVE,
        best_config=dict(
            charge_price=float(best.charge_price),
            ordinary_price=float(best.ordinary_price),
            spike_price=float(best.spike_price),
            tuning_mean=float(best.tuning_mean),
        ),
        evaluation=eval_frame.to_dict("records"),
    )
    (OUT / "fixed_threshold_tuning_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
