"""V26 dual finite-difference audit.

Perturbs every reserve row of a four-threshold hand ladder across states and
compares the LP reserve dual with left/right finite differences of the LP
profit.  Reports stable, kinked, below-floor and power-limited cases.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from solar_bidding.model import DT
from solar_bidding.scenario_lp import solve_hypograph_continuation_scenario_lp_bid

from v25_common import battery, hand_cuts, load_event
from v26_common import OUT


def _solve(frame, t, energy, bat, cap, ladder, slopes, intercepts):
    sink = []
    solve_hypograph_continuation_scenario_lp_bid(
        frame,
        t,
        energy,
        bat,
        cap,
        slopes=slopes,
        intercepts=intercepts,
        beta_cvar=0.05,
        reserve_ladder=ladder,
        reserve_price_threshold=5000.0,
        diagnostics_sink=sink,
    )
    return sink[0]


def main(h: float = 0.02) -> None:
    frame, start, steps, _, _ = load_event("nov_2025")
    bat = battery()
    cap = 20_300.0
    slopes, intercepts = hand_cuts(110.0, 40.0)
    ladders = {
        "base": [(350.0, 6.0), (1500.0, 4.0), (5000.0, 2.0), (15000.0, 0.25)],
        "small": [(350.0, 2.0), (1500.0, 1.0), (5000.0, 0.5), (15000.0, 0.25)],
        "tiny": [(350.0, 1.0), (1500.0, 0.5), (5000.0, 0.25), (15000.0, 0.1)],
    }
    prices = frame.RRP.iloc[start : start + steps].to_numpy(float)
    offsets = [
        int(index)
        for index in np.argsort(prices)[-8:][::-1]
    ] + [10, 300, 800, 1200, 1700]
    offsets = sorted(set(offsets))
    rows = []
    for ladder_name, base_ladder in ladders.items():
      for offset in offsets:
        t = start + min(offset, steps - 1)
        for index, (threshold, reserve) in enumerate(base_ladder):
            energies = [
                reserve + delta for delta in (0.05, 0.1, 0.2, 0.3)
            ]
            if reserve > 0.2:
                energies.append(max(0.01, reserve - 0.1))
            for energy in energies:
                base = _solve(
                    frame, t, energy, bat, cap, base_ladder, slopes, intercepts
                )
                if not base.get("success"):
                    continue
                base_profit = float(base["lp_profit_aud"])
                minus_ladder = list(base_ladder)
                plus_ladder = list(base_ladder)
                minus_ladder[index] = (threshold, reserve - h)
                plus_ladder[index] = (threshold, reserve + h)
                if any(
                    minus_ladder[k][1] < minus_ladder[k + 1][1]
                    for k in range(len(minus_ladder) - 1)
                ) or any(
                    plus_ladder[k][1] < plus_ladder[k + 1][1]
                    for k in range(len(plus_ladder) - 1)
                ):
                    continue
                minus = _solve(
                    frame, t, energy, bat, cap, minus_ladder, slopes, intercepts
                )
                plus = _solve(
                    frame, t, energy, bat, cap, plus_ladder, slopes, intercepts
                )
                if not (minus.get("success") and plus.get("success")):
                    continue
                dual_row = (
                    base["reserve_duals"][index]
                    if index < len(base["reserve_duals"])
                    else None
                )
                if dual_row is not None and float(dual_row["threshold"]) != float(threshold):
                    dual_row = None
                dual = float(dual_row["shadow_price_aud_mwh"]) if dual_row else 0.0
                left = (float(minus["lp_profit_aud"]) - base_profit) / h
                right = (base_profit - float(plus["lp_profit_aud"])) / h
                kink = abs(left - right) > max(1.0, 0.05 * abs(dual))
                above_floor = energy > reserve
                power_limited = (energy - reserve) * bat.eta_discharge / DT >= bat.power_mw
                relative = abs(left - dual) / max(abs(dual), 1.0)
                rows.append(
                    dict(
                        ladder=ladder_name,
                        t=int(t),
                        energy_mwh=float(energy),
                        row=int(index),
                        threshold=float(threshold),
                        reserve_mwh=float(reserve),
                        dual=float(dual),
                        left=float(left),
                        right=float(right),
                        relative_error=float(relative),
                        kink=bool(kink),
                        above_floor=bool(above_floor),
                        power_limited=bool(power_limited),
                        identified=bool(
                            above_floor
                            and not power_limited
                            and dual_row is not None
                            and bool(dual_row.get("binding", False))
                        ),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "v26_dual_checks.csv", index=False)
    stable = table[(~table.kink) & (table.identified) & (table.dual.abs() > 1.0)]
    identified = table[table.identified]
    summary = dict(
        cases=int(len(table)),
        identified_cases=int(len(identified)),
        stable_cases=int(len(stable)),
        kink_cases=int(table.kink.sum()),
        below_floor_cases=int((~table.above_floor).sum()),
        power_limited_cases=int(table.power_limited.sum()),
        mean_relative_error=float(stable.relative_error.mean())
        if len(stable)
        else float("nan"),
        median_relative_error=float(stable.relative_error.median())
        if len(stable)
        else float("nan"),
        p95_relative_error=float(stable.relative_error.quantile(0.95))
        if len(stable)
        else float("nan"),
        max_relative_error=float(stable.relative_error.max())
        if len(stable)
        else float("nan"),
        mean_dual_identified=float(identified.dual.mean())
        if len(identified)
        else float("nan"),
    )
    (OUT / "v26_dual_checks.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))
    if len(stable):
        print(stable.sort_values("relative_error", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--h", type=float, default=0.02)
    args = parser.parse_args()
    main(h=args.h)
