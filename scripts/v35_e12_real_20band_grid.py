"""V35 E12b: event grid for the real 20-band value-based curve.

Same model as E12, but across three frozen events.  The question is whether any
real 20-band value-based bid with an explicit adaptive cap is not
common-concave representable.  A non-representable cell would be a genuine
exposure; representable cells are the expected result for a value-based LP.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.model import DT, Battery
from solar_bidding.scenario_lp import (
    extract_trailing_scenarios,
    solve_hypograph_continuation_scenario_lp_bid,
)
from v25_common import hand_cuts, load_event
from v35_common import feasible, simplex_vertices
from v35_e12_real_20band import band_vector

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def run_event(event: str) -> list[dict]:
    frame, start, _steps, _terminal, _spec = load_event(event)
    t = start + 120
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    discharge_grid = np.geomspace(50.0, 20300.0, 20)
    charge_grid = np.geomspace(10.0, 2000.0, 10)
    slopes, intercepts = hand_cuts(110.0, 40.0, capacity=battery.capacity_mwh)
    energies = [4.0, 8.0, 12.0, 16.0]
    scenarios = np.array(
        sorted(
            set(
                np.quantile(
                    extract_trailing_scenarios(frame, t, num_scenarios=48),
                    [0.05, 0.2, 0.4, 0.6, 0.8, 0.95],
                ).tolist()
                + [15000.0]
            )
        )
    )
    weights = np.ones(len(scenarios)) / len(scenarios)
    masks = (scenarios[:, None] >= discharge_grid[None, :]).astype(float)
    coeff = (weights[:, None] * masks * scenarios[:, None]).sum(axis=0)
    rows = []
    for name, cap, ladder in (
        ("absolute_cap_2", 2.0, None),
        ("fixed_4_4_4_0", None, [(350.0, 4.0), (1500.0, 4.0), (5000.0, 4.0), (15000.0, 0.0)]),
    ):
        quantities = []
        charge_totals = []
        for energy in energies:
            bid = solve_hypograph_continuation_scenario_lp_bid(
                frame, t, energy, battery,
                slopes=slopes, intercepts=intercepts, beta_cvar=0.05,
                p_c_grid=charge_grid, p_d_grid=discharge_grid,
                absolute_cap_mwh=cap, absolute_cap_threshold=5000.0,
                reserve_ladder=ladder,
            )
            quantities.append(band_vector(bid, discharge_grid, battery.eta_discharge))
            charge_totals.append(
                float(sum(b.mw for b in bid.consumption_bands) * DT / battery.eta_charge)
            )
        states = [
            dict(energy=float(e), q=np.asarray(q), c=coeff)
            for e, q in zip(energies, quantities)
        ]
        vertices = [
            simplex_vertices(
                len(discharge_grid),
                min(battery.power_mw * DT / battery.eta_discharge, e),
            )
            for e in energies
        ]
        representable = feasible(
            states, vertices, masks, scenarios, weights, monotone=True
        )
        rows.append(
            dict(
                event=event,
                controller=name,
                representable=bool(representable),
                max_charge=max(charge_totals),
            )
        )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events = [
        "v27_val_2024_05_long_highopp",
        "v27_val_2024_06_calm",
        "v27_val_2024_09_single15k",
        "v27_val_2025_06_long_highopp",
    ]
    rows = []
    for event in events:
        rows.extend(run_event(event))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e12_real_20band_grid.csv", index=False)
    summary = (
        frame.groupby("controller")
        .agg(cells=("representable", "size"), non_representable=("representable", lambda x: int((~x).sum())))
        .reset_index()
    )
    payload = dict(
        events=events,
        summary=summary.to_dict("records"),
        note=(
            "Real 20-band value-based LP on frozen events. Non-representable "
            "cells would be genuine structural exposures; representable cells "
            "are the expected result for a value-based LP."
        ),
    )
    (OUT / "v35_e12_real_20band_grid.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
