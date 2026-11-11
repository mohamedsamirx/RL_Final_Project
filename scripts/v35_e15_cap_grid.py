"""V35 E15: sharper real-event/cap grid for the 20-band value-based curve.

E12b found 0 non-representable cells for caps 2/4 on four events.  This grid
sweeps six cap levels (0.05-0.40 MWh below 5,000) on five frozen events, plus
the fixed 4/4/4/0 control, and tests common-concave representability at four
SOC levels.  The purpose is to decide whether any real 20-band cap is exposed,
not to propose another architecture.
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
from v35_common import best_max_regret, feasible, simplex_vertices
from v35_e12_real_20band import band_vector

OUT = Path(__file__).resolve().parents[1] / "reports/v35"
EVENTS = [
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2025_06_long_highopp",
]
CAPS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]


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
    controllers = [(f"absolute_cap_{c:.2f}", c, None) for c in CAPS]
    controllers.append(
        ("fixed_4_4_4_0", None, [(350.0, 4.0), (1500.0, 4.0), (5000.0, 4.0), (15000.0, 0.0)])
    )
    for name, cap, ladder in controllers:
        quantities = []
        for energy in energies:
            bid = solve_hypograph_continuation_scenario_lp_bid(
                frame, t, energy, battery,
                slopes=slopes, intercepts=intercepts, beta_cvar=0.05,
                p_c_grid=charge_grid, p_d_grid=discharge_grid,
                absolute_cap_mwh=cap, absolute_cap_threshold=5000.0,
                reserve_ladder=ladder,
            )
            quantities.append(band_vector(bid, discharge_grid, battery.eta_discharge))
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
        regret = None
        if not representable:
            regret = best_max_regret(
                states, vertices, masks, scenarios, weights, monotone=True
            ).get("best_max_regret")
        rows.append(
            dict(
                event=event,
                controller=name,
                representable=bool(representable),
                regret=regret,
            )
        )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for event in EVENTS:
        rows.extend(run_event(event))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e15_cap_grid.csv", index=False)
    summary = (
        frame.groupby("controller")
        .agg(
            cells=("representable", "size"),
            non_representable=("representable", lambda x: int((~x).sum())),
            median_regret=("regret", "median"),
        )
        .reset_index()
    )
    payload = dict(
        events=EVENTS,
        caps=CAPS,
        summary=summary.to_dict("records"),
        note=(
            "Sharper real-event/cap grid for the 20-band value-based curve. "
            "A non-representable cell is a genuine exposure; zero is the "
            "expected result for a smooth value-based LP."
        ),
    )
    (OUT / "v35_e15_cap_grid.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
