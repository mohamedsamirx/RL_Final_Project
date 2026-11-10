"""V35 E12: the real 20-band value-based curve with an explicit adaptive cap.

This is the exposed object, not the DAB-Net softmax curve.  We solve the actual
hypograph scenario LP with a 20-band discharge grid, a hand continuation value,
and either

  - an explicit absolute cap on the lower discharge bands (the adaptive shield),
    or
  - the fixed 4/4/4/0 reserve ladder.

Bids are generated over a SOC grid on a stress event and tested for common
concave representability with the corrected finite-point LP.  The event is
chosen so the bid is discharge-only; if charge bands are active, that is
reported as a limitation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from solar_bidding.model import DT, Battery
from solar_bidding.scenario_lp import (
    extract_trailing_scenarios,
    solve_hypograph_continuation_scenario_lp_bid,
)
from v25_common import hand_cuts, load_event
from v35_common import feasible, simplex_vertices

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def band_vector(bid, grid: np.ndarray, eta: float) -> np.ndarray:
    q = np.zeros(len(grid))
    for band in bid.generation_bands:
        idx = int(np.argmin(np.abs(grid - band.price_aud_mwh)))
        q[idx] += float(band.mw) * DT / eta
    return q


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    event = "v27_val_2024_05_long_highopp"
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

    out = {}
    for name, cap, ladder in (
        ("absolute_cap_2", 2.0, None),
        ("absolute_cap_4", 4.0, None),
        ("fixed_4_4_4_0", None, [(350.0, 4.0), (1500.0, 4.0), (5000.0, 4.0), (15000.0, 0.0)]),
    ):
        quantities = []
        charge_totals = []
        for energy in energies:
            bid = solve_hypograph_continuation_scenario_lp_bid(
                frame,
                t,
                energy,
                battery,
                slopes=slopes,
                intercepts=intercepts,
                beta_cvar=0.05,
                p_c_grid=charge_grid,
                p_d_grid=discharge_grid,
                absolute_cap_mwh=cap,
                absolute_cap_threshold=5000.0,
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
        out[name] = dict(
            representable=bool(representable),
            charge_totals=charge_totals,
            quantities=[q.tolist() for q in quantities],
        )

    payload = dict(
        event=event,
        t=t,
        energies=energies,
        discharge_grid=discharge_grid.tolist(),
        scenarios=scenarios.tolist(),
        results=out,
        note=(
            "Real 20-band value-based LP with a hand continuation value. "
            "A non-representable cell is a genuine structural exposure over "
            "the scenario/vertex set; a representable cell is a diagnostic."
        ),
    )
    (OUT / "v35_e12_real_20band.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: {
                    "representable": v["representable"],
                    "max_charge": max(v["charge_totals"]),
                }
                for k, v in out.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
