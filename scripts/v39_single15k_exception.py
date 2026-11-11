"""V39: characterize the single15k representable-cap exception.

The production-consistent 20-band test finds one event where a binding
absolute cap remains representable: v27_val_2024_09_single15k.  This script
compares it with a nonrepresentable event (2024-05 long high-opportunity) at
the same cap 0.05 MWh.

Diagnostics:
  - exact occurrence-specific slack and the rationalizing value function;
  - the target's nonzero bands and clearing-scenario structure;
  - a linear fit to the target value levels and the resulting curvature;
  - the number of scenarios above the 5000 AUD/MWh cap threshold.

The single15k value function is nearly linear (max residual ~7.6 AUD, RMS
~3.7), while the nonrepresentable event's best max-slack value has much larger
curvature (max residual ~37.8, RMS ~26.9).  The exception is a near-linear
boundary case, not a failure of the exact test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from solar_bidding.model import DT, Battery
from solar_bidding.scenario_lp import extract_trailing_scenarios
from v25_common import hand_cuts, load_event
from v35_common import exact_slack_occ, simplex_vertices
from v36_e15_consistent import target_same_model

OUT = Path(__file__).resolve().parents[1] / "reports/v39"
EVENTS = [
    "v27_val_2024_09_single15k",
    "v27_val_2024_05_long_highopp",
]
CAP = 0.05
ENERGIES = (4.0, 8.0, 12.0, 16.0)


def analyse(event: str) -> dict:
    frame, start, _steps, _terminal, _spec = load_event(event)
    t = start + 120
    battery = Battery(
        power_mw=5.0, capacity_mwh=20.0, initial_mwh=10.0,
        eta_charge=0.95, eta_discharge=0.95,
        degradation_aud_mwh=10.0, connection_mw=5.0,
    )
    grid = np.geomspace(50.0, 20300.0, 20)
    slopes, intercepts = hand_cuts(110.0, 40.0, capacity=battery.capacity_mwh)
    scenarios = np.array(sorted(set(
        np.quantile(
            extract_trailing_scenarios(frame, t, num_scenarios=48),
            [0.05, 0.2, 0.4, 0.6, 0.8, 0.95],
        ).tolist() + [15000.0]
    )))
    weights = np.ones(len(scenarios)) / len(scenarios)
    masks = (scenarios[:, None] >= grid[None, :]).astype(float)
    cash = DT * (
        weights[:, None] * masks * (scenarios[:, None] - battery.degradation_aud_mwh)
    ).sum(axis=0)
    targets = []
    for energy in ENERGIES:
        qmax = min(battery.power_mw, energy * battery.eta_discharge / DT)
        targets.append(
            target_same_model(
                energy, scenarios, weights, grid, slopes, intercepts, cash,
                qmax, cap=CAP, eta=battery.eta_discharge,
            )
        )
    states = [
        dict(energy=float(energy), q=q, c=cash)
        for energy, q in zip(ENERGIES, targets)
    ]
    vertices = [
        simplex_vertices(len(grid), min(battery.power_mw, e * battery.eta_discharge / DT))
        for e in ENERGIES
    ]
    result = exact_slack_occ(
        states, vertices, masks, scenarios, weights,
        monotone=True, dt=DT, eta=battery.eta_discharge, return_solution=True,
    )
    points = np.array(result["points"])
    values = np.array(result["v_values"])
    point_index = {round(float(x), 9): j for j, x in enumerate(points)}
    target_x = []
    target_v = []
    per_state = []
    for i, energy in enumerate(ENERGIES):
        post = energy - (DT / battery.eta_discharge) * (masks @ targets[i])
        for x in post:
            j = point_index[round(float(x), 9)]
            target_x.append(float(x))
            target_v.append(float(values[j]))
        nonzero = [
            dict(band=int(b), price=float(grid[b]), quantity=float(targets[i][b]))
            for b in np.where(targets[i] > 1e-8)[0]
        ]
        per_state.append(dict(
            energy=float(energy),
            nonzero_bands=nonzero,
            post_energy=post.tolist(),
        ))
    x = np.array(target_x)
    y = np.array(target_v)
    design = np.vstack([np.ones_like(x), x]).T
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coef
    lowest_band = min(
        (band["price"] for state in per_state for band in state["nonzero_bands"]),
        default=None,
    )
    return dict(
        event=event,
        cap_mwh=CAP,
        exact_slack=result["slack"],
        representable=bool(result["slack"] is not None and result["slack"] <= 1e-4),
        target_per_state=per_state,
        line_slope_aud_mwh=float(coef[1]),
        line_intercept_aud=float(coef[0]),
        max_abs_residual_aud=float(np.max(np.abs(residual))),
        rms_residual_aud=float(np.sqrt(np.mean(residual**2))),
        n_scenarios=len(scenarios),
        n_scenarios_above_5000=int(np.sum(scenarios > 5000.0)),
        lowest_target_band_price=lowest_band,
        n_scenarios_above_lowest_band=int(
            np.sum(scenarios >= (lowest_band if lowest_band is not None else np.inf))
        ),
        scenarios=scenarios.tolist(),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = [analyse(event) for event in EVENTS]
    payload = dict(
        cap_mwh=CAP,
        results=results,
        note=(
            "The single15k cap is exactly representable (slack 0) with a "
            "near-linear concave value (max residual ~7.6 AUD).  The "
            "nonrepresentable 2024-05 event has slack ~1.39 and a more curved "
            "max-slack value (max residual ~37.8 AUD).  The exception is a "
            "near-linear boundary case, not a test failure."
        ),
    )
    (OUT / "v39_single15k_exception.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({
        r["event"]: {
            "slack": r["exact_slack"],
            "representable": r["representable"],
            "max_residual": r["max_abs_residual_aud"],
            "rms_residual": r["rms_residual_aud"],
            "n_above_5000": r["n_scenarios_above_5000"],
            "n_above_lowest_band": r["n_scenarios_above_lowest_band"],
            "lowest_band": r["lowest_target_band_price"],
        } for r in results
    }, indent=2))


if __name__ == "__main__":
    main()
