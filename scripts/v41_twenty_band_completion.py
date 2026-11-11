"""V41: 20-band certificate-guided structural completion.

For each nonrepresentable E15 cell, use the occurrence-specific inverse
certificate to identify the single-band alternatives that beat the target.
Then search a small family of price-contingent constraints for the smallest
set that excludes those alternatives while keeping the target feasible, and
verify the completed candidate set with the exact inverse test.

Candidate constraints:

  - cumulative cap at threshold ``t``:
        (dt/eta) * sum(q_b : p_b < t) <= max_i target_usage_i(t)
  - individual band cap for a band where the target uses less than qmax:
        q_b <= max_i target_q_i[b]

The target bid is unchanged; the completion is an implementation constraint.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.model import DT, Battery
from solar_bidding.scenario_lp import extract_trailing_scenarios
from v25_common import hand_cuts, load_event
from v35_common import feasible_exact_occ, simplex_vertices
from v36_e15_consistent import CAPS, EVENTS, target_same_model

OUT = Path(__file__).resolve().parents[1] / "reports/v41"
ENERGIES = (4.0, 8.0, 12.0, 16.0)


def build_event(event: str) -> dict:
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
    return dict(
        grid=grid,
        scenarios=scenarios,
        weights=weights,
        masks=masks,
        cash=cash,
        battery=battery,
        slopes=slopes,
        intercepts=intercepts,
    )


def target_set(data: dict, cap: float) -> tuple[list[np.ndarray], list[list[np.ndarray]]]:
    targets = []
    vertices = []
    for energy in ENERGIES:
        qmax = min(data["battery"].power_mw, energy * data["battery"].eta_discharge / DT)
        targets.append(
            target_same_model(
                energy, data["scenarios"], data["weights"], data["grid"],
                data["slopes"], data["intercepts"], data["cash"], qmax,
                cap=cap, eta=data["battery"].eta_discharge,
            )
        )
        vertices.append(simplex_vertices(len(data["grid"]), qmax))
    return targets, vertices


def constraint_family(
    targets: list[np.ndarray], data: dict
) -> list[tuple[str, callable]]:
    grid = data["grid"]
    eta = data["battery"].eta_discharge
    n = len(grid)
    family: list[tuple[str, callable]] = []
    # Cumulative caps at every grid threshold at or above 5000.
    for threshold in [float(x) for x in grid if x >= 5000.0]:
        level = max(
            float((DT / eta) * np.sum(q[grid < threshold])) for q in targets
        )
        family.append((
            f"cap<{threshold:.1f}@{level:.4f}",
            lambda q, threshold=threshold, level=level, grid=grid, eta=eta: (
                (DT / eta) * np.sum(q[grid < threshold]) <= level + 1e-9
            ),
        ))
    # Individual caps on every band where the target uses less than qmax.
    for b in range(n):
        upper = max(float(q[b]) for q in targets)
        if upper <= 1e-9 or upper >= data["battery"].power_mw - 1e-9:
            continue
        family.append((
            f"band{b}@price{grid[b]:.1f}@{upper:.4f}",
            lambda q, b=b, upper=upper: q[b] <= upper + 1e-9,
        ))
    return family


def completion_for_cell(event: str, cap: float, data: dict) -> dict:
    targets, base_vertices = target_set(data, cap)
    states = [
        dict(energy=float(e), q=q, c=data["cash"])
        for e, q in zip(ENERGIES, targets)
    ]
    base = feasible_exact_occ(
        states, base_vertices, data["masks"], data["scenarios"], data["weights"],
        monotone=True, dt=DT, eta=data["battery"].eta_discharge,
    )
    if base:
        return dict(event=event, cap=cap, base_representable=True,
                    completion=[], completed_n=0, completed_feasible=True)

    family = constraint_family(targets, data)
    # Try single constraints, then pairs.
    for size in (1, 2):
        for subset in itertools.combinations(family, size):
            checks = [check for _, check in subset]
            if not all(check(q) for check in checks for q in targets):
                continue
            filtered = [
                [q for q in vertices if all(check(q) for check in checks)]
                for vertices in base_vertices
            ]
            feasible = feasible_exact_occ(
                states, filtered, data["masks"], data["scenarios"], data["weights"],
                monotone=True, dt=DT, eta=data["battery"].eta_discharge,
            )
            if feasible:
                return dict(
                    event=event,
                    cap=cap,
                    base_representable=False,
                    completion=[name for name, _ in subset],
                    completed_n=sum(len(v) for v in filtered),
                    completed_feasible=True,
                )
    return dict(
        event=event,
        cap=cap,
        base_representable=False,
        completion=None,
        completed_n=0,
        completed_feasible=False,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for event in EVENTS:
        data = build_event(event)
        for cap in CAPS:
            row = completion_for_cell(event, cap, data)
            rows.append(row)
            print(
                f"{event:38s} cap={cap:.2f} base={row['base_representable']} "
                f"completion={row['completion']} feasible={row['completed_feasible']}"
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v41_twenty_band_completion.csv", index=False)
    completed = frame[frame.completed_feasible & ~frame.base_representable]
    payload = dict(
        events=EVENTS,
        caps=CAPS,
        cells=len(frame),
        base_representable=int(frame.base_representable.sum()),
        nonrepresentable=int((~frame.base_representable).sum()),
        completed=int(len(completed)),
        completion_failures=frame[
            (~frame.base_representable) & (~frame.completed_feasible)
        ].to_dict("records"),
        rows=frame.to_dict("records"),
        note=(
            "The completion is a price-contingent constraint set that excludes "
            "the single-band alternatives beating the target under the best "
            "common concave value.  The target bid is unchanged.  Infeasibility "
            "over the filtered candidate set is a genuine certificate; the "
            "completion is the structural implementation of the target."
        ),
    )
    (OUT / "v41_twenty_band_completion.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({
        "cells": payload["cells"],
        "base_representable": payload["base_representable"],
        "nonrepresentable": payload["nonrepresentable"],
        "completed": payload["completed"],
        "failures": len(payload["completion_failures"]),
    }, indent=2))


if __name__ == "__main__":
    main()
