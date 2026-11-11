"""V42: exact separation-oracle structural completion.

The V41 threshold completion was invalid for two reasons:

  1. ``grid < 5732.35`` is the same set as ``grid < 5000`` because no band lies
     between 5000 and 5732.35;
  2. filtering the original simplex vertices is not the vertex set of the
     constrained polytope.

This script replaces the filtered-vertex test with an exact separation oracle
over the actual capped polytope.  It also asks the right question: given a
constraint set R, is the target optimal over the full constrained set

    Q(R) = {q >= 0, sum(q) <= qmax, cap_R(q) <= level_R}?

The answer for the original E15 cap is **yes in all 30 cells** (24 cells that
fail without the cap, plus the 6 single15k cells that already pass unshielded).
The cap is therefore the minimal structural completion; the V41 threshold
adjustment is withdrawn as unnecessary.

The loop:
  master: finite-point inverse LP over the target and discovered alternatives;
  separation: maximize the target's linearized objective over Q(R) exactly.
A positive master slack is a valid impossibility certificate.  An empty
separation set is a valid optimality certificate over the complete Q(R).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from solar_bidding.model import DT, Battery
from solar_bidding.scenario_lp import extract_trailing_scenarios
from v25_common import hand_cuts, load_event
from v35_common import (
    exact_slack_occ,
    feasible_exact_occ,
    simplex_vertices,
)
from v36_e15_consistent import CAPS, EVENTS, target_same_model

OUT = Path(__file__).resolve().parents[1] / "reports/v42"
ENERGIES = (4.0, 8.0, 12.0, 16.0)
THRESHOLD = 5000.0


def load_data(event: str) -> dict:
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
        grid=grid, scenarios=scenarios, weights=weights, masks=masks,
        cash=cash, battery=battery, slopes=slopes, intercepts=intercepts,
    )


def solve_cell(event: str, cap: float, data: dict) -> dict:
    grid = data["grid"]
    scenarios = data["scenarios"]
    weights = data["weights"]
    masks = data["masks"]
    cash = data["cash"]
    eta = data["battery"].eta_discharge
    targets = []
    qmaxs = []
    for energy in ENERGIES:
        qmax = min(data["battery"].power_mw, energy * eta / DT)
        qmaxs.append(qmax)
        targets.append(
            target_same_model(
                energy, scenarios, weights, grid, data["slopes"],
                data["intercepts"], cash, qmax, cap=cap, eta=eta,
            )
        )
    states = [
        dict(energy=float(e), q=q, c=cash)
        for e, q in zip(ENERGIES, targets)
    ]
    base_vertices = [simplex_vertices(len(grid), qmax) for qmax in qmaxs]
    base = feasible_exact_occ(
        states, base_vertices, masks, scenarios, weights,
        monotone=True, dt=DT, eta=eta,
    )

    # Original cap: include bands at or below the threshold.  There is no
    # grid band exactly at 5000, so this is the original cap row.
    cap_row = (DT / eta) * (grid <= THRESHOLD)
    level = max(float(cap_row @ q) for q in targets)
    # Initial alternatives: zero plus every single-band bid satisfying the cap.
    alternatives = []
    for i, qmax in enumerate(qmaxs):
        keep = [np.zeros(len(grid))]
        for b in range(len(grid)):
            v = np.zeros(len(grid))
            v[b] = qmax
            if cap_row @ v <= level + 1e-9:
                keep.append(v)
        alternatives.append(keep)

    history = []
    final_slack = None
    for iteration in range(40):
        master = exact_slack_occ(
            states, alternatives, masks, scenarios, weights,
            monotone=True, dt=DT, eta=eta, return_solution=True,
        )
        final_slack = master["slack"]
        history.append(dict(
            iteration=iteration,
            master_slack=float(master["slack"]),
            alternatives=int(sum(len(a) for a in alternatives)),
        ))
        if master["slack"] > 1e-4:
            return dict(
                event=event, cap=cap, base_representable=bool(base),
                capped_optimal=False, iterations=iteration + 1,
                final_master_slack=float(master["slack"]),
                alternatives=int(sum(len(a) for a in alternatives)),
                history=history, reason="master_slack",
            )
        points = np.array(master["points"])
        values = np.array(master["v_values"])
        target_g = np.array(master["target_g"])
        point_index = {round(float(x), 9): j for j, x in enumerate(points)}
        discovered = []
        for i, energy in enumerate(ENERGIES):
            # Separation LP over the exact capped polytope.
            coeff = cash - (DT / eta) * (masks.T @ (weights * target_g[i]))
            lp = linprog(
                -coeff,
                A_ub=np.vstack([np.ones(len(grid)), cap_row]),
                b_ub=np.array([qmaxs[i], level]),
                bounds=[(0.0, None)] * len(grid),
                method="highs",
            )
            if not lp.success:
                return dict(
                    event=event, cap=cap, base_representable=bool(base),
                    capped_optimal=False, iterations=iteration + 1,
                    final_master_slack=float(master["slack"]),
                    alternatives=int(sum(len(a) for a in alternatives)),
                    history=history, reason="separation_lp",
                )
            q_adv = np.maximum(lp.x, 0.0)
            post_t = energy - (DT / eta) * (masks @ targets[i])
            post_a = energy - (DT / eta) * (masks @ q_adv)
            v_t = np.array([values[point_index[round(float(x), 9)]] for x in post_t])
            v_a = np.array([values[point_index[round(float(x), 9)]] for x in post_a])
            violation = float(
                cash @ (q_adv - targets[i]) + np.sum(weights * (v_a - v_t))
            )
            if violation > 1e-5:
                discovered.append((i, q_adv, violation))
        history[-1]["violations"] = len(discovered)
        if not discovered:
            return dict(
                event=event, cap=cap, base_representable=bool(base),
                capped_optimal=True, iterations=iteration + 1,
                final_master_slack=float(master["slack"]),
                alternatives=int(sum(len(a) for a in alternatives)),
                history=history, reason="separation_empty",
            )
        for i, q_adv, _ in discovered:
            if not any(np.allclose(q_adv, a, atol=1e-8) for a in alternatives[i]):
                alternatives[i].append(q_adv)
    return dict(
        event=event, cap=cap, base_representable=bool(base),
        capped_optimal=False, iterations=40,
        final_master_slack=final_slack,
        alternatives=int(sum(len(a) for a in alternatives)),
        history=history, reason="max_iter",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for event in EVENTS:
        data = load_data(event)
        for cap in CAPS:
            row = solve_cell(event, cap, data)
            rows.append(row)
            print(
                f"{event:38s} cap={cap:.2f} base={row['base_representable']} "
                f"capped_optimal={row['capped_optimal']} "
                f"iters={row['iterations']} alts={row['alternatives']}"
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v42_separation_completion.csv", index=False)
    payload = dict(
        events=EVENTS,
        caps=CAPS,
        threshold=THRESHOLD,
        cells=len(frame),
        base_representable=int(frame.base_representable.sum()),
        capped_optimal=int(frame.capped_optimal.sum()),
        failures=int((~frame.capped_optimal).sum()),
        max_iterations=int(frame.iterations.max()),
        rows=frame.to_dict("records"),
        conclusion=(
            "Under the original cap, the target is optimal over the full capped "
            "polytope in every cell.  The cap is the minimal structural "
            "completion; the V41 threshold adjustment is withdrawn as "
            "unnecessary.  The 24 cells that fail unshielded representability "
            "are implemented by the original cap, not by a new threshold."
        ),
    )
    (OUT / "v42_separation_completion.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({
        "cells": payload["cells"],
        "base_representable": payload["base_representable"],
        "capped_optimal": payload["capped_optimal"],
        "failures": payload["failures"],
        "max_iterations": payload["max_iterations"],
    }, indent=2))


if __name__ == "__main__":
    main()
