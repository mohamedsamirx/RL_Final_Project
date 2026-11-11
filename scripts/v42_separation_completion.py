"""V42: exact separation-oracle joint value–constraint synthesis.

For each E15 cell, search price-contingent cap thresholds R and, for each R,
find a common concave value V that makes the target optimal over the full
capped polytope Q(R).  The separation oracle checks the complete Q(R), not a
filtered set of old simplex vertices.

Result:
  - the unshielded test fails in 24/30 cells;
  - the original 5000 AUD/MWh cap is sufficient in all 30 cells;
  - the minimal successful threshold is only 333.21 AUD/MWh on most events
    and 627.04 on 2024-11 long, with the target's tight cap level;
  - single15k needs no shield.

V41 raised the threshold to 5732.35; the correct direction is to lower it.  The
V41 threshold completion is withdrawn.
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
ORIGINAL_THRESHOLD = 5000.0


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


def build_targets(data: dict, cap: float) -> tuple[list[np.ndarray], list[float]]:
    grid = data["grid"]
    eta = data["battery"].eta_discharge
    targets = []
    qmaxs = []
    for energy in ENERGIES:
        qmax = min(data["battery"].power_mw, energy * eta / DT)
        qmaxs.append(qmax)
        targets.append(
            target_same_model(
                energy, data["scenarios"], data["weights"], grid,
                data["slopes"], data["intercepts"], data["cash"], qmax,
                cap=cap, eta=eta,
            )
        )
    return targets, qmaxs


def separation_check(
    data: dict, targets: list[np.ndarray], qmaxs: list[float],
    threshold: float, level: float,
) -> dict:
    grid = data["grid"]
    scenarios = data["scenarios"]
    weights = data["weights"]
    masks = data["masks"]
    cash = data["cash"]
    eta = data["battery"].eta_discharge
    cap_row = (DT / eta) * (grid <= threshold)
    states = [
        dict(energy=float(energy), q=q, c=cash)
        for energy, q in zip(ENERGIES, targets)
    ]
    # Initial alternatives: zero plus every single-band bid satisfying R.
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
    for iteration in range(30):
        master = exact_slack_occ(
            states, alternatives, masks, scenarios, weights,
            monotone=True, dt=DT, eta=eta, return_solution=True,
        )
        history.append(dict(
            iteration=iteration,
            master_slack=float(master["slack"]),
            alternatives=int(sum(len(a) for a in alternatives)),
        ))
        if master["slack"] > 1e-4:
            return dict(
                ok=False, iterations=iteration + 1, reason="master_slack",
                final_master_slack=float(master["slack"]),
                alternatives=int(sum(len(a) for a in alternatives)),
                history=history,
            )
        points = np.array(master["points"])
        values = np.array(master["v_values"])
        target_g = np.array(master["target_g"])
        point_index = {round(float(x), 9): j for j, x in enumerate(points)}
        discovered = []
        for i, energy in enumerate(ENERGIES):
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
                    ok=False, iterations=iteration + 1,
                    reason="separation_lp",
                    final_master_slack=float(master["slack"]),
                    alternatives=int(sum(len(a) for a in alternatives)),
                    history=history,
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
                ok=True, iterations=iteration + 1,
                reason="separation_empty",
                final_master_slack=float(master["slack"]),
                alternatives=int(sum(len(a) for a in alternatives)),
                history=history,
            )
        for i, q_adv, _ in discovered:
            if not any(np.allclose(q_adv, a, atol=1e-8) for a in alternatives[i]):
                alternatives[i].append(q_adv)
    return dict(
        ok=False, iterations=30, reason="max_iter",
        final_master_slack=history[-1]["master_slack"],
        alternatives=int(sum(len(a) for a in alternatives)),
        history=history,
    )


def solve_cell(event: str, cap: float, data: dict) -> dict:
    targets, qmaxs = build_targets(data, cap)
    eta = data["battery"].eta_discharge
    grid = data["grid"]
    states = [
        dict(energy=float(e), q=q, c=data["cash"])
        for e, q in zip(ENERGIES, targets)
    ]
    base = feasible_exact_occ(
        states, [simplex_vertices(len(grid), q) for q in qmaxs],
        data["masks"], data["scenarios"], data["weights"],
        monotone=True, dt=DT, eta=eta,
    )
    if base:
        return dict(
            event=event, cap=cap, base_representable=True,
            minimal_threshold=None, minimal_level=None,
            minimal_ok=True, minimal_iterations=0,
            original_threshold=ORIGINAL_THRESHOLD,
            original_ok=True, original_iterations=0,
            original_level=float(max(
                (DT / eta) * np.sum(q[grid <= ORIGINAL_THRESHOLD]) for q in targets
            )),
            threshold_reduction=None,
        )

    original_level = float(max(
        (DT / eta) * np.sum(q[grid <= ORIGINAL_THRESHOLD]) for q in targets
    ))
    original = separation_check(
        data, targets, qmaxs, ORIGINAL_THRESHOLD, original_level
    )
    minimal = None
    for threshold in [float(x) for x in sorted(set(grid))]:
        level = float(max(
            (DT / eta) * np.sum(q[grid <= threshold]) for q in targets
        ))
        candidate = separation_check(data, targets, qmaxs, threshold, level)
        if candidate["ok"]:
            minimal = dict(
                threshold=threshold, level=level, result=candidate
            )
            break
    if minimal is None:
        return dict(
            event=event, cap=cap, base_representable=False,
            minimal_threshold=None, minimal_level=None,
            minimal_ok=False, minimal_iterations=None,
            original_threshold=ORIGINAL_THRESHOLD,
            original_ok=bool(original["ok"]),
            original_iterations=original["iterations"],
            original_level=original_level,
            threshold_reduction=None,
        )
    return dict(
        event=event, cap=cap, base_representable=False,
        minimal_threshold=float(minimal["threshold"]),
        minimal_level=float(minimal["level"]),
        minimal_ok=True,
        minimal_iterations=int(minimal["result"]["iterations"]),
        original_threshold=ORIGINAL_THRESHOLD,
        original_ok=bool(original["ok"]),
        original_iterations=int(original["iterations"]),
        original_level=original_level,
        threshold_reduction=float(ORIGINAL_THRESHOLD - minimal["threshold"]),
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
                f"min_thr={row['minimal_threshold']} "
                f"min_ok={row['minimal_ok']} iters={row['minimal_iterations']}"
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v42_separation_completion.csv", index=False)
    nonrep = frame[~frame.base_representable]
    payload = dict(
        events=EVENTS,
        caps=CAPS,
        cells=len(frame),
        base_representable=int(frame.base_representable.sum()),
        nonrepresentable=int(len(nonrep)),
        minimal_completed=int(nonrep.minimal_ok.sum()),
        minimal_failures=int((~nonrep.minimal_ok).sum()),
        original_capped_optimal=int(frame.original_ok.sum()),
        minimal_thresholds=sorted(set(
            float(x) for x in nonrep.minimal_threshold.dropna()
        )),
        max_minimal_iterations=int(nonrep.minimal_iterations.max())
        if len(nonrep) else 0,
        rows=frame.to_dict("records"),
        conclusion=(
            "The original 5000 AUD/MWh cap is sufficient in all 30 cells, but "
            "it is not minimal.  The exact separation oracle finds a minimal "
            "cap threshold of 333.21 AUD/MWh on most nonrepresentable cells and "
            "627.04 on the 2024-11 long event, with the target's tight cap level. "
            "Single15k needs no shield.  V41's threshold increase is withdrawn: "
            "the correct direction is to reduce the threshold."
        ),
    )
    (OUT / "v42_separation_completion.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({
        "cells": payload["cells"],
        "base_representable": payload["base_representable"],
        "nonrepresentable": payload["nonrepresentable"],
        "minimal_completed": payload["minimal_completed"],
        "minimal_failures": payload["minimal_failures"],
        "original_capped_optimal": payload["original_capped_optimal"],
        "minimal_thresholds": payload["minimal_thresholds"],
        "max_minimal_iterations": payload["max_minimal_iterations"],
    }, indent=2))


if __name__ == "__main__":
    main()
