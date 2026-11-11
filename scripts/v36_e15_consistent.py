"""V36: same-model re-test of the 20-band adaptive-cap exposure.

The V35 E15 target was generated in the full LP (charging, CVaR, trailing
scenarios) but tested in a reduced discharge-only model.  That mismatch can
create a spurious gap.  Here the target generation and the inverse test use the
**same** model:

  - same 20-band discharge grid;
  - same seven quantile scenarios and equal weights;
  - same hand piecewise-linear concave V0;
  - same risk-neutral objective;
  - same production cash coefficient c_b = dt * E[1{pi >= band} (pi - wear)]
    in target generation and in the inverse test;
  - same absolute-cap or fixed-ladder shield.

The inverse test is the exact KKT/normal-cone condition.  Infeasibility is a
valid representability failure for this model; feasibility is an exact positive
certificate for a piecewise-linear concave V.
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
from v35_common import exact_slack_occ, feasible_exact_occ, simplex_vertices

OUT = Path(__file__).resolve().parents[1] / "reports/v36"
EVENTS = [
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2025_06_long_highopp",
]
CAPS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
FIXED_LADDER = [(350.0, 4.0), (1500.0, 4.0), (5000.0, 4.0), (15000.0, 0.0)]


def target_same_model(
    energy: float,
    scenarios: np.ndarray,
    weights: np.ndarray,
    grid: np.ndarray,
    slopes: np.ndarray,
    intercepts: np.ndarray,
    cash: np.ndarray,
    qmax: float,
    *,
    cap: float | None = None,
    ladder: list[tuple[float, float]] | None = None,
    eta: float = 0.95,
) -> np.ndarray:
    masks = (scenarios[:, None] >= grid[None, :]).astype(float)
    n, s_count = len(grid), len(scenarios)
    n_vars = n + s_count
    c_obj = np.zeros(n_vars)
    # cash is the production per-MW expected cash coefficient:
    # dt * E[1{pi >= band} (pi - wear)].  Target generation and the
    # inverse test must use the same coefficient.
    c_obj[:n] = cash
    c_obj[n:] = weights
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    # total capacity
    row = np.zeros(n_vars)
    row[:n] = 1.0
    rows.append(row)
    rhs.append(qmax)
    # absolute cap on energy offered below 5000
    if cap is not None:
        row = np.zeros(n_vars)
        row[:n] = (DT / eta) * (grid < 5000.0)
        rows.append(row)
        rhs.append(cap)
    # fixed reserve ladder: cumulative discharge below each threshold
    if ladder:
        for threshold, reserve in ladder:
            if reserve <= 0:
                continue
            row = np.zeros(n_vars)
            row[:n] = (DT / eta) * (grid < threshold)
            rows.append(row)
            rhs.append(max(0.0, energy - reserve))
    # hypograph cuts z_s <= a_k (E - dt/eta M_s q) + b_k
    for s in range(s_count):
        for a, b in zip(slopes, intercepts):
            row = np.zeros(n_vars)
            row[:n] = a * (DT / eta) * masks[s]
            row[n + s] = 1.0
            rows.append(row)
            rhs.append(float(a * energy + b))
    res = linprog(
        -c_obj,
        A_ub=np.array(rows),
        b_ub=np.array(rhs),
        bounds=[(0.0, qmax)] * n + [(None, None)] * s_count,
        method="highs",
    )
    if not res.success:
        return np.zeros(n)
    q = np.maximum(res.x[:n], 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for event in EVENTS:
        frame, start, _steps, _terminal, _spec = load_event(event)
        t = start + 120
        battery = Battery(
            power_mw=5.0, capacity_mwh=20.0, initial_mwh=10.0,
            eta_charge=0.95, eta_discharge=0.95,
            degradation_aud_mwh=10.0, connection_mw=5.0,
        )
        grid = np.geomspace(50.0, 20300.0, 20)
        slopes, intercepts = hand_cuts(110.0, 40.0, capacity=battery.capacity_mwh)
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
        masks = (scenarios[:, None] >= grid[None, :]).astype(float)
        # Production cash coefficient: dt * E[1{pi >= band} (pi - wear)].
        c = DT * (
            weights[:, None] * masks * (scenarios[:, None] - battery.degradation_aud_mwh)
        ).sum(axis=0)
        energies = [4.0, 8.0, 12.0, 16.0]
        controllers = [(f"cap_{c:.2f}", c, None) for c in CAPS]
        controllers.append(("fixed_4_4_4_0", None, FIXED_LADDER))
        for name, cap, ladder in controllers:
            targets = []
            for energy in energies:
                # Decision variables are MW; maximum discharge power is
                # min(P_max, E * eta / dt).
                qmax_i = min(
                    battery.power_mw,
                    energy * battery.eta_discharge / DT,
                )
                targets.append(
                    target_same_model(
                        energy, scenarios, weights, grid, slopes, intercepts,
                        c, qmax_i, cap=cap, ladder=ladder,
                        eta=battery.eta_discharge,
                    )
                )
            states = [
                dict(energy=float(e), q=q, c=c) for e, q in zip(energies, targets)
            ]
            vertices = [
                simplex_vertices(
                    len(grid),
                    min(battery.power_mw, e * battery.eta_discharge / DT),
                )
                for e in energies
            ]
            cap_used = max(
                float((DT / battery.eta_discharge) * np.sum(q[grid < 5000.0]))
                for q in targets
            ) if cap is not None else None
            feasible = feasible_exact_occ(
                states, vertices, masks, scenarios, weights, monotone=True,
                dt=DT, eta=battery.eta_discharge, tol=1e-6,
            )
            slack = None
            if not feasible:
                slack = exact_slack_occ(
                    states, vertices, masks, scenarios, weights, monotone=True,
                    dt=DT, eta=battery.eta_discharge,
                )["slack"]
            rows.append(
                dict(event=event, controller=name, representable=bool(feasible),
                     slack=slack, cap_used=cap_used)
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v36_e15_consistent.csv", index=False)
    summary = (
        frame.groupby("controller")
        .agg(cells=("representable", "size"),
             non_representable=("representable", lambda x: int((~x).sum())),
             median_slack=("slack", "median"))
        .reset_index()
    )
    payload = dict(
        events=EVENTS,
        caps=CAPS,
        summary=summary.to_dict("records"),
        note=(
            "Same-model target generation and exact KKT inverse test; "
            "discharge-only, risk-neutral, seven quantile scenarios, hand V0; "
            "production cash c_b = dt * E[1{pi >= band} (pi - wear)] used in "
            "both target generation and the inverse test. This removes the V35 "
            "model mismatch and the V36.1 target/inverse objective inconsistency."
        ),
    )
    (OUT / "v36_e15_consistent.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
