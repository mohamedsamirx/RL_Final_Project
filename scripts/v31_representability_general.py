"""V31: exact representability search, general B-band / S-scenario LP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT = Path(__file__).resolve().parents[1] / "reports/v31"


def vertices(n_bands: int, qmax: float) -> list[np.ndarray]:
    out = [np.zeros(n_bands)]
    for b in range(n_bands):
        q = np.zeros(n_bands)
        q[b] = qmax
        out.append(q)
    return out


def energies(q, energy, masks, dt, eta):
    return energy - (dt / eta) * (masks @ q)


def immediate(masks, prices, weights, dt, wear):
    return dt * (weights[:, None] * masks * (prices[:, None] - wear)).sum(axis=0)


def shielded_bid(coefficients, energy, reserves, thresholds, bands, qmax):
    n = len(bands)
    a_ub = [np.ones(n)]
    b_ub = [qmax]
    for threshold, reserve in zip(thresholds, reserves):
        row = (bands < threshold).astype(float)
        a_ub.append(row)
        b_ub.append(max(0.0, energy - reserve))
    result = linprog(
        -coefficients,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=[(0.0, qmax)] * n,
        method="highs",
    )
    if not result.success:
        return np.zeros(n)
    q = np.maximum(result.x, 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def feasible(states, masks, prices, weights, dt, eta, qmax):
    n_states = len(states)
    n_scen = len(prices)
    n_bands = masks.shape[1]
    n_points = n_states * n_scen
    c_obj = np.zeros(2 * n_points)
    a_ub = []
    b_ub = []
    q_vertices = vertices(n_bands, qmax)
    for i, state in enumerate(states):
        qr = state["q"]
        er = energies(qr, state["energy"], masks, dt, eta)
        for q in q_vertices:
            e = energies(q, state["energy"], masks, dt, eta)
            row = np.zeros(2 * n_points)
            lhs = float(np.dot(state["c"], q - qr))
            for s in range(n_scen):
                row[i * n_scen + s] = weights[s] * float(e[s] - er[s])
            a_ub.append(row)
            b_ub.append(-lhs)
    for i, si in enumerate(states):
        ei = energies(si["q"], si["energy"], masks, dt, eta)
        for s in range(n_scen):
            a_index = i * n_scen + s
            for j, sj in enumerate(states):
                ej = energies(sj["q"], sj["energy"], masks, dt, eta)
                for t in range(n_scen):
                    if i == j and s == t:
                        continue
                    b_index = j * n_scen + t
                    row = np.zeros(2 * n_points)
                    row[n_points + a_index] = 1.0
                    row[n_points + b_index] = -1.0
                    row[b_index] = -(ei[s] - ej[t])
                    a_ub.append(row)
                    b_ub.append(0.0)
    result = linprog(
        c_obj,
        A_ub=np.array(a_ub, dtype=float),
        b_ub=np.array(b_ub, dtype=float),
        bounds=[(None, None)] * (2 * n_points),
        method="highs",
    )
    return bool(result.success)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261110)
    records = []
    first = None
    for trial in range(4000):
        n_bands = 3
        n_scen = rng.choice([2, 3])
        qmax = 5.0
        dt = 1.0
        eta = 1.0
        wear = 0.0
        bands = np.sort(rng.choice([25.0, 50.0, 100.0, 150.0, 200.0, 300.0], n_bands, replace=False))
        prices = np.sort(rng.uniform(bands[0] - 20.0, bands[-1] + 200.0, n_scen))
        weights = rng.dirichlet(np.ones(n_scen))
        masks = (prices[:, None] >= bands[None, :]).astype(float)
        c = immediate(masks, prices, weights, dt, wear)
        if np.any(c <= 0):
            continue
        # Two reserve thresholds: at the middle and top band.
        thresholds = [bands[1], bands[2]]
        e = rng.uniform(6.0, 12.0, 2)
        reserves = rng.uniform(0.0, 9.0, (2, 2))
        slope = rng.uniform(0.0, 0.8 * min(c))
        coefficients = c - slope * (dt / eta) * (weights @ masks)
        qs = [
            shielded_bid(coefficients, e[i], reserves[i], thresholds, bands, qmax)
            for i in range(2)
        ]
        if np.allclose(qs[0], qs[1]) and abs(e[0] - e[1]) < 1e-9:
            continue
        states = [
            dict(energy=e[i], q=qs[i], c=c) for i in range(2)
        ]
        ok = feasible(states, masks, prices, weights, dt, eta, qmax)
        record = dict(
            trial=trial,
            bands=bands.tolist(),
            prices=prices.tolist(),
            weights=weights.tolist(),
            e=e.tolist(),
            reserves=reserves.tolist(),
            q1=qs[0].tolist(),
            q2=qs[1].tolist(),
            feasible=ok,
        )
        records.append(record)
        if not ok:
            first = record
            break
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "v31_search_general.csv", index=False)
    payload = dict(
        trials=len(records),
        infeasible=sum(not row["feasible"] for row in records),
        first_counterexample=first,
        parameters=dict(n_bands=3, n_states=2, thresholds=2),
        note=(
            "Exact linear feasibility test for a common concave value. "
            "Infeasible is a structural nonrepresentability certificate."
        ),
    )
    (OUT / "v31_search_general.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
