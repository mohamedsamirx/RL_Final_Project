"""V32: search for a genuine shield gap.

A target pair is a valid shield policy only if one common concave value makes
both bids optimal *under the shield*.  The structural gap is:

    shielded-common-feasible  and  not unshielded-common-feasible.

The earlier V31 vertex search only checked single-state shielded feasibility,
which is too weak.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT = Path(__file__).resolve().parents[1] / "reports/v32"


def energies(q, e, masks, dt=1.0, eta=1.0):
    return e - (dt / eta) * (masks @ q)


def feasible(states, vertices_per_state, masks, prices, weights, g_bounds=None):
    n_states = len(states)
    n_scen = len(prices)
    n_points = n_states * n_scen
    a_ub, b_ub = [], []
    for i, state in enumerate(states):
        qr = state["q"]
        er = energies(qr, state["energy"], masks)
        for q in vertices_per_state[i]:
            e = energies(q, state["energy"], masks)
            row = np.zeros(2 * n_points)
            lhs = float(np.dot(state["c"], q - qr))
            for s in range(n_scen):
                row[i * n_scen + s] = weights[s] * float(e[s] - er[s])
            a_ub.append(row)
            b_ub.append(-lhs)
    for i, si in enumerate(states):
        ei = energies(si["q"], si["energy"], masks)
        for s in range(n_scen):
            ai = i * n_scen + s
            for j, sj in enumerate(states):
                ej = energies(sj["q"], sj["energy"], masks)
                for t in range(n_scen):
                    if i == j and s == t:
                        continue
                    bi = j * n_scen + t
                    row = np.zeros(2 * n_points)
                    row[n_points + ai] = 1.0
                    row[n_points + bi] = -1.0
                    row[bi] = -(ei[s] - ej[t])
                    a_ub.append(row)
                    b_ub.append(0.0)
    bounds = [(None, None)] * (2 * n_points)
    if g_bounds is not None:
        lo, hi = g_bounds
        for index in range(n_points):
            bounds[index] = (lo, hi)
    res = linprog(
        np.zeros(2 * n_points),
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=bounds,
        method="highs",
    )
    return bool(res.success)


def q_vertices(caps, qmax):
    out = []
    for cap in caps:
        out.append(
            [
                np.array([0.0, 0.0]),
                np.array([0.0, qmax]),
                np.array([cap, 0.0]),
                np.array([cap, max(0.0, qmax - cap)]),
            ]
        )
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261112)
    qmax = 5.0
    q0 = [np.array([0.0, 0.0]), np.array([qmax, 0.0]), np.array([0.0, qmax])]
    rows = []
    gaps = []
    for trial in range(2000):
        p1 = rng.choice([50.0, 100.0, 150.0])
        p2 = p1 + rng.choice([200.0, 300.0, 400.0])
        pi1 = rng.choice([p1 + 25.0, p1 + 50.0, p2 - 50.0])
        pi2 = p2 + rng.choice([50.0, 100.0, 200.0])
        prices = np.array([pi1, pi2])
        bands = np.array([p1, p2])
        w1 = rng.uniform(0.2, 0.8)
        weights = np.array([w1, 1.0 - w1])
        masks = (prices[:, None] >= bands[None, :]).astype(float)
        c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
        e = rng.uniform(6.0, 12.0, 2)
        reserves = rng.uniform(0.0, 9.0, 2)
        caps = [min(qmax, max(0.0, e[i] - reserves[i])) for i in range(2)]
        shield_vertices = q_vertices(caps, qmax)
        for q1 in shield_vertices[0]:
            for q2 in shield_vertices[1]:
                states = [
                    dict(energy=e[0], q=q1, c=c),
                    dict(energy=e[1], q=q2, c=c),
                ]
                shielded = feasible(
                    states, shield_vertices, masks, prices, weights
                )
                if not shielded:
                    continue
                unshielded = feasible(
                    states, [q0, q0], masks, prices, weights
                )
                record = dict(
                    trial=trial,
                    shielded=shielded,
                    unshielded=unshielded,
                    gap=bool(shielded and not unshielded),
                    q1=q1.tolist(),
                    q2=q2.tolist(),
                    e1=e[0],
                    e2=e[1],
                    reserves=reserves.tolist(),
                    p1=p1,
                    p2=p2,
                    pi1=pi1,
                    pi2=pi2,
                    w1=w1,
                )
                rows.append(record)
                if record["gap"]:
                    gaps.append(record)
                    break
            if gaps:
                break
        if gaps:
            break
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v32_realizable_search.csv", index=False)
    payload = dict(
        tested=len(rows),
        shielded_feasible=int(frame.shielded.sum()) if len(frame) else 0,
        genuine_gaps=len(gaps),
        first_gap=gaps[0] if gaps else None,
        note=(
            "A genuine gap must be shielded-common-feasible and "
            "unshielded-common-infeasible. The V31 counterexample failed the "
            "first condition."
        ),
    )
    (OUT / "v32_realizable_search.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2)[:2500])


if __name__ == "__main__":
    main()
