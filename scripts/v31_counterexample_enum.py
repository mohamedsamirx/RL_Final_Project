"""V31: exhaustive vertex search for a nonrepresentable shield (2 bands)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT = Path(__file__).resolve().parents[1] / "reports/v31"


def energies(q, e, masks, dt, eta):
    return e - (dt / eta) * (masks @ q)


def support_feasible(states, vertices, masks, prices, weights, dt, eta):
    n_states = len(states)
    n_scen = len(prices)
    n_points = n_states * n_scen
    a_ub, b_ub = [], []
    for i, state in enumerate(states):
        qr = state["q"]
        er = energies(qr, state["energy"], masks, dt, eta)
        for q in vertices:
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
            a_idx = i * n_scen + s
            for j, sj in enumerate(states):
                ej = energies(sj["q"], sj["energy"], masks, dt, eta)
                for t in range(n_scen):
                    if i == j and s == t:
                        continue
                    b_idx = j * n_scen + t
                    row = np.zeros(2 * n_points)
                    row[n_points + a_idx] = 1.0
                    row[n_points + b_idx] = -1.0
                    row[b_idx] = -(ei[s] - ej[t])
                    a_ub.append(row)
                    b_ub.append(0.0)
    res = linprog(
        np.zeros(2 * n_points),
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=[(None, None)] * (2 * n_points),
        method="highs",
    )
    return bool(res.success)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261111)
    qmax = 5.0
    dt = eta = 1.0
    vertices = [np.array([0.0, 0.0]), np.array([qmax, 0.0]), np.array([0.0, qmax])]
    rows = []
    first = None
    for trial in range(4000):
        p1 = rng.choice([50.0, 100.0, 150.0])
        p2 = p1 + rng.choice([200.0, 300.0, 400.0])
        pi1 = rng.choice([p1 + 25.0, p1 + 50.0, p2 - 50.0])
        pi2 = p2 + rng.choice([50.0, 100.0, 200.0])
        prices = np.array([pi1, pi2])
        bands = np.array([p1, p2])
        w1 = rng.uniform(0.2, 0.8)
        weights = np.array([w1, 1.0 - w1])
        masks = (prices[:, None] >= bands[None, :]).astype(float)
        c = dt * (weights[:, None] * masks * (prices[:, None] - 0.0)).sum(axis=0)
        e = rng.uniform(6.0, 12.0, 2)
        reserves = rng.uniform(0.0, 9.0, 2)
        caps = [min(qmax, max(0.0, e[i] - reserves[i])) for i in range(2)]
        q_sets = []
        for cap in caps:
            q_sets.append(
                [
                    np.array([0.0, 0.0]),
                    np.array([0.0, qmax]),
                    np.array([cap, 0.0]),
                    np.array([cap, max(0.0, qmax - cap)]),
                ]
            )
        found = False
        for q1 in q_sets[0]:
            for q2 in q_sets[1]:
                # Both targets must be achievable by some concave value under
                # the shield; then test whether one common value works without it.
                ok1 = support_feasible(
                    [dict(energy=e[0], q=q1, c=c)],
                    q_sets[0],
                    masks,
                    prices,
                    weights,
                    dt,
                    eta,
                )
                ok2 = support_feasible(
                    [dict(energy=e[1], q=q2, c=c)],
                    q_sets[1],
                    masks,
                    prices,
                    weights,
                    dt,
                    eta,
                )
                if not (ok1 and ok2):
                    continue
                common = support_feasible(
                    [dict(energy=e[0], q=q1, c=c), dict(energy=e[1], q=q2, c=c)],
                    vertices,
                    masks,
                    prices,
                    weights,
                    dt,
                    eta,
                )
                rows.append(
                    dict(
                        trial=trial,
                        feasible=common,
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
                )
                if not common:
                    first = rows[-1]
                    found = True
                    break
            if found:
                break
        if found:
            break
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v31_vertex_search.csv", index=False)
    payload = dict(
        tested=len(rows),
        infeasible=sum(not row["feasible"] for row in rows),
        first_counterexample=first,
        note=(
            "Targets are vertices of the shielded feasible set and are checked "
            "to be shielded-achievable before the common unshielded test."
        ),
    )
    (OUT / "v31_vertex_search.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
