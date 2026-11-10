"""V31: exact critic-shield representability test on a tiny bid LP.

Question: given a shielded bid q_R at one or more states, does there exist a
concave continuation value V such that q_R is optimal in the unshielded LP?

The test is the linear system
    c.(q-qR) + sum_s w_s g_s (E'_s(q)-E'_s(qR)) <= 0   for all vertices q of Q0
    V_a <= V_b + g_b (E_a - E_b)                      for all point pairs
where g_s is a subgradient of V at E'_s(qR).  Feasibility is necessary and
sufficient for a piecewise-linear concave V on the sampled points.  Infeasibility
is a structural nonrepresentability certificate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT = Path(__file__).resolve().parents[1] / "reports/v31"


def concavity_feasible(energies: list[float], gradients: list[float]) -> bool:
    """Feasibility of a concave V with fixed supergradients at the points.

    Solves V_a - V_b <= g_b(E_a - E_b) for all ordered pairs.  This is the
    explicit regression check for the concavity inequality.
    """
    n = len(energies)
    a_ub = []
    b_ub = []
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            row = [0.0] * n
            row[a] = 1.0
            row[b] = -1.0
            a_ub.append(row)
            b_ub.append(gradients[b] * (energies[a] - energies[b]))
    res = linprog(
        [0.0] * n,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=[(None, None)] * n,
        method="highs",
    )
    return bool(res.success)


def _vertices(qmax: float) -> list[np.ndarray]:
    return [
        np.array([0.0, 0.0]),
        np.array([qmax, 0.0]),
        np.array([0.0, qmax]),
    ]


def _energies(q: np.ndarray, energy: float, masks: np.ndarray, dt: float, eta: float) -> np.ndarray:
    return energy - (dt / eta) * (masks @ q)


def _immediate(
    masks: np.ndarray, prices: np.ndarray, weights: np.ndarray, dt: float, wear: float
) -> np.ndarray:
    return dt * (weights[:, None] * masks * (prices[:, None] - wear)).sum(axis=0)


def _shielded_bid(
    coefficients: np.ndarray,
    energy: float,
    reserve: float,
    qmax: float,
) -> np.ndarray:
    # Bind q1 <= E - R (the band below the binding threshold), q1+q2<=Qmax.
    cap = min(qmax, max(0.0, energy - reserve))
    result = linprog(
        -coefficients,
        A_ub=np.array([[1.0, 0.0], [1.0, 1.0]]),
        b_ub=np.array([cap, qmax]),
        bounds=[(0.0, qmax), (0.0, qmax)],
        method="highs",
    )
    if not result.success:
        return np.zeros(2)
    q = np.maximum(result.x, 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def _feasible(
    states: list[dict],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    dt: float,
    eta: float,
    qmax: float,
) -> tuple[bool, dict]:
    vertices = _vertices(qmax)
    n = len(states) * len(prices)
    c_obj = np.zeros(2 * n)
    a_ub = []
    b_ub = []
    # Support constraints per state.
    for i, state in enumerate(states):
        qr = state["q"]
        er = _energies(qr, state["energy"], masks, dt, eta)
        for q in vertices:
            e = _energies(q, state["energy"], masks, dt, eta)
            row = np.zeros(2 * n)
            lhs = float(np.dot(state["c"], q - qr))
            for s in range(len(prices)):
                g_index = i * len(prices) + s
                row[g_index] = weights[s] * float(e[s] - er[s])
            a_ub.append(row)
            b_ub.append(-lhs)
    # Concavity: V_a <= V_b + g_b(E_a - E_b) for all point pairs.
    for i, si in enumerate(states):
        for s in range(len(prices)):
            ea = float(_energies(si["q"], si["energy"], masks, dt, eta)[s])
            a_index = i * len(prices) + s
            for j, sj in enumerate(states):
                for t in range(len(prices)):
                    if i == j and s == t:
                        continue
                    eb = float(_energies(sj["q"], sj["energy"], masks, dt, eta)[t])
                    b_index = j * len(prices) + t
                    row = np.zeros(2 * n)
                    row[n + a_index] = 1.0   # V_a
                    row[n + b_index] = -1.0  # -V_b
                    row[b_index] = -(ea - eb)  # -g_b (E_a-E_b)
                    a_ub.append(row)
                    b_ub.append(0.0)
    result = linprog(
        c_obj,
        A_ub=np.array(a_ub, dtype=float),
        b_ub=np.array(b_ub, dtype=float),
        bounds=[(None, None)] * (2 * n),
        method="highs",
    )
    return bool(result.success), dict(
        success=bool(result.success),
        message=str(result.message),
        g=result.x[:n].tolist() if result.success else None,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261109)
    records = []
    best = None
    for trial in range(5000):
        # Two bands, two scenarios.  Prices and weights are randomized on a
        # coarse grid so a minimal counterexample is interpretable.
        p1 = rng.choice([50.0, 100.0, 150.0])
        p2 = p1 + rng.choice([200.0, 300.0, 400.0])
        pi1 = rng.choice([p1 + 25.0, p1 + 50.0, p2 - 50.0])
        pi2 = p2 + rng.choice([50.0, 100.0, 200.0])
        prices = np.array([pi1, pi2])
        bands = np.array([p1, p2])
        weights = np.array([rng.uniform(0.2, 0.8), 0.0])
        weights[1] = 1.0 - weights[0]
        masks = (prices[:, None] >= bands[None, :]).astype(float)
        qmax = 5.0
        dt = 1.0
        eta = 1.0
        wear = 0.0
        c = _immediate(masks, prices, weights, dt, wear)
        if np.any(c <= 0):
            continue
        # Two states with different energies and shield depths.
        e1 = rng.uniform(6.0, 12.0)
        e2 = rng.uniform(6.0, 12.0)
        r1 = rng.uniform(0.0, 9.0)
        r2 = rng.uniform(0.0, 9.0)
        # A common linear baseline value is used only to generate the target
        # shielded bids; the test itself searches over all concave values.
        slope = rng.uniform(0.0, 0.9 * min(c))
        coefficients = c - slope * (dt / eta) * (weights @ masks)
        q1 = _shielded_bid(coefficients, e1, r1, qmax)
        q2 = _shielded_bid(coefficients, e2, r2, qmax)
        if np.allclose(q1, q2) and abs(e1 - e2) < 1e-9:
            continue
        states = [
            dict(energy=e1, q=q1, c=c),
            dict(energy=e2, q=q2, c=c),
        ]
        feasible, details = _feasible(states, masks, prices, weights, dt, eta, qmax)
        record = dict(
            trial=trial,
            p1=p1,
            p2=p2,
            pi1=pi1,
            pi2=pi2,
            w1=weights[0],
            e1=e1,
            e2=e2,
            r1=r1,
            r2=r2,
            q1=q1.tolist(),
            q2=q2.tolist(),
            feasible=feasible,
        )
        records.append(record)
        if not feasible:
            best = record
            break
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "v31_search.csv", index=False)
    payload = dict(
        trials=len(records),
        infeasible=sum(not row["feasible"] for row in records),
        first_counterexample=best,
        note=(
            "Feasible means a common concave value reproduces both shielded bids. "
            "Infeasible is a structural nonrepresentability certificate for the "
            "restricted two-band LP."
        ),
    )
    (OUT / "v31_search.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
