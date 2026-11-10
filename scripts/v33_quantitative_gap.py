"""V33: best achievable max objective regret for the three-band certificate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT = Path(__file__).resolve().parents[1] / "reports/v33"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prices = np.array([150.0, 350.0, 650.0])
    bands = np.array([100.0, 300.0, 500.0])
    weights = np.ones(3) / 3.0
    masks = (prices[:, None] >= bands[None, :]).astype(float)
    # Value variables at energies 1, 6, 10, 15.
    energies = np.array([1.0, 6.0, 10.0, 15.0])
    index = {float(e): i for i, e in enumerate(energies)}

    def objective(q: np.ndarray, energy: float) -> tuple[np.ndarray, float]:
        # returns linear coefficients over V and constant immediate value
        e_after = energy - (masks @ q)
        immediate = float((weights[:, None] * masks * prices[:, None] * q[None, :]).sum())
        coeff = np.zeros(len(energies))
        for s, e in enumerate(e_after):
            key = round(float(e), 6)
            if key not in index:
                raise ValueError(f"energy {e} not in knot grid")
            coeff[index[key]] += weights[s]
        return coeff, immediate

    low_target = np.array([5.0, 0.0, 0.0])
    high_target = np.array([0.0, 0.0, 5.0])
    low_alternatives = [np.zeros(3), np.array([0.0, 5.0, 0.0]), np.array([0.0, 0.0, 5.0])]
    high_alternatives = [np.zeros(3), np.array([5.0, 0.0, 0.0]), np.array([0.0, 5.0, 0.0])]
    # Variables V1,V6,V10,V15,t
    n = len(energies) + 1
    a_ub, b_ub = [], []
    # Regret constraints: J(alt) - J(target) <= t
    for energy, target, alternatives in (
        (6.0, low_target, low_alternatives),
        (15.0, high_target, high_alternatives),
    ):
        ct, it = objective(target, energy)
        for alt in alternatives:
            ca, ia = objective(alt, energy)
            row = np.zeros(n)
            row[: len(energies)] = ca - ct
            row[-1] = -1.0
            a_ub.append(row)
            b_ub.append(it - ia)
    # Concavity secant slopes nonincreasing: (V6-V1)/5 >= (V10-V6)/4 >= (V15-V10)/5
    rows = [
        (1.0 / 5.0, -(1.0 / 5.0 + 1.0 / 4.0), 1.0 / 4.0, 0.0),
        (0.0, 1.0 / 4.0, -(1.0 / 4.0 + 1.0 / 5.0), 1.0 / 5.0),
    ]
    for row in rows:
        a_ub.append(np.array(list(row) + [0.0]))
        b_ub.append(0.0)
    result = linprog(
        np.array([0.0, 0.0, 0.0, 0.0, 1.0]),
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=[(None, None)] * 4 + [(0.0, None)],
        method="highs",
    )
    payload = dict(
        best_max_objective_regret=float(result.fun) if result.success else None,
        v_values=result.x[:4].tolist() if result.success else None,
        lower_bound_sum=1000.0 / 3.0,
        lower_bound_max=500.0 / 3.0,
        note=(
            "Objective regret in the scenario-LP objective, not market revenue. "
            "The LP minimizes the maximum regret over all common concave values "
            "on the four sampled energy points."
        ),
    )
    (OUT / "v33_quantitative_gap.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
