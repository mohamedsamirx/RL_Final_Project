"""V35 E7: minimal structural shielding on the V33 family.

Given a target pair (q_L, q_H) that is not unshielded-representable, find the
smallest subset of candidate constraints that makes q_H optimal under the
shield.  The candidate constraints are all nonempty subset caps
sum_{b in S} q_b <= c.  The V33 cap q_1+q_2<=c should be the minimal single
constraint: q_1<=c alone leaves q'=(0,5,0) better, and q_2<=c alone leaves
q'=(5,0,0) better.

This is a prototype of certificate-driven shielding: add only the constraints
that are needed to exclude the alternatives that beat the target, not the full
reserve ladder.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v35_common import feasible, simplex_vertices, target_linear

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def target_optimal(
    q_target: np.ndarray,
    energy: float,
    coeff: np.ndarray,
    extra_rows: list[np.ndarray],
    extra_rhs: list[float],
    qmax: float,
) -> bool:
    n = len(coeff)
    rows = [np.ones(n)] + list(extra_rows)
    rhs = [qmax] + list(extra_rhs)
    q = target_linear(coeff, rows, rhs, qmax)
    return bool(np.allclose(q, q_target, atol=1e-8))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prices = np.array([150.0, 350.0, 650.0])
    bands = np.array([100.0, 300.0, 500.0])
    weights = np.ones(3) / 3.0
    masks = (prices[:, None] >= bands[None, :]).astype(float)
    coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    qmax = 5.0
    q_low = np.array([qmax, 0.0, 0.0])
    states = [
        dict(energy=6.0, q=q_low, c=coeff),
    ]
    vertices = [simplex_vertices(3, qmax)]

    subsets = [
        combo
        for size in (1, 2, 3)
        for combo in itertools.combinations(range(3), size)
    ]
    rows = []
    for cap in (0.0, 2.0, 4.0):
        q_high = np.array([cap, 0.0, qmax - cap])
        test_states = states + [dict(energy=15.0, q=q_high, c=coeff)]
        inverse = feasible(
            test_states, vertices + [simplex_vertices(3, qmax)],
            masks, prices, weights, monotone=True,
        )
        for subset in subsets:
            row = np.zeros(3)
            for b in subset:
                row[b] = 1.0
            optimal = target_optimal(q_high, 15.0, coeff, [row], [cap], qmax)
            rows.append(
                dict(
                    cap=cap,
                    subset=list(subset),
                    n_bands=len(subset),
                    n_constraints=1,
                    target_optimal=optimal,
                    inverse_feasible=bool(inverse),
                    gap=bool(optimal and not inverse),
                )
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e7_minimal_shield.csv", index=False)
    minimal = (
        frame[frame.gap]
        .sort_values(["cap", "n_constraints", "n_bands"])
        .groupby("cap", as_index=False)
        .first()
    )
    payload = dict(
        candidate_constraints="sum_{b in S} q_b <= c for all nonempty S",
        caps=[0.0, 2.0, 4.0],
        minimal=minimal.to_dict("records"),
        note=(
            "The inverse test is unshielded and independent of the shield "
            "subset.  The minimal shield is the smallest subset that makes the "
            "target optimal under the shield.  V33's q_1+q_2<=c is expected to "
            "be the minimal single constraint; q_1<=c and q_2<=c alone leave a "
            "better unshielded alternative."
        ),
    )
    (OUT / "v35_e7_minimal_shield.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(minimal.to_string(index=False))
    print("\n", payload["note"])


if __name__ == "__main__":
    main()
