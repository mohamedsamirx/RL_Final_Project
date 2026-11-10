"""V32: genuine-gap prevalence under bounded admissible marginal values."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v32_realizable_gap import feasible, q_vertices

OUT = Path(__file__).resolve().parents[1] / "reports/v32"


def _triple(row) -> tuple:
    p1, p2 = float(row.p1), float(row.p2)
    prices = np.array([float(row.pi1), float(row.pi2)])
    w1 = float(row.w1)
    weights = np.array([w1, 1.0 - w1])
    bands = np.array([p1, p2])
    masks = (prices[:, None] >= bands[None, :]).astype(float)
    c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    return prices, weights, masks, c


def main() -> None:
    frame = pd.read_csv(OUT / "v32_realizable_search.csv")
    q0 = [np.array([0.0, 0.0]), np.array([5.0, 0.0]), np.array([0.0, 5.0])]
    results = []
    for bounds in ((None, None), (0.0, 20300.0), (0.0, 10000.0), (-1000.0, 20300.0)):
        gaps = 0
        tested = 0
        for row in frame.itertuples(index=False):
            prices, weights, masks, c = _triple(row)
            e = [float(row.e1), float(row.e2)]
            reserves = ast.literal_eval(row.reserves) if isinstance(row.reserves, str) else row.reserves
            caps = [min(5.0, max(0.0, e[i] - float(reserves[i]))) for i in range(2)]
            shield_vertices = q_vertices(caps, 5.0)
            q1 = np.array(ast.literal_eval(row.q1) if isinstance(row.q1, str) else row.q1)
            q2 = np.array(ast.literal_eval(row.q2) if isinstance(row.q2, str) else row.q2)
            states = [
                dict(energy=e[0], q=q1, c=c),
                dict(energy=e[1], q=q2, c=c),
            ]
            shielded = feasible(
                states, shield_vertices, masks, prices, weights, g_bounds=bounds
            )
            if not shielded:
                continue
            tested += 1
            unshielded = feasible(
                states, [q0, q0], masks, prices, weights, g_bounds=bounds
            )
            if not unshielded:
                gaps += 1
        results.append(dict(bounds=bounds, shielded_tested=tested, genuine_gaps=gaps))
    payload = dict(results=results, note="Bounded supergradients restrict the admissible value class.")
    (OUT / "v32_bounded_gap.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
