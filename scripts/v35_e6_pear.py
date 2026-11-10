"""V35 E6: PEAR's local projection vs the global inverse certificate.

V33 instance: low state q_L=(5,0,0), high state q_H=(c,0,5-c) with the cap
q_1+q_2<=c.  The cap is active at q_H.  The cost perturbation that makes the
unshielded alternative q'=(5,0,0) better is along the cap normal n=(1,1,0):

    delta_c = -166.67 * n.

Under the cap, q_H remains optimal: the perturbation changes the shadow price
of the cap, not the relative cost inside the active face.  PEAR's tangent-space
projection of delta_c is therefore exactly zero.  The global inverse problem is
still infeasible, with 166.67 AUD regret at each state.

This is the clean local-vs-global separation: a local decision-focused method
sees no decision-relevant error for the perturbation that exposes the global
representability gap.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from v35_common import best_max_regret, feasible, simplex_vertices

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def tangent_basis(normal: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the null space of the active-constraint normal."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    # Start from the standard basis and project out the normal.
    basis = []
    for e in np.eye(len(n)):
        v = e - np.dot(e, n) * n
        if np.linalg.norm(v) < 1e-9:
            continue
        for b in basis:
            v = v - np.dot(v, b) * b
        norm = np.linalg.norm(v)
        if norm > 1e-9:
            basis.append(v / norm)
    return np.column_stack(basis)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prices = np.array([150.0, 350.0, 650.0])
    bands = np.array([100.0, 300.0, 500.0])
    weights = np.ones(3) / 3.0
    masks = (prices[:, None] >= bands[None, :]).astype(float)
    coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    qmax = 5.0
    q_low = np.array([qmax, 0.0, 0.0])
    q_high = np.array([0.0, 0.0, qmax])
    states = [
        dict(energy=6.0, q=q_low, c=coeff),
        dict(energy=15.0, q=q_high, c=coeff),
    ]
    vertices = [simplex_vertices(3, qmax)] * 2
    inverse_feasible = feasible(states, vertices, masks, prices, weights, monotone=True)
    regret = best_max_regret(states, vertices, masks, prices, weights, monotone=True)

    normal = np.array([1.0, 1.0, 0.0])
    tangent = tangent_basis(normal)
    # The minimal cost perturbation that makes q'=(5,0,0) better unshielded.
    q_alt = np.array([qmax, 0.0, 0.0])
    alpha = -float(np.dot(coeff, q_high - q_alt)) / float(np.dot(normal, q_alt - q_high))
    delta_normal = alpha * normal
    # A tangential perturbation for contrast.
    delta_tangent = np.array([1.0, -1.0, 0.0])

    def project(delta: np.ndarray) -> np.ndarray:
        return tangent @ (tangent.T @ delta)

    proj_normal = project(delta_normal)
    proj_tangent = project(delta_tangent)

    payload = dict(
        prices=prices.tolist(),
        bands=bands.tolist(),
        weights=weights.tolist(),
        coeff=coeff.tolist(),
        q_low=q_low.tolist(),
        q_high=q_high.tolist(),
        q_alt=q_alt.tolist(),
        active_normal=normal.tolist(),
        tangent_basis=tangent.tolist(),
        inverse_feasible=bool(inverse_feasible),
        best_max_regret=regret.get("best_max_regret"),
        state_regrets=regret.get("state_regrets"),
        delta_normal=delta_normal.tolist(),
        projection_normal=proj_normal.tolist(),
        projection_normal_norm=float(np.linalg.norm(proj_normal)),
        delta_tangent=delta_tangent.tolist(),
        projection_tangent=proj_tangent.tolist(),
        projection_tangent_norm=float(np.linalg.norm(proj_tangent)),
        conclusion=(
            "The cost perturbation that exposes the global gap is orthogonal to "
            "the active-constraint tangent space. PEAR's local projected error "
            "is zero; the inverse problem is infeasible with 166.67 AUD regret."
        ),
    )
    (OUT / "v35_e6_pear.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    assert not inverse_feasible
    assert abs(payload["best_max_regret"] - 500.0 / 3.0) < 1e-6
    assert payload["projection_normal_norm"] < 1e-9
    assert payload["projection_tangent_norm"] > 0.1


if __name__ == "__main__":
    main()
