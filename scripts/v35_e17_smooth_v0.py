"""V35 E17: smooth strictly concave V0 stress test for Lemma 3.

The E2/E8/E11 scans used piecewise-linear V0 with three segments.  A smooth
strictly concave V0 is the case where the first-order conditions could make the
prefix post-energy decrease as the shield loosens.  This script generates
targets for

    V0(E) = a E - 0.5 b E^2

under a two-band, one-prefix shield, keeps cells with exactly one binding and
one non-binding state, and checks:

1. post-energy monotonicity (Lemma 3);
2. common-concave representability (the structural gap).

A monotonicity violation falsifies Lemma 3.  A gap falsifies the general
prefix-ladder theorem (or shows the target is not value-representable).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v35_common import best_max_regret, build_masks, feasible, simplex_vertices

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def solve_target(E, prices, masks, weights, a, b, R, qmax):
    """Exact active-set enumeration for the two-band concave QP."""
    coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    w_a, w_b = weights[0], weights[1]

    def value(e):
        return a * e - 0.5 * b * e * e

    def obj(q):
        e1 = E - q[0]
        e2 = E - q[0] - q[1]
        return float(coeff @ q + w_a * value(e1) + w_b * value(e2))

    # FOC linear system: b q1 + w_b b q2 = c1 - a + bE
    #                  w_b b q1 + w_b b q2 = c2 - w_b a + w_b bE
    A = np.array([[b, w_b * b], [w_b * b, w_b * b]], dtype=float)
    rhs = np.array(
        [coeff[0] - a + b * E, coeff[1] - w_b * a + w_b * b * E], dtype=float
    )
    candidates = []
    if abs(np.linalg.det(A)) > 1e-12:
        candidates.append(np.linalg.solve(A, rhs))
    # q1 = 0
    candidates.append(np.array([0.0, (coeff[1] - w_b * a + w_b * b * E) / (w_b * b)]))
    # q2 = 0
    candidates.append(np.array([(coeff[0] - a + b * E) / b, 0.0]))
    # q1 = E - R
    q1 = E - R
    candidates.append(
        np.array([q1, (coeff[1] - w_b * a + w_b * b * E) / (w_b * b) - q1])
    )
    # q1 + q2 = qmax, derivative along the face g1 - g2 = 0
    q1_face = (coeff[0] - coeff[1] - w_a * (a - b * E)) / (w_a * b)
    candidates.append(np.array([q1_face, qmax - q1_face]))
    # vertices and intersections
    for q1v in (0.0, q1, qmax):
        for q2v in (0.0, qmax - q1v):
            candidates.append(np.array([q1v, q2v]))

    best_q = np.zeros(2)
    best_val = -np.inf
    for q in candidates:
        q = np.asarray(q, dtype=float)
        if not np.all(np.isfinite(q)):
            continue
        q = np.clip(q, 0.0, qmax)
        if q[0] > E - R + 1e-8 or q[0] + q[1] > qmax + 1e-8:
            continue
        val = obj(q)
        if val > best_val:
            best_val = val
            best_q = q
    best_q[np.abs(best_q) < 1e-8] = 0.0
    return best_q


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261123)
    qmax = 5.0
    rows = []
    first_violation = None
    first_gap = None
    valid = 0

    for trial in range(50000):
        low = rng.uniform(80.0, 220.0)
        high = rng.uniform(500.0, 1000.0)
        prices = np.array([low, high])
        p1 = rng.uniform(20.0, low - 5.0)
        p2 = rng.uniform(low + 5.0, high - 5.0)
        bands = np.array([p1, p2])
        w = rng.uniform(0.2, 0.8)
        weights = np.array([w, 1.0 - w])
        masks = build_masks(prices, bands)
        energies = sorted(rng.uniform(6.0, 18.0, 2).tolist())
        R = float(rng.uniform(0.0, min(energies) - 1.0))
        a = rng.uniform(200.0, 900.0)
        b = rng.uniform(1.0, 0.45 * a / max(energies))  # keep V0' >= 0
        qs = []
        active = []
        for E in energies:
            q = solve_target(E, prices, masks, weights, a, b, R, qmax)
            if q is None:
                q = np.zeros(2)
            qs.append(q)
            active.append(bool(abs(q[0] - (E - R)) < 1e-6))
        if sum(active) != 1:
            continue
        if np.allclose(qs[0], qs[1]):
            continue
        if all(np.max(q) < 1e-8 for q in qs):
            continue
        valid += 1
        pe1 = np.array([energies[i] - qs[i][0] for i in range(2)])
        pe2 = np.array([energies[i] - qs[i].sum() for i in range(2)])
        order = np.argsort(energies)
        mono = bool(np.all(np.diff(pe1[order]) >= -1e-7) and np.all(np.diff(pe2[order]) >= -1e-7))

        coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
        states = [
            dict(energy=float(energies[i]), q=qs[i], c=coeff) for i in range(2)
        ]
        vertices = [simplex_vertices(2, qmax)] * 2
        representable = feasible(states, vertices, masks, prices, weights, monotone=True)
        regret = None
        if not representable:
            regret = best_max_regret(
                states, vertices, masks, prices, weights, monotone=True
            ).get("best_max_regret")
        gap = bool((not representable) and regret is not None and regret > 1e-3)
        record = dict(
            trial=trial,
            monotone=mono,
            gap=gap,
            regret=regret,
            prices=prices.tolist(),
            bands=bands.tolist(),
            weights=weights.tolist(),
            energies=energies,
            R=R,
            a=a,
            b=b,
            active=active,
            pe1=pe1.tolist(),
            pe2=pe2.tolist(),
            targets=[q.tolist() for q in qs],
        )
        rows.append(record)
        if not mono and first_violation is None:
            first_violation = record
        if gap and first_gap is None:
            first_gap = record

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e17_smooth_v0.csv", index=False)
    payload = dict(
        trials=50000,
        valid_boundary_cells=valid,
        monotonicity_violations=int((~frame.monotone).sum()) if len(frame) else 0,
        gaps=int(frame.gap.sum()) if len(frame) else 0,
        first_violation=first_violation,
        first_gap=first_gap,
        note=(
            "Smooth strictly concave quadratic V0; two-band one-prefix shield; "
            "exactly one binding and one non-binding state. This tests whether "
            "the piecewise-linear scans masked a Lemma 3 failure."
        ),
    )
    (OUT / "v35_e17_smooth_v0.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "valid_boundary_cells": valid,
                "monotonicity_violations": payload["monotonicity_violations"],
                "gaps": payload["gaps"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
