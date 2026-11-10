"""V35 E11: active-set boundary search for the prefix-ladder conjecture.

Two bands, two scenarios, two states, one prefix constraint q1 <= E - R.  The
search keeps only cells where exactly one state binds and the other does not.
This is the boundary case that the all-binding theorem does not cover.

If a genuine gap appears, the general prefix-ladder conjecture is false even
for B=2.  If not, the two-state boundary case is supported.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v35_common import (
    best_max_regret,
    build_masks,
    feasible,
    prefix_rows,
    simplex_vertices,
    target_concave,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261122)
    qmax = 5.0
    B = 2
    rows = []
    first_gap = None
    valid = 0

    for trial in range(30000):
        low = rng.uniform(80.0, 220.0)
        high = rng.uniform(500.0, 1000.0)
        prices = np.array([low, high])
        p1 = rng.uniform(20.0, low - 5.0)
        p2 = rng.uniform(low + 5.0, high - 5.0)
        bands = np.array([p1, p2])
        weights = np.array([rng.uniform(0.2, 0.8), 0.0])
        weights[1] = 1.0 - weights[0]
        masks = build_masks(prices, bands)
        coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
        energies = sorted(rng.uniform(5.0, 18.0, 2).tolist())
        reserve = float(rng.uniform(0.0, min(energies) - 1.0))
        slopes = np.sort(rng.uniform(20.0, 500.0, 3))[::-1]
        intercepts = np.array([0.0, rng.uniform(0.0, 500.0), rng.uniform(200.0, 1200.0)])

        qs = []
        active = []
        slack = []
        for energy in energies:
            rows_i, rhs_i = prefix_rows(B, energy, [reserve])
            rows_i = [np.ones(B)] + rows_i
            rhs_i = [qmax] + rhs_i
            q = target_concave(
                prices, masks, weights, energy, slopes, intercepts,
                rows_i, rhs_i, qmax, tiebreak=True,
            )
            qs.append(q)
            active.append(bool(abs(q[0] - (energy - reserve)) < 1e-6))
            slack.append(float(energy - reserve - q[0]))

        # Exactly one binding, one non-binding, and different targets.
        if sum(active) != 1:
            continue
        if np.allclose(qs[0], qs[1]):
            continue
        if all(np.max(q) < 1e-8 for q in qs):
            continue
        valid += 1
        states = [
            dict(energy=float(e), q=np.asarray(q), c=coeff)
            for e, q in zip(energies, qs)
        ]
        vertices = [simplex_vertices(B, qmax)] * 2
        monotone = feasible(states, vertices, masks, prices, weights, monotone=True)
        regret = None
        if not monotone:
            regret = best_max_regret(
                states, vertices, masks, prices, weights, monotone=True
            ).get("best_max_regret")
        gap = bool((not monotone) and regret is not None and regret > 1e-3)
        record = dict(
            trial=trial,
            gap=gap,
            regret=regret,
            prices=prices.tolist(),
            bands=bands.tolist(),
            weights=weights.tolist(),
            energies=energies,
            reserve=reserve,
            slopes=slopes.tolist(),
            intercepts=intercepts.tolist(),
            active=active,
            slack=slack,
            targets=[q.tolist() for q in qs],
        )
        rows.append(record)
        if gap and first_gap is None:
            first_gap = record

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e11_active_set.csv", index=False)
    payload = dict(
        trials=30000,
        valid_boundary_cells=valid,
        gaps=int(frame.gap.sum()) if len(frame) else 0,
        gap_fraction=float(frame.gap.mean()) if len(frame) else None,
        first_gap=first_gap,
        note=(
            "Two-band, two-scenario, two-state one-prefix search; exactly one "
            "state binds and one does not. Gap = quantitative regret > 1e-3 AUD."
        ),
    )
    (OUT / "v35_e11_active_set.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("valid_boundary_cells", "gaps", "gap_fraction")}, indent=2))


if __name__ == "__main__":
    main()
