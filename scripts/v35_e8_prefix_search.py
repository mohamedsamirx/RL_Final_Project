"""V35 E8: targeted search for a fixed prefix-ladder counterexample.

The E2 scan found 0 genuine gaps in 311 random cells.  This targeted search
concentrates on the mechanism that could break absorption: a fixed prefix
ladder whose active set changes across states, with a concave (not linear)
generating value.  If a genuine gap appears, the prefix-ladder conjecture is
false; if not, it is stronger evidence for the special-case proof.

The gap criterion is the quantitative regret > 1e-3 AUD, not mere LP
infeasibility.
"""

from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--bands", type=int, default=4)
    parser.add_argument("--scenarios", type=int, default=4)
    parser.add_argument("--states", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261120)
    qmax = 5.0
    B, S, n_states = args.bands, args.scenarios, args.states
    rows = []
    first_gap = None

    for trial in range(args.trials):
        bands = np.sort(rng.uniform(40.0, 600.0, B))
        prices = np.sort(rng.uniform(max(10.0, bands[0] - 40.0), bands[-1] + 350.0, S))
        weights = rng.dirichlet(np.ones(S))
        energies = sorted(rng.uniform(7.0, 18.0, n_states).tolist())
        # Reserves nonincreasing, leaving room for a binding change across states.
        reserves = np.sort(rng.uniform(0.0, min(energies) - 1.0, B - 1))[::-1]
        # Concave V0 with three decreasing slopes.
        slopes = np.sort(rng.uniform(10.0, 500.0, 3))[::-1]
        intercepts = np.array([0.0, rng.uniform(0.0, 500.0), rng.uniform(200.0, 1200.0)])
        masks = build_masks(prices, bands)
        coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)

        qs = []
        active = []
        for energy in energies:
            rows_i, rhs_i = prefix_rows(B, energy, reserves)
            rows_i = [np.ones(B)] + rows_i
            rhs_i = [qmax] + rhs_i
            q = target_concave(
                prices, masks, weights, energy, slopes, intercepts,
                rows_i, rhs_i, qmax, tiebreak=True,
            )
            qs.append(q)
            cumulative = np.cumsum(q)
            active.append(
                [bool(abs(cumulative[k] - (energy - reserves[k])) < 1e-6) for k in range(B - 1)]
            )

        if all(np.allclose(qs[0], q) for q in qs[1:]):
            continue
        if all(np.max(q) < 1e-8 for q in qs):
            continue
        states = [
            dict(energy=float(e), q=np.asarray(q), c=coeff)
            for e, q in zip(energies, qs)
        ]
        vertices = [simplex_vertices(B, qmax)] * len(states)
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
            bands=bands.tolist(),
            prices=prices.tolist(),
            weights=weights.tolist(),
            energies=energies,
            reserves=reserves.tolist(),
            slopes=slopes.tolist(),
            intercepts=intercepts.tolist(),
            active=active,
            targets=[q.tolist() for q in qs],
        )
        rows.append(record)
        if gap and first_gap is None:
            first_gap = record

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e8_prefix_search.csv", index=False)
    payload = dict(
        trials=args.trials,
        bands=B,
        scenarios=S,
        states=n_states,
        cells=len(frame),
        gaps=int(frame.gap.sum()) if len(frame) else 0,
        gap_fraction=float(frame.gap.mean()) if len(frame) else None,
        first_gap=first_gap,
        note=(
            "Targeted fixed-prefix-ladder search with a concave generating V0 "
            "and an active set that can change across states. Gap = quantitative "
            "regret > 1e-3 AUD under monotone concavity."
        ),
    )
    (OUT / "v35_e8_prefix_search.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("cells", "gaps", "gap_fraction")}, indent=2))


if __name__ == "__main__":
    main()
