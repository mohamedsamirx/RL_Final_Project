"""V35 E3: does fixed-ladder absorption survive a general lower-triangular H?

The prefix ladder is the special case H[k, :k+1] = 1.  Here H has random
positive coefficients on the lower triangle and unit diagonal.  The shield is
H q <= E 1 - R with the same R at every state.  If a gap appears, the fixed
ladder conjecture is false beyond the prefix case; if not, the prefix structure
is doing the work.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v35_common import (
    build_masks,
    dirichlet_weights,
    best_max_regret,
    feasible,
    random_price_grid,
    random_scenarios,
    simplex_vertices,
    target_linear_effective,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def random_lower_triangular(rng: np.random.Generator, n: int) -> np.ndarray:
    H = np.zeros((n - 1, n))
    for k in range(n - 1):
        H[k, : k + 1] = rng.uniform(0.15, 1.0, k + 1)
        H[k, k] = 1.0
    return H


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1500)
    parser.add_argument("--bands", type=int, default=5)
    parser.add_argument("--scenarios", type=int, default=3)
    parser.add_argument("--states", type=int, default=4)
    parser.add_argument("--prefix-control", action="store_true", default=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261118)
    qmax = 5.0
    B, S, n_states = args.bands, args.scenarios, args.states
    rows = []

    for family in ("general", "prefix"):
        for trial in range(args.trials):
            bands = random_price_grid(rng, B, 50.0, 500.0)
            prices = random_scenarios(rng, S, max(20.0, bands[0] - 30.0), bands[-1] + 250.0)
            weights = dirichlet_weights(rng, S)
            energies = sorted(rng.uniform(8.0, 18.0, n_states).tolist())
            reserves = np.sort(rng.uniform(0.0, min(energies) - 1.5, B - 1))[::-1]
            if family == "prefix":
                H = np.zeros((B - 1, B))
                for k in range(B - 1):
                    H[k, : k + 1] = 1.0
            else:
                H = random_lower_triangular(rng, B)
            slope = float(rng.uniform(0.0, 1.2 * float(np.max(bands))))
            masks = build_masks(prices, bands)
            coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)

            qs = []
            for energy in energies:
                shield_rows = [H[k] for k in range(B - 1)]
                shield_rhs = [float(max(0.0, energy - reserves[k])) for k in range(B - 1)]
                shield_rows.append(np.ones(B))
                shield_rhs.append(qmax)
                qs.append(
                    target_linear_effective(
                        coeff, masks, weights, slope, shield_rows, shield_rhs, qmax,
                        tiebreak=True,
                    )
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
            unrestricted = feasible(states, vertices, masks, prices, weights, monotone=False)
            monotone = feasible(states, vertices, masks, prices, weights, monotone=True)
            regret = None
            if not monotone:
                payload = best_max_regret(states, vertices, masks, prices, weights, monotone=True)
                regret = payload.get("best_max_regret")
            gap_monotone = bool((not monotone) and regret is not None and regret > 1e-3)
            rows.append(
                dict(
                    family=family,
                    trial=trial,
                    gap_unrestricted=not unrestricted,
                    gap_monotone=gap_monotone,
                    regret_monotone=regret,
                    H=H.tolist(),
                    bands=bands.tolist(),
                    prices=prices.tolist(),
                    weights=weights.tolist(),
                    energies=energies,
                    reserves=reserves.tolist(),
                    slope=slope,
                    targets=[q.tolist() for q in qs],
                )
            )

    if not rows:
        raise SystemExit("no valid cells")
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e3_general_ladder.csv", index=False)
    summary = (
        frame.groupby("family")
        .agg(
            cells=("gap_monotone", "size"),
            gaps_unrestricted=("gap_unrestricted", "sum"),
            gaps_monotone=("gap_monotone", "sum"),
            gap_fraction=("gap_monotone", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "v35_e3_general_ladder_summary.csv", index=False)
    payload = dict(
        bands=B,
        scenarios=S,
        states=n_states,
        trials=args.trials,
        summary=summary.to_dict("records"),
        note=(
            "General lower-triangular H with unit diagonal and random positive "
            "off-diagonal coefficients, compared with the prefix ladder "
            "H[k,:k+1]=1. Same R at every state; targets from a common linear "
            "V0 under the shield; corrected finite-point inverse LP."
        ),
    )
    (OUT / "v35_e3_general_ladder.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
