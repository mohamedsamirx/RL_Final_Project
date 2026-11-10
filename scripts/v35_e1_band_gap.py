"""V35 E1: does the state-dependent absolute-cap gap survive many bands?

Two families:

1. Directed.  The low state is unshielded; the high state has the absolute cap
   q_1 <= c.  A low band clears in every scenario and a high band clears only
   in the high-price scenario.  The V33 two-interval contradiction is embedded
   unchanged, so every band count should gap.

2. Random.  Random bands, scenarios, weights, cap prefixes and per-state caps.
   This measures how often the gap appears without construction.

The inverse test is the V32/V35 finite-concavity LP.  We report both
unrestricted and monotone concave values; the monotone test is the stronger
one.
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


def _cap_rows(n: int, cap_bands: list[int], cap: float) -> tuple[np.ndarray, float]:
    row = np.zeros(n)
    for b in cap_bands:
        row[b] = 1.0
    return row, float(cap)


def _evaluate(
    bands: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    energies: list[float],
    rows_per_state: list[list[np.ndarray]],
    rhs_per_state: list[list[float]],
    slope: float,
    qmax: float,
) -> dict:
    masks = build_masks(prices, bands)
    coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    n = len(bands)
    unit = np.ones(n)

    qs = []
    for rows, rhs in zip(rows_per_state, rhs_per_state):
        full_rows = [unit.copy()] + list(rows)
        full_rhs = [qmax] + list(rhs)
        qs.append(
            target_linear_effective(
                coeff, masks, weights, slope, full_rows, full_rhs, qmax, tiebreak=True
            )
        )

    if all(np.allclose(qs[0], q) for q in qs[1:]):
        return {"valid": False, "reason": "identical_targets"}
    if all(np.max(q) < 1e-8 for q in qs):
        return {"valid": False, "reason": "zero_targets"}

    states = [
        dict(energy=float(e), q=np.asarray(q), c=coeff)
        for e, q in zip(energies, qs)
    ]
    vertices = [simplex_vertices(n, qmax)] * len(states)
    unrestricted = feasible(states, vertices, masks, prices, weights, monotone=False)
    monotone = feasible(states, vertices, masks, prices, weights, monotone=True)
    regret = None
    if not monotone:
        payload = best_max_regret(states, vertices, masks, prices, weights, monotone=True)
        regret = payload.get("best_max_regret")
    gap_monotone = bool((not monotone) and regret is not None and regret > 1e-3)
    return {
        "valid": True,
        "gap_unrestricted": not unrestricted,
        "gap_monotone": gap_monotone,
        "regret_monotone": regret,
        "targets": [q.tolist() for q in qs],
        "bands": bands.tolist(),
        "prices": prices.tolist(),
        "weights": weights.tolist(),
        "n_bands": n,
        "n_scen": len(prices),
        "energies": [float(e) for e in energies],
        "slope": float(slope),
    }


def directed_trial(rng: np.random.Generator, n: int, n_scen: int, qmax: float) -> dict:
    # Three price levels: low (only band 0 clears), mid (bands 0-1 clear),
    # high (all bands clear).  This is the exact V33 substructure.
    low_price = rng.uniform(140.0, 180.0)
    mid_price = rng.uniform(320.0, 390.0)
    high_price = rng.uniform(620.0, 900.0)
    n_low = max(1, n_scen - 2)
    prices = np.array([low_price] * n_low + [mid_price, high_price])
    weights = np.ones(n_scen) / n_scen
    bands = np.empty(n)
    bands[0] = 100.0
    if n > 1:
        bands[1] = 0.5 * (low_price + mid_price)
    if n > 2:
        bands[2:] = np.linspace(mid_price + 40.0, high_price - 30.0, n - 2)
    bands = np.sort(bands)
    energies = [6.0, 15.0]
    cap = float(rng.uniform(0.0, 3.0))
    # V33 caps all but the top band.  This forces the high-state target into the
    # highest band, which is what produces the sharp two-interval contradiction.
    cap_bands = list(range(n - 1))
    cap_row, cap_rhs = _cap_rows(n, cap_bands, cap)
    rows_per_state = [[], [cap_row]]
    rhs_per_state = [[], [cap_rhs]]
    rec = _evaluate(
        bands, prices, weights, energies, rows_per_state, rhs_per_state, 0.0, qmax
    )
    if rec.get("valid"):
        rec["cap"] = cap
        rec["cap_bands"] = cap_bands
        rec["cap_activation"] = [sum(q) for q in rec["targets"]]
    return rec


def random_trial(rng: np.random.Generator, n: int, n_scen: int, n_states: int, qmax: float) -> dict:
    bands = random_price_grid(rng, n, 50.0, 500.0)
    prices = random_scenarios(rng, n_scen, max(20.0, bands[0] - 30.0), bands[-1] + 300.0)
    weights = dirichlet_weights(rng, n_scen)
    energies = sorted(rng.uniform(5.0, 18.0, n_states).tolist())
    slope = float(rng.uniform(0.0, 1.2 * max(1.0, float(np.max(bands)))))

    rows_per_state: list[list[np.ndarray]] = []
    rhs_per_state: list[list[float]] = []
    caps: list[float] = []
    for _ in range(n_states):
        if rng.random() < 0.25:
            rows_per_state.append([])
            rhs_per_state.append([])
            caps.append(float("nan"))
            continue
        k = int(rng.integers(1, n))
        cap = float(rng.uniform(0.0, qmax))
        row, rhs = _cap_rows(n, list(range(k)), cap)
        rows_per_state.append([row])
        rhs_per_state.append([rhs])
        caps.append(cap)

    rec = _evaluate(
        bands, prices, weights, energies, rows_per_state, rhs_per_state, slope, qmax
    )
    if rec.get("valid"):
        rec["caps"] = caps
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=120)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261116)
    qmax = 5.0
    band_counts = [3, 4, 5, 10, 20]
    scen_counts = [3, 5] if args.quick else [3, 5, 10]
    rows = []

    for n in band_counts:
        for n_scen in scen_counts:
            for trial in range(args.trials):
                rec = directed_trial(rng, n, n_scen, qmax)
                if rec.get("valid"):
                    rec.update(family="directed", trial=trial)
                    rows.append(rec)

    for n in band_counts:
        for n_scen in scen_counts:
            for trial in range(args.trials):
                rec = random_trial(rng, n, n_scen, 3, qmax)
                if rec.get("valid"):
                    rec.update(family="random", trial=trial)
                    rows.append(rec)

    if not rows:
        raise SystemExit("no valid cells; inspect directed/random construction")

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e1_band_gap.csv", index=False)
    summary = (
        frame.groupby(["family", "n_bands", "n_scen"])
        .agg(
            cells=("gap_monotone", "size"),
            gaps_unrestricted=("gap_unrestricted", "sum"),
            gaps_monotone=("gap_monotone", "sum"),
            gap_fraction_monotone=("gap_monotone", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "v35_e1_band_gap_summary.csv", index=False)
    payload = dict(
        trials_per_cell=args.trials,
        quick=args.quick,
        summary=summary.to_dict("records"),
        note=(
            "Directed: low state unshielded, high state q_1<=c. Random: per-state "
            "cap prefixes and caps, 25% unshielded states. Monotone is the "
            "stronger inverse test (g>=0)."
        ),
    )
    (OUT / "v35_e1_band_gap.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
