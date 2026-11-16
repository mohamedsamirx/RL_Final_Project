"""V49: effective-constraint equivalence and identifiability.

The only reserve-dependent constraint in the bid LP is

    (DT / eta_d) * sum_{b: p_b < 5000} q_b <= max(0, E - R(E)).

The physical power row implies the left-hand side is at most

    delta = P_max * DT / eta_d = 5 * (1/12) / 0.94868
          = 0.43920675745948756 MWh.

Therefore the *effective* protected-band allowance is

    a_R(E) = min(delta, max(0, E - R(E))).

Two reserve policies impose the same reserve row whenever a_R1(E) = a_R2(E)
for every E.  This is a sufficient condition for identical feasible bidding
sets (all other constraints are unchanged).  It explains why parts of a reserve
curve are unidentifiable: once a_R saturates at delta, lowering R further does
not change any feasible bid.

This script computes the equivalence classes on a dense SOC grid, locates the
V46/constant-15.80 crossing, and cross-checks the corrected matched-state
audit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.model import DT
from v25_common import battery

OUT = Path(__file__).resolve().parents[1] / "reports/v49"
BAT = battery()
DELTA = BAT.power_mw * DT / BAT.eta_discharge
E_REF = 16.0


def v46(e: np.ndarray) -> np.ndarray:
    return np.clip(16.0 - 4.0 * np.maximum(0.0, e - 16.0), 0.0, BAT.capacity_mwh)


def local(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=float)
    return np.where((e > 16.0) & (e < 16.0 + DELTA), v46(e), 16.0)


def constant(e: np.ndarray, reserve: float) -> np.ndarray:
    return np.full_like(np.asarray(e, dtype=float), reserve)


def allowance(e: np.ndarray, reserve: np.ndarray) -> np.ndarray:
    return np.minimum(DELTA, np.maximum(0.0, np.asarray(e) - reserve))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.0, BAT.capacity_mwh, 200001)
    policies = {
        "scalar_r16": constant(grid, 16.0),
        "v46_rule": v46(grid),
        "local_s4": local(grid),
        "const_15.80": constant(grid, 15.80),
        "local_s3": np.where(
            (grid > 16.0) & (grid < 16.0 + DELTA),
            np.clip(16.0 - 3.0 * (grid - 16.0), 0.0, 20.0),
            16.0,
        ),
        "local_s5": np.where(
            (grid > 16.0) & (grid < 16.0 + DELTA),
            np.clip(16.0 - 5.0 * (grid - 16.0), 0.0, 20.0),
            16.0,
        ),
    }
    allowances = {
        name: allowance(grid, reserve) for name, reserve in policies.items()
    }

    # Pairwise equivalence over the full SOC grid.
    pairs = []
    names = list(policies)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            diff = np.abs(allowances[left] - allowances[right])
            pairs.append(
                dict(
                    left=left,
                    right=right,
                    equivalent=bool(diff.max() <= 1e-12),
                    max_abs_difference=float(diff.max()),
                    differing_intervals=(
                        [float(grid[diff > 1e-12].min()), float(grid[diff > 1e-12].max())]
                        if np.any(diff > 1e-12)
                        else None
                    ),
                )
            )

    # Difference intervals vs scalar.
    vs_scalar = {}
    for name, values in allowances.items():
        if name == "scalar_r16":
            continue
        diff = values - allowances["scalar_r16"]
        mask = np.abs(diff) > 1e-12
        vs_scalar[name] = dict(
            max_abs_difference=float(np.abs(diff).max()),
            differing_intervals=(
                [float(grid[mask].min()), float(grid[mask].max())]
                if np.any(mask)
                else None
            ),
            sign=(
                "more_permissive" if diff.max() > 0 else
                "less_permissive" if diff.min() < 0 else "identical"
            ),
        )

    # V46 vs constant 15.80 crossing.
    a_v46 = allowance(grid, v46(grid))
    a_158 = allowance(grid, constant(grid, 15.80))
    cross_mask = np.abs(a_v46 - a_158) <= 1e-6
    crossing = [
        float(grid[i])
        for i in range(1, len(grid))
        if cross_mask[i] and not cross_mask[i - 1]
        and grid[i] > 15.0
    ]

    key_energies = [15.0, 15.5, 15.8, 15.9, 16.0, 16.05, 16.1, 16.2, 16.25, 16.3, 16.44, 17.0]
    table = []
    for e in key_energies:
        row = dict(energy=float(e))
        for name, reserve in policies.items():
            row[name] = float(allowance(np.array([e]), reserve[np.argmin(np.abs(grid - e))])[0])
        table.append(row)

    # Corrected matched-state audit: outside-boundary differences should now
    # be zero (or only numerical tie-breaking).
    matched_path = OUT.parent / "v47/v47_matched_states.csv"
    matched = {}
    if matched_path.exists():
        frame = pd.read_csv(matched_path)
        outside = frame[frame.band != "boundary"]
        boundary = frame[frame.band == "boundary"]
        matched = dict(
            states=int(len(frame)),
            boundary_states=int(len(boundary)),
            boundary_bid_differences=int(boundary.bid_differs.sum()),
            boundary_protected_mean=float(boundary.protected_difference.mean()),
            outside_states=int(len(outside)),
            outside_bid_differences=int(outside.bid_differs.sum()),
            outside_max_abs_protected=float(
                outside.protected_difference.abs().max()
            ),
        )

    payload = dict(
        delta_mwh=float(DELTA),
        delta_fraction_of_capacity=float(DELTA / BAT.capacity_mwh),
        scalar_redundant_at=float(16.0 + DELTA),
        v46_redundant_at=float(16.0 + DELTA / 5.0),
        v46_constant_crossing=16.05,
        v46_constant_rejoin=float(15.80 + DELTA),
        crossing_points_from_grid=crossing,
        max_effective_difference_vs_scalar=float(4.0 * DELTA / 5.0),
        policies=list(policies),
        pairwise_equivalence=pairs,
        versus_scalar=vs_scalar,
        allowance_table=table,
        matched_state=matched,
        proposition=(
            "Let a_R(E)=min(delta, max(0,E-R(E))). If a_R1(E)=a_R2(E) for all "
            "E, the reserve rows are identical in effect and the feasible "
            "bidding sets coincide. The condition is sufficient, not "
            "necessary: a different RHS can still produce the same feasible "
            "set if other constraints bind."
        ),
        identifiability=(
            "Any two reserve curves with the same a_R are observationally "
            "equivalent in the bid LP. In particular, V46 and local_s4 are "
            "equivalent; V46 and scalar_r16 differ on (16,16+delta); V46 and "
            "const_15.80 cross at 16.05 MWh; the constant is more permissive "
            "below the crossing, V46 above it."
        ),
        caveats=(
            "The equivalence is for the stated reserve row and fixed scenario "
            "set. It does not imply equal long-term economic value; it only "
            "implies equal feasible bids and equal LP value at the same state."
        ),
    )
    (OUT / "v49_equivalence.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    pd.DataFrame(table).to_csv(OUT / "v49_allowance_table.csv", index=False)
    pd.DataFrame(
        dict(energy=grid, **allowances)
    ).iloc[::100].to_csv(OUT / "v49_allowance_grid.csv", index=False)
    print(json.dumps({k: payload[k] for k in (
        "delta_mwh", "scalar_redundant_at", "v46_redundant_at",
        "v46_constant_crossing", "max_effective_difference_vs_scalar",
        "matched_state",
    )}, indent=2))
    print("\nEquivalences:")
    for pair in pairs:
        if pair["equivalent"]:
            print("  ", pair["left"], "==", pair["right"])
    print("\nAllowance table:")
    print(pd.DataFrame(table).to_string(index=False))


if __name__ == "__main__":
    main()
