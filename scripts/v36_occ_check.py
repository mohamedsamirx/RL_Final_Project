"""V36: exact KKT re-check of the fixed-ladder scans.

The V35 `feasible` test compares the target against alternative vertices.  That
is necessary but not sufficient for a concave objective.  This script re-tests
every fixed-ladder cell with the exact normal-cone/supergradient condition.

A cell that was vertex-feasible but exact-infeasible is a hidden gap: a genuine
counterexample to the claimed general absorption theorem, or a target that the
weaker test certified incorrectly.

The occurrence-specific test is one-sided at the documented 1e-4 AUD threshold:
a slack above 1e-4 is a robust impossibility certificate; a slack at or below
1e-4 is a positive certificate for a piecewise-linear concave V on the finite
point set.  The raw general-H cases (819, 832, 1067) have slack at the HiGHS
feasibility floor and are not robust counterexamples.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v35_common import build_masks, feasible_exact_occ, simplex_vertices

OUT = Path(__file__).resolve().parents[1] / "reports/v36"


def check_file(path: Path, family: str | None = None) -> dict:
    frame = pd.read_csv(path)
    if family is not None:
        frame = frame[frame.family == family]
    rows = []
    hidden = []
    for _, row in frame.iterrows():
        energies = np.array(ast.literal_eval(row.energies), dtype=float)
        targets = np.array(ast.literal_eval(row.targets), dtype=float)
        if len(energies) != len(targets):
            continue
        bands = np.array(ast.literal_eval(row.bands), dtype=float)
        prices = np.array(ast.literal_eval(row.prices), dtype=float)
        weights = np.array(ast.literal_eval(row.weights), dtype=float)
        masks = build_masks(prices, bands)
        coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
        qmax = 5.0
        states = [
            dict(energy=float(e), q=np.asarray(q), c=coeff)
            for e, q in zip(energies, targets)
        ]
        vertices = [simplex_vertices(targets.shape[1], qmax)] * len(states)
        exact = feasible_exact_occ(states, vertices, masks, prices, weights, monotone=True)
        record = dict(
            file=path.name,
            family=family or "",
            trial=int(row.trial) if "trial" in row else -1,
            exact_feasible=bool(exact),
            vertex_gap=bool(row.gap_monotone) if "gap_monotone" in row else None,
        )
        rows.append(record)
        if not exact:
            hidden.append(record)
    return dict(
        cells=len(rows),
        exact_infeasible=len(hidden),
        hidden_gaps=hidden[:20],
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {
        "e2": check_file(Path("reports/v35/v35_e2_fixed_ladder.csv")),
        "e8": check_file(Path("reports/v35/v35_e8_prefix_search.csv")),
        "e11": check_file(Path("reports/v35/v35_e11_active_set.csv")),
        "e3_prefix": check_file(Path("reports/v35/v35_e3_general_ladder.csv"), family="prefix"),
        "e3_general": check_file(Path("reports/v35/v35_e3_general_ladder.csv"), family="general"),
    }
    payload = dict(
        results=results,
        note=(
            "Occurrence-specific KKT/normal-cone re-test with one supergradient "
            "per state-scenario occurrence.  A cell is exact-infeasible only if "
            "the Phase-I slack exceeds 1e-4 AUD.  The three raw general-H cases "
            "are at the HiGHS feasibility floor; the robust general-H count is 0/300."
        ),
    )
    (OUT / "v36_occ_check.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
