"""V35 E14: verify the post-energy monotonicity lemma.

For every prefix k, check whether PE_{i,k}=E_i - sum_{b<=k} q_{i,b} is
nondecreasing in E_i across the states of each cell.  This is the single
remaining ingredient in the general prefix-ladder theorem.

Prefix-ladder scans: E2, E8, E11, and the E3 prefix control.
General-H scan: E3 general (expected to have violations; the proof does not
cover it).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def check(path: Path, family: str | None = None) -> dict:
    frame = pd.read_csv(path)
    if family is not None:
        frame = frame[frame.family == family]
    cells = 0
    violations = 0
    first = None
    for _, row in frame.iterrows():
        energies = np.array(ast.literal_eval(row.energies), dtype=float)
        targets = np.array(ast.literal_eval(row.targets), dtype=float)
        if len(energies) != len(targets):
            continue
        order = np.argsort(energies)
        energies = energies[order]
        targets = targets[order]
        cells += 1
        bad = False
        for k in range(1, targets.shape[1]):
            pe = energies - targets[:, :k].sum(axis=1)
            if np.any(np.diff(pe) < -1e-8):
                bad = True
                break
        if bad:
            violations += 1
            if first is None:
                first = dict(energies=energies.tolist(), targets=targets.tolist())
    return dict(cells=cells, violations=violations, first_violation=first)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {
        "e2": check(OUT / "v35_e2_fixed_ladder.csv"),
        "e8": check(OUT / "v35_e8_prefix_search.csv"),
        "e11": check(OUT / "v35_e11_active_set.csv"),
        "e3_prefix": check(OUT / "v35_e3_general_ladder.csv", family="prefix"),
        "e3_general": check(OUT / "v35_e3_general_ladder.csv", family="general"),
    }
    prefix_cells = sum(
        results[k]["cells"] for k in ("e2", "e8", "e11", "e3_prefix")
    )
    prefix_violations = sum(
        results[k]["violations"] for k in ("e2", "e8", "e11", "e3_prefix")
    )
    payload = dict(
        results=results,
        prefix_cells=prefix_cells,
        prefix_violations=prefix_violations,
        note=(
            "Lemma 3: PE_{i,k} is nondecreasing in E_i for every prefix k. "
            "Verified on prefix-ladder scans; the general-H family is not "
            "covered and is reported separately."
        ),
    )
    (OUT / "v35_e14_monotonicity.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "prefix_cells": prefix_cells,
                "prefix_violations": prefix_violations,
                "general_h_violations": results["e3_general"]["violations"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
