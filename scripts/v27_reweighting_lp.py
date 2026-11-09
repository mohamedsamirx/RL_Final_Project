"""Exact L-infinity reweighting LP for V27 shield selection.

For each candidate, minimize the L-infinity distance from the uniform
validation mixture subject to the candidate being the argmax of the exact
mean+0.25*min score.  If the LP is infeasible, no reweighting of the three
validation events can select that ladder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from v26_common import SHIELD, TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"


def exact_flip(
    candidate_values: np.ndarray,
    candidate_min: float,
    all_values: np.ndarray,
    all_mins: np.ndarray,
) -> dict:
    n = len(candidate_values)
    a_ub = []
    b_ub = []
    for index in range(len(all_values)):
        row = candidate_values - all_values[index]
        if np.allclose(row, 0.0) and np.isclose(candidate_min, all_mins[index]):
            continue
        a_ub.append([-row[0], -row[1], -row[2], 0.0])
        b_ub.append(0.25 * (candidate_min - all_mins[index]))
    uniform = 1.0 / n
    for index in range(n):
        row = [0.0] * (n + 1)
        row[index] = 1.0
        row[-1] = -1.0
        a_ub.append(row)
        b_ub.append(uniform)
        row = [0.0] * (n + 1)
        row[index] = -1.0
        row[-1] = -1.0
        a_ub.append(row)
        b_ub.append(-uniform)
    a_eq = [[1.0, 1.0, 1.0, 0.0]]
    b_eq = [1.0]
    result = linprog(
        c=[0.0, 0.0, 0.0, 1.0],
        A_ub=np.array(a_ub, dtype=float),
        b_ub=np.array(b_ub, dtype=float),
        A_eq=np.array(a_eq, dtype=float),
        b_eq=np.array(b_eq, dtype=float),
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, None)],
        method="highs",
    )
    if not result.success:
        return dict(feasible=False, min_linf=None, weights=None)
    return dict(
        feasible=True,
        min_linf=float(result.x[-1]),
        weights=[float(value) for value in result.x[:n]],
    )


def main() -> None:
    pivot = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    validation = pivot[list(SHIELD)].to_numpy(float)
    test = pivot[list(TEST)].to_numpy(float)
    candidates = pivot.index.tolist()
    minimum = validation.min(axis=1)
    test_mean = test.mean(axis=1)
    uniform_winner = candidates[int(np.argmax(validation.mean(axis=1) + 0.25 * minimum))]
    rows = []
    for index, candidate in enumerate(candidates):
        result = exact_flip(
            validation[index], minimum[index], validation, minimum
        )
        rows.append(
            dict(
                candidate=candidate,
                test_mean=float(test_mean[index]),
                validation_score=float(
                    validation[index].mean() + 0.25 * minimum[index]
                ),
                feasible=result["feasible"],
                min_linf=result["min_linf"],
                weights=result["weights"],
            )
        )
    table = pd.DataFrame(rows).sort_values(
        "min_linf", na_position="last"
    )
    table.to_csv(OUT / "v27_reweighting_lp.csv", index=False)
    protective = table[table.test_mean > test_mean[candidates.index(uniform_winner)]]
    flippable = protective[protective.feasible]
    nearest = (
        flippable.sort_values("min_linf").iloc[0].to_dict()
        if len(flippable)
        else None
    )
    never = protective[~protective.feasible].candidate.tolist()
    payload = dict(
        validation_events=list(SHIELD),
        uniform_winner=uniform_winner,
        nearest_protective=nearest,
        protective_candidates=protective.candidate.tolist(),
        protective_never_selectable=never,
        table=table.to_dict("records"),
        note=(
            "Infeasible means no weight on the three validation events makes "
            "that ladder the argmax of the exact mean+0.25*min score. The "
            "protective ladders that are infeasible are outside the "
            "validation-implied choice set."
        ),
    )
    (OUT / "v27_reweighting_lp.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({key: payload[key] for key in ("uniform_winner", "nearest_protective", "protective_never_selectable")}, indent=2))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
