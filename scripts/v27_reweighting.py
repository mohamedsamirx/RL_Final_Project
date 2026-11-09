"""V27 reweighting and regret-shift analysis.

1. The minimum reweighting of the validation-event mixture that flips the
   selected ladder from the uniform-weight winner to each candidate.
2. The robust (worst-case) ladder as a function of an L-infinity ambiguity
   radius rho around the uniform validation mixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v26_common import SHIELD, TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"


def _grid(step: float = 0.005) -> np.ndarray:
    values = np.arange(0.0, 1.0 + step / 2, step)
    rows = []
    for w1 in values:
        for w2 in values:
            w3 = 1.0 - w1 - w2
            if w3 >= -1e-12:
                rows.append((w1, w2, max(0.0, w3)))
    return np.array(rows)


def main() -> None:
    pivot = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    validation = pivot[list(SHIELD)].to_numpy(float)
    test = pivot[list(TEST)].to_numpy(float)
    candidates = pivot.index.tolist()
    test_mean = test.mean(axis=1)
    uniform = np.full(3, 1.0 / 3.0)
    weights = np.vstack([uniform, _grid(0.005)])
    minimum = validation.min(axis=1)
    weighted = validation @ weights.T + 0.25 * minimum[:, None]
    winners = weighted.argmax(axis=0)
    distance_inf = np.max(np.abs(weights - uniform), axis=1)
    distance_l1 = np.abs(weights - uniform).sum(axis=1)

    # Minimum reweighting for each candidate to become the winner.
    flip = {}
    for index, candidate in enumerate(candidates):
        mask = winners == index
        if not mask.any():
            continue
        flip[candidate] = dict(
            min_linf=float(distance_inf[mask].min()),
            min_l1=float(distance_l1[mask].min()),
            example_weights=weights[mask][np.argmin(distance_inf[mask])].tolist(),
        )
    # The uniform winner and the nearest protective flip.
    uniform_winner = candidates[
        int(np.argmax(validation.mean(axis=1) + 0.25 * minimum))
    ]
    protective = [
        candidate
        for candidate in candidates
        if test_mean[candidates.index(candidate)] > test_mean[candidates.index(uniform_winner)]
    ]
    nearest = min(
        (candidate for candidate in protective if candidate in flip),
        key=lambda candidate: flip[candidate]["min_linf"],
        default=None,
    )
    flip_table = pd.DataFrame(
        [
            dict(
                candidate=candidate,
                test_mean=float(test_mean[index]),
                min_linf=flip.get(candidate, {}).get("min_linf", np.nan),
                min_l1=flip.get(candidate, {}).get("min_l1", np.nan),
                example_weights=flip.get(candidate, {}).get("example_weights", None),
            )
            for index, candidate in enumerate(candidates)
        ]
    ).sort_values("min_linf")
    flip_table.to_csv(OUT / "v27_reweighting.csv", index=False)

    # Robust ladder under an L-infinity ambiguity radius.
    frontier = []
    for rho in np.arange(0.0, 0.501, 0.01):
        mask = distance_inf <= rho + 1e-12
        subset = weighted[:, mask]  # candidates x feasible weights
        worst = subset.min(axis=1)  # worst-case weighted validation return
        best = int(np.argmax(worst))
        frontier.append(
            dict(
                rho=float(rho),
                candidate=candidates[best],
                worst_validation_return=float(worst[best]),
                test_mean=float(test_mean[best]),
                test_regret_oracle=float(test_mean.max() - test_mean[best]),
            )
        )
    frontier_table = pd.DataFrame(frontier)
    frontier_table.to_csv(OUT / "v27_regret_shift.csv", index=False)

    # Sampling scale: n=3 multinomial standard error and Clopper-Pearson.
    se = float(np.sqrt((1 / 3) * (2 / 3) / 3))
    from scipy.stats import beta

    cp_low = float(beta.ppf(0.025, 1, 3))
    cp_high = float(beta.ppf(0.975, 3, 1))
    payload = dict(
        validation_events=list(SHIELD),
        test_events=list(TEST),
        uniform_winner=uniform_winner,
        nearest_protective_flip=nearest,
        nearest_protective=flip.get(nearest, {}) if nearest else None,
        protective_candidates=protective,
        sampling_se=se,
        clopper_pearson=[cp_low, cp_high],
        flip_table=flip_table.to_dict("records"),
        frontier=frontier_table.to_dict("records"),
        note=(
            "The minimum L-infinity reweighting is compared with the n=3 "
            "multinomial standard error and the Clopper-Pearson interval for a "
            "1/3 event probability. A flip smaller than the sampling error means "
            "the shield choice is not identified."
        ),
    )
    (OUT / "v27_reweighting.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in ("uniform_winner", "nearest_protective_flip", "nearest_protective", "sampling_se", "clopper_pearson")}, indent=2))
    print(flip_table.head(8).to_string(index=False))
    print(frontier_table.iloc[::10].to_string(index=False))


if __name__ == "__main__":
    main()
