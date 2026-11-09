"""V29: sign-consistency and rank-stability event-selection objectives."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v27_regime_selection import TEST
from v28_independent10 import EVENTS
from v28_dass_selection import CALM, LONG, SHORT, _selection_test

OUT = Path(__file__).resolve().parents[1] / "reports/v29"
V27 = Path(__file__).resolve().parents[1] / "reports/v27"
V28 = Path(__file__).resolve().parents[1] / "reports/v28"


def _covered(events: list[str]) -> bool:
    chosen = set(events)
    return bool(chosen & CALM and chosen & SHORT and chosen & LONG)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pivot = pd.read_csv(V28 / "v28_independent10_pivot.csv", index_col=0)
    scalar = pd.read_csv(V28 / "v28_independent10_scalar.csv").set_index("event").revenue
    test = pd.read_csv(V27 / "v27_candidate_returns_pivot.csv", index_col=0)[TEST]
    test = test.loc[pivot.index]
    scalar_test = pd.read_csv(V27 / "v27_scalar_returns.csv").set_index("event").revenue[
        TEST
    ]
    values = pivot[EVENTS]
    # Pairwise sign consistency: fraction of events agreeing with the majority
    # sign. Pairs that never differ are excluded.
    signs = {}
    for i in range(len(pivot)):
        for j in range(i + 1, len(pivot)):
            diff = values.iloc[i] - values.iloc[j]
            if (diff.abs() < 1e-9).all():
                continue
            signs[(i, j)] = np.sign(diff.to_numpy(float))
    # Rank stability: Spearman correlation between event rankings of ladders.
    ranks = np.vstack(
        [values[event].rank().to_numpy(float) for event in EVENTS]
    )
    rank_corr = np.eye(len(EVENTS))
    for a in range(len(EVENTS)):
        for b in range(a + 1, len(EVENTS)):
            rho, _ = spearmanr(ranks[a], ranks[b])
            rank_corr[a, b] = rank_corr[b, a] = float(rho)

    rows = []
    for size in (6, 8):
        for subset in itertools.combinations(EVENTS, size):
            events = list(subset)
            if not _covered(events):
                continue
            indices = [EVENTS.index(event) for event in events]
            consistency = min(
                max(
                    float((signs[pair][indices] > 0).mean()),
                    float((signs[pair][indices] < 0).mean()),
                )
                for pair in signs
            )
            stability = float(
                rank_corr[np.ix_(indices, indices)][
                    np.triu_indices(len(indices), 1)
                ].min()
            )
            selected = _selection_test(pivot, scalar, test, scalar_test, events)
            rows.append(
                dict(
                    size=size,
                    events=events,
                    consistency=consistency,
                    stability=stability,
                    **selected,
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v29_objective_subsets.csv", index=False)
    summary = (
        frame.groupby("size")
        .apply(
            lambda group: pd.Series(
                {
                    "n": len(group),
                    "consistency_max": group.consistency.max(),
                    "stability_max": group.stability.max(),
                    "consistency_top_test": group.sort_values(
                        "consistency", ascending=False
                    ).test_mean.iloc[0],
                    "stability_top_test": group.sort_values(
                        "stability", ascending=False
                    ).test_mean.iloc[0],
                    "best_test": group.test_mean.max(),
                    "median_test": group.test_mean.median(),
                    "consistency_top_candidate": group.sort_values(
                        "consistency", ascending=False
                    ).candidate.iloc[0],
                    "stability_top_candidate": group.sort_values(
                        "stability", ascending=False
                    ).candidate.iloc[0],
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    summary.to_csv(OUT / "v29_objective_summary.csv", index=False)
    payload = dict(
        events=EVENTS,
        summary=summary.to_dict("records"),
        consistency_best=frame.sort_values("consistency", ascending=False)
        .head(8)[["size", "consistency", "stability", "candidate", "test_mean"]]
        .to_dict("records"),
        stability_best=frame.sort_values("stability", ascending=False)
        .head(8)[["size", "consistency", "stability", "candidate", "test_mean"]]
        .to_dict("records"),
    )
    (OUT / "v29_objective_selection.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
