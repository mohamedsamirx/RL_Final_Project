"""V29: post-process the SA1 replication, including ladder-only selection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from v29_sa1_replication import TEST, VALIDATION

OUT = Path(__file__).resolve().parents[1] / "reports/v29"


def main() -> None:
    raw = pd.read_csv(OUT / "v29_sa1_returns.csv")
    pivot = raw.pivot(index="controller", columns="event", values="revenue")
    validation = pivot[VALIDATION]
    test = pivot[TEST]
    scalar_validation = validation.loc["scalar"]
    scalar_test = test.loc["scalar"]
    norm = validation.div(scalar_validation, axis=1)
    scores = norm.mean(axis=1) + 0.25 * norm.min(axis=1)
    ladders = scores.drop("scalar")
    ladder_test = test.loc[ladders.index]
    rank = spearmanr(ladders, ladder_test.mean(axis=1))
    payload = json.loads((OUT / "v29_sa1_selection.json").read_text())
    payload["ladder_only"] = dict(
        selected=str(ladders.idxmax()),
        score=float(ladders.max()),
        test_mean=float(ladder_test.loc[ladders.idxmax()].mean()),
        test_gain_scalar=float(
            ladder_test.loc[ladders.idxmax()].mean() - scalar_test.mean()
        ),
        rank_rho=float(rank.statistic),
        rank_p=float(rank.pvalue),
        best_ladder_test=str(ladder_test.mean(axis=1).idxmax()),
        best_ladder_test_mean=float(ladder_test.mean(axis=1).max()),
        best_ladder_gain_scalar=float(
            ladder_test.mean(axis=1).max() - scalar_test.mean()
        ),
    )
    (OUT / "v29_sa1_selection.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["ladder_only"], indent=2))


if __name__ == "__main__":
    main()
