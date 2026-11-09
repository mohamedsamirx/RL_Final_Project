"""V27 rank-information diagnostic.

Does the three-event validation score rank the 14 candidate ladders in the same
order as the frozen test panel?  If not, the validation block carries no
selection information, independent of the rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from v26_common import SHIELD, TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"


def main() -> None:
    pivot = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    validation = pivot[list(SHIELD)].to_numpy(float)
    test = pivot[list(TEST)].to_numpy(float)
    mean_validation = validation.mean(axis=1)
    score = mean_validation + 0.25 * validation.min(axis=1)
    max_regret = np.array(
        [
            (validation.max(axis=0) - validation[index]).max()
            for index in range(len(validation))
        ]
    )
    test_mean = test.mean(axis=1)
    rows = []
    for name, values, label in (
        ("mean_plus_min", score, "selection score"),
        ("validation_mean", mean_validation, "validation mean"),
        ("max_regret", -max_regret, "negative max regret"),
    ):
        rho, p_rho = spearmanr(values, test_mean)
        r, p_r = pearsonr(values, test_mean)
        rows.append(
            dict(
                statistic=name,
                spearman=float(rho),
                spearman_p=float(p_rho),
                pearson=float(r),
                pearson_p=float(p_r),
                label=label,
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "v27_rank_information.csv", index=False)
    detail = pd.DataFrame(
        dict(
            candidate=pivot.index,
            validation_mean=mean_validation,
            selection_score=score,
            max_regret=max_regret,
            test_mean=test_mean,
        )
    ).sort_values("test_mean", ascending=False)
    detail.to_csv(OUT / "v27_rank_information_detail.csv", index=False)
    payload = dict(
        validation_events=list(SHIELD),
        test_events=list(TEST),
        n_candidates=len(pivot),
        table=table.to_dict("records"),
        detail=detail.to_dict("records"),
        conclusion=(
            "If the Spearman correlations are near zero and their p-values are "
            "large, the validation block does not rank the candidate ladders."
        ),
    )
    (OUT / "v27_rank_information.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(table.to_string(index=False))
    print(detail.to_string(index=False))


if __name__ == "__main__":
    main()
