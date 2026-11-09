"""V28: normalization robustness of the independent-block selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v27_independent_selection import BLOCKS
from v27_normalized_selection import _score as normalized_score
from v27_regime_selection import TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v28"
V27 = Path(__file__).resolve().parents[1] / "reports/v27"
RULES = ("mean_min", "cvar", "mean_regret", "max_regret", "paired", "paired_minimax")


def _normalizations(values: np.ndarray, scalar: np.ndarray) -> dict[str, np.ndarray]:
    finite = np.where(np.abs(scalar) < 1e-9, np.nan, scalar)
    ratio = values / finite[None, :]
    floor = np.maximum(scalar, 1000.0)
    gain_floor = (values - scalar[None, :]) / floor[None, :]
    median_scale = float(np.median(scalar))
    gain_median = (values - scalar[None, :]) / median_scale
    log_ratio = np.log((values + 1.0) / (np.abs(finite)[None, :] + 1.0))
    return dict(
        ratio=ratio,
        gain_floor=gain_floor,
        gain_median=gain_median,
        log_ratio=log_ratio,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pivot = pd.read_csv(V27 / "v27_independent_pivot.csv", index_col=0)
    scalar = pd.read_csv(V27 / "v27_independent_scalar.csv").set_index("event").revenue
    test = pd.read_csv(V27 / "v27_candidate_returns_pivot.csv", index_col=0)[TEST]
    oracle = test.max(axis=0)
    scalar_test = pd.read_csv(V27 / "v27_scalar_returns.csv").set_index("event").revenue[
        TEST
    ]
    rows = []
    for block, events in BLOCKS.items():
        if block != "indep8":
            continue
        values = pivot[events].to_numpy(float)
        scalar_values = scalar.loc[events].to_numpy(float)
        for name, normalized in _normalizations(values, scalar_values).items():
            if not np.isfinite(normalized).all():
                continue
            for rule in RULES:
                scores = np.array(
                    [
                        normalized_score(rule, normalized[i], normalized, np.ones(len(events)))
                        for i in range(len(pivot))
                    ]
                )
                best = int(np.argmax(scores))
                selected = test.iloc[best]
                rho, p = spearmanr(
                    normalized.mean(axis=1) + 0.25 * normalized.min(axis=1),
                    test.mean(axis=1),
                )
                rows.append(
                    dict(
                        block=block,
                        normalization=name,
                        rule=rule,
                        candidate=str(pivot.index[best]),
                        test_mean=float(selected.mean()),
                        test_regret_oracle=float((oracle - selected).mean()),
                        test_gain_scalar=float((selected - scalar_test).mean()),
                        rank_rho=float(rho),
                        rank_p=float(p),
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v28_normalization_robustness.csv", index=False)
    payload = dict(
        block="indep8",
        normalizations=[
            "ratio: G/S",
            "gain_floor: (G-S)/max(S,1000)",
            "gain_median: (G-S)/median(S)",
            "log_ratio: log((G+1)/(|S|+1))",
        ],
        table=frame.to_dict("records"),
    )
    (OUT / "v28_normalization_robustness.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(
        frame[
            ["normalization", "rule", "candidate", "test_mean", "test_gain_scalar", "rank_rho"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
