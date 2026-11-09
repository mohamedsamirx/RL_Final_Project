"""V28: decision-aware validation-event selection (DASS prototype)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v27_normalized_selection import _score
from v27_regime_selection import TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v28"
V27 = Path(__file__).resolve().parents[1] / "reports/v27"
DATES = {
    "v27_val_2024_01_long_moderate": "2024-01-21",
    "v27_val_2024_02_cluster": "2024-02-29",
    "v27_val_2024_05_long_highopp": "2024-05-08",
    "v27_val_2024_06_calm": "2024-06-03",
    "v27_val_2024_08_highopp": "2024-08-05",
    "v27_val_2024_09_single15k": "2024-09-29",
    "v27_val_2024_11_long": "2024-11-27",
    "v27_val_2024_12_short": "2024-12-06",
    "v27_val_2025_03_cluster": "2025-03-15",
    "v27_val_2025_05_long": "2025-05-13",
}
EVENTS = list(DATES)
CALM = {"v27_val_2024_06_calm"}
SHORT = {
    "v27_val_2024_01_long_moderate",
    "v27_val_2024_02_cluster",
    "v27_val_2024_09_single15k",
    "v27_val_2024_12_short",
}
LONG = {
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_08_highopp",
    "v27_val_2024_11_long",
    "v27_val_2025_05_long",
}


def _selection_test(
    pivot: pd.DataFrame,
    scalar: pd.Series,
    test: pd.DataFrame,
    scalar_test: pd.Series,
    events: list[str],
) -> dict:
    v = pivot[events].to_numpy(float)
    s = scalar.loc[events].to_numpy(float)
    norm = v / s[None, :]
    scores = np.array(
        [_score("mean_min", norm[i], norm, np.ones(len(events))) for i in range(len(pivot))]
    )
    best = int(np.argmax(scores))
    values = test.loc[pivot.index[best]]
    rho, p = spearmanr(
        norm.mean(axis=1) + 0.25 * norm.min(axis=1), test.mean(axis=1)
    )
    return dict(
        candidate=str(pivot.index[best]),
        test_mean=float(values.mean()),
        test_gain_scalar=float((values - scalar_test).mean()),
        rank_rho=float(rho),
        rank_p=float(p),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pivot = pd.read_csv(OUT / "v28_independent10_pivot.csv", index_col=0)
    scalar = pd.read_csv(OUT / "v28_independent10_scalar.csv").set_index("event").revenue
    test = pd.read_csv(V27 / "v27_candidate_returns_pivot.csv", index_col=0)[TEST]
    test = test.loc[pivot.index]
    scalar_test = pd.read_csv(V27 / "v27_scalar_returns.csv").set_index("event").revenue[
        TEST
    ]
    v = pivot[EVENTS].to_numpy(float)
    s = scalar.loc[EVENTS].to_numpy(float)
    sep = np.abs(v[:, None, :] - v[None, :, :]) / np.maximum(s[None, None, :], 1.0)
    max_sep = sep.max(axis=2)
    pairs = [
        (i, j)
        for i in range(len(pivot))
        for j in range(i + 1, len(pivot))
        if max_sep[i, j] > 1e-9
    ]

    def dass(events: list[str]) -> float:
        indices = [EVENTS.index(event) for event in events]
        return float(min(sep[i, j, indices].max() for i, j in pairs))

    def covered(events: list[str]) -> bool:
        chosen = set(events)
        return bool(chosen & CALM and chosen & SHORT and chosen & LONG)

    rows = []
    feasible_by_size: dict[int, list[list[str]]] = {}
    for size in (6, 8):
        feasible = [
            list(subset)
            for subset in itertools.combinations(EVENTS, size)
            if covered(list(subset))
        ]
        feasible_by_size[size] = feasible
        for events in feasible:
            selected = _selection_test(pivot, scalar, test, scalar_test, events)
            rows.append(
                dict(
                    design="dass",
                    size=size,
                    events=events,
                    dass=dass(events),
                    **selected,
                )
            )
    rng = np.random.default_rng(20261109)
    for size in (6, 8):
        feasible = feasible_by_size[size]
        for design in ("random", "chronological", "severity", "regime"):
            trials = 200 if design == "random" else 1
            for _ in range(trials):
                if design == "random":
                    events = list(feasible[rng.integers(0, len(feasible))])
                elif design == "chronological":
                    events = sorted(EVENTS, key=lambda e: DATES[e])[:size]
                elif design == "severity":
                    events = sorted(EVENTS, key=lambda e: -float(scalar[e]))[:size]
                else:
                    ordered = sorted(EVENTS, key=lambda e: -float(scalar[e]))
                    events = list(dict.fromkeys(sorted(CALM) + ordered))[:size]
                selected = _selection_test(pivot, scalar, test, scalar_test, events)
                rows.append(
                    dict(
                        design=design,
                        size=size,
                        events=events,
                        dass=dass(events),
                        **selected,
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v28_dass_subsets.csv", index=False)
    summary = (
        frame.groupby(["design", "size"])
        .agg(
            n=("test_mean", "size"),
            test_mean=("test_mean", "mean"),
            test_p05=("test_mean", lambda x: float(np.quantile(x, 0.05))),
            test_p50=("test_mean", lambda x: float(np.quantile(x, 0.50))),
            test_p95=("test_mean", lambda x: float(np.quantile(x, 0.95))),
            dass_mean=("dass", "mean"),
            dass_max=("dass", "max"),
            top_candidate=("candidate", lambda x: x.value_counts().index[0]),
            top_frequency=("candidate", lambda x: float(x.value_counts(normalize=True).iloc[0])),
            rank_rho_mean=("rank_rho", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "v28_dass_summary.csv", index=False)
    payload = dict(
        events=EVENTS,
        n_distinct_pairs=len(pairs),
        summary=summary.to_dict("records"),
        dass_best=frame[frame.design == "dass"]
        .sort_values("dass", ascending=False)
        .head(10)
        .to_dict("records"),
        note=(
            "DASS is the max-min pairwise separation objective. DASS subsets "
            "are constrained to include calm, short and long coverage. Test "
            "means are the selected 14-pool ladder on the frozen 14-window panel."
        ),
    )
    (OUT / "v28_dass_selection.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))
    print("\nDASS best:")
    print(
        frame[frame.design == "dass"]
        .sort_values("dass", ascending=False)
        .head(8)[["size", "dass", "candidate", "test_mean", "test_gain_scalar", "rank_rho"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
