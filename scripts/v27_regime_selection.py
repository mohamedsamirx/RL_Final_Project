"""V27 regime-diverse selection and exact reweighting.

Compares the standard rules with a mixture-matched rule that weights validation
events to the test panel's calm/stress/mixed proportions.  Also solves the exact
L-infinity reweighting LP for each candidate on the clean six-event block and
the seven-event high-opportunity block.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import spearmanr

from v25_common import EVENT_REGIME
from v27_selection_rules import _features, rule_score

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
TEST = [
    "nov_2025_stress",
    "dec_2025_calm",
    "dec_2025_stress",
    "jan_2026",
    "feb_2026",
    "mar_2026",
    "apr_2026",
    "jun_2026",
    "jul_2026",
    "aug_2026",
    "sep_2026",
    "oct_2026_stress",
    "oct_2026_calm",
    "nov_2026",
]
CLEAN6 = [
    "v27_val_2025_02_short",
    "v27_val_2025_03_cluster",
    "v27_val_2025_04_short",
    "v27_val_2025_05_long",
    "v27_val_2025_10_single20k",
    "sep_2025",
]
HIGHOPP7 = [
    "v27_val_2025_02_short",
    "v27_val_2025_03_cluster",
    "v27_val_2025_04_short",
    "v27_val_2025_05_long",
    "v27_val_2025_06_long_highopp",
    "v27_val_2025_10_single20k",
    "sep_2025",
]
RULES = [
    "mean_min",
    "cvar",
    "minimax_regret",
    "paired",
    "paired_minimax",
    "regime_weighted",
    "mixture_matched",
]


def _regime(event: str) -> str:
    if event in {"sep_2025", "jul_2025"}:
        return "calm"
    if event == "jun_2025":
        return "stress"
    return EVENT_REGIME.get(event, "mixed")


def _mixture_weights(validation: list[str], test: list[str]) -> np.ndarray:
    test_counts = pd.Series([_regime(event) for event in test]).value_counts(
        normalize=True
    )
    validation_regimes = [_regime(event) for event in validation]
    counts = pd.Series(validation_regimes).value_counts()
    weights = np.zeros(len(validation))
    for index, regime in enumerate(validation_regimes):
        weights[index] = float(test_counts.get(regime, 0.0)) / float(counts[regime])
    if weights.sum() <= 0:
        weights[:] = 1.0 / len(validation)
    return weights / weights.sum()


def _exact_flip(
    values: np.ndarray, vmin: float, all_values: np.ndarray, all_mins: np.ndarray
) -> dict:
    n = len(values)
    uniform = 1.0 / n
    a_ub = []
    b_ub = []
    for index in range(len(all_values)):
        diff = values - all_values[index]
        dm = vmin - all_mins[index]
        if np.allclose(diff, 0.0) and np.isclose(dm, 0.0):
            continue
        a_ub.append(list(-diff) + [0.0])
        b_ub.append(0.25 * dm)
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
    result = linprog(
        c=[0.0] * n + [1.0],
        A_ub=np.array(a_ub, dtype=float),
        b_ub=np.array(b_ub, dtype=float),
        A_eq=np.array([[1.0] * n + [0.0]], dtype=float),
        b_eq=np.array([1.0], dtype=float),
        bounds=[(0.0, 1.0)] * n + [(0.0, None)],
        method="highs",
    )
    if not result.success:
        return dict(feasible=False, min_linf=None, weights=None)
    return dict(
        feasible=True,
        min_linf=float(result.x[-1]),
        weights=[float(value) for value in result.x[:n]],
    )


def _analyze_block(
    pivot: pd.DataFrame,
    scalar: pd.Series,
    validation: list[str],
    block_name: str,
) -> dict:
    v_all = pivot[validation].to_numpy(float)
    t_all = pivot[TEST].to_numpy(float)
    scalar_v = scalar.loc[validation].to_numpy(float)
    scalar_t = scalar.loc[TEST].to_numpy(float)
    minimum = v_all.min(axis=1)
    test_mean = t_all.mean(axis=1)
    oracle = t_all.max(axis=0)
    uniform_winner = str(pivot.index[int(np.argmax(v_all.mean(axis=1) + 0.25 * minimum))])
    features = {event: _features(event) for event in validation}
    severe_weights = np.array(
        [
            1.0
            + 0.2 * features[event]["n5k"]
            + features[event]["n15k"]
            + 0.5 * features[event]["longest_run"]
            for event in validation
        ]
    )
    mixture = _mixture_weights(validation, TEST)
    rows = []
    for rule in RULES:
        weights = mixture if rule == "mixture_matched" else severe_weights
        scores = np.array(
            [
                rule_score(rule if rule != "mixture_matched" else "regime_weighted",
                           v_all[index], v_all, scalar_v, weights)
                for index in range(len(pivot))
            ]
        )
        best = int(np.argmax(scores))
        candidate = str(pivot.index[best])
        values = t_all[best]
        rows.append(
            dict(
                block=block_name,
                rule=rule,
                candidate=candidate,
                test_mean=float(values.mean()),
                test_min=float(values.min()),
                test_regret_oracle=float((oracle - values).mean()),
                test_regret_scalar=float((scalar_t - values).mean()),
            )
        )
    table = pd.DataFrame(rows)
    # Rank information.
    score = v_all.mean(axis=1) + 0.25 * minimum
    rho, p_rho = spearmanr(score, test_mean)
    # Exact flips.
    flips = []
    for index, candidate in enumerate(pivot.index):
        result = _exact_flip(v_all[index], minimum[index], v_all, minimum)
        flips.append(
            dict(
                block=block_name,
                candidate=str(candidate),
                test_mean=float(test_mean[index]),
                validation_score=float(score[index]),
                feasible=result["feasible"],
                min_linf=result["min_linf"],
                weights=result["weights"],
            )
        )
    flip_table = pd.DataFrame(flips).sort_values("min_linf", na_position="last")
    protective = flip_table[flip_table.test_mean > test_mean[pivot.index.get_loc(uniform_winner)]]
    return dict(
        block=block_name,
        validation_events=validation,
        uniform_winner=uniform_winner,
        rank_spearman=float(rho),
        rank_p=float(p_rho),
        table=table.to_dict("records"),
        flips=flip_table.to_dict("records"),
        protective_never_selectable=protective[~protective.feasible].candidate.tolist(),
        protective_feasible=protective[protective.feasible].candidate.tolist(),
        mixture_weights=dict(zip(validation, mixture.tolist())),
    )


def main() -> None:
    pivot = pd.read_csv(OUT / "v27_regime_pivot.csv", index_col=0)
    validation_scalar = pd.read_csv(OUT / "v27_regime_scalar.csv").set_index(
        "event"
    ).revenue
    test_scalar = pd.read_csv(OUT / "v27_scalar_returns.csv").set_index(
        "event"
    ).revenue
    scalar = pd.concat([validation_scalar, test_scalar.loc[TEST]])
    blocks = {
        "clean6": CLEAN6,
        "highopp7": HIGHOPP7,
    }
    payload = {}
    tables = []
    for name, validation in blocks.items():
        result = _analyze_block(pivot, scalar, validation, name)
        payload[name] = result
        tables.extend(result["table"])
        flip = pd.DataFrame(result["flips"])
        flip.to_csv(OUT / f"v27_regime_reweighting_{name}.csv", index=False)
    (OUT / "v27_regime_selection.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    table = pd.DataFrame(tables)
    table.to_csv(OUT / "v27_regime_selection.csv", index=False)
    print(table.to_string(index=False))
    for name in blocks:
        result = payload[name]
        print(
            name,
            "uniform", result["uniform_winner"],
            "rho", round(result["rank_spearman"], 3),
            "p", round(result["rank_p"], 3),
            "never", result["protective_never_selectable"],
            "feasible", result["protective_feasible"],
        )


if __name__ == "__main__":
    main()
