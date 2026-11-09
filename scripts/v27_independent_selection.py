"""V27 independent-block selection analysis.

Uses the 2024 windows (which predate both the V26 hand-value tuning and the V26
shield validation) plus March/May 2025, with and without a 2024 calm week.
Compares raw and scalar-normalized selection rules, exact reweighting LP
feasibility, rank information, leave-one-event-out, and an event bootstrap.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v27_normalized_selection import _score as normalized_score
from v27_regime_selection import TEST, _exact_flip
from v27_selection_rules import rule_score

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
RULES = (
    "mean_min",
    "cvar",
    "minimax_regret",
    "max_regret",
    "paired",
    "paired_minimax",
    "mixture_matched",
)
RAW_RULES = (
    "mean_min",
    "cvar",
    "minimax_regret",
    "paired",
    "paired_minimax",
)
BLOCKS = {
    "indep8": [
        "v27_val_2024_01_long_moderate",
        "v27_val_2024_05_long_highopp",
        "v27_val_2024_06_calm",
        "v27_val_2024_09_single15k",
        "v27_val_2024_11_long",
        "v27_val_2024_12_short",
        "v27_val_2025_03_cluster",
        "v27_val_2025_05_long",
    ],
    "indep7_nocalm": [
        "v27_val_2024_01_long_moderate",
        "v27_val_2024_05_long_highopp",
        "v27_val_2024_09_single15k",
        "v27_val_2024_11_long",
        "v27_val_2024_12_short",
        "v27_val_2025_03_cluster",
        "v27_val_2025_05_long",
    ],
    "indep8_plus_oct": [
        "v27_val_2024_01_long_moderate",
        "v27_val_2024_05_long_highopp",
        "v27_val_2024_06_calm",
        "v27_val_2024_09_single15k",
        "v27_val_2024_11_long",
        "v27_val_2024_12_short",
        "v27_val_2025_03_cluster",
        "v27_val_2025_05_long",
        "v27_val_2025_10_single20k",
    ],
    "ten_plus_2024": [
        "v27_val_2024_01_long_moderate",
        "v27_val_2024_05_long_highopp",
        "v27_val_2024_06_calm",
        "v27_val_2024_09_single15k",
        "v27_val_2024_11_long",
        "v27_val_2024_12_short",
        "v27_val_2025_02_short",
        "v27_val_2025_03_cluster",
        "v27_val_2025_04_short",
        "v27_val_2025_05_long",
        "v27_val_2025_10_single20k",
    ],
}


def _analyze(pivot: pd.DataFrame, scalar: pd.Series, block: str, events: list[str]) -> dict:
    v_all = pivot[events].to_numpy(float)
    t_all = pivot[TEST].to_numpy(float)
    scalar_v = scalar.loc[events].to_numpy(float)
    scalar_t = scalar.loc[TEST].to_numpy(float)
    normalized = v_all / scalar_v[None, :]
    raw_scores = v_all.mean(axis=1) + 0.25 * v_all.min(axis=1)
    norm_scores = normalized.mean(axis=1) + 0.25 * normalized.min(axis=1)
    test_mean = t_all.mean(axis=1)
    oracle = t_all.max(axis=0)
    rows = []
    weights = np.ones(len(events))
    for family, values in (("raw", v_all), ("normalized", normalized)):
        rules = RAW_RULES if family == "raw" else RULES
        for rule in rules:
            scores = np.array(
                [
                    (
                        rule_score(rule, values[index], values, scalar_v, weights)
                        if family == "raw"
                        else normalized_score(rule, values[index], values, weights)
                    )
                    for index in range(len(pivot))
                ]
            )
            best = int(np.argmax(scores))
            selected = t_all[best]
            rows.append(
                dict(
                    block=block,
                    family=family,
                    rule=rule,
                    candidate=str(pivot.index[best]),
                    validation_score=float(scores[best]),
                    test_mean=float(selected.mean()),
                    test_min=float(selected.min()),
                    test_regret_oracle=float((oracle - selected).mean()),
                    test_regret_scalar=float((scalar_t - selected).mean()),
                )
            )
    table = pd.DataFrame(rows)
    # Rank information.
    rho_raw, p_raw = spearmanr(raw_scores, test_mean)
    rho_norm, p_norm = spearmanr(norm_scores, test_mean)
    # Exact reweighting LP on the normalized score.
    minimum = normalized.min(axis=1)
    flips = []
    for index, candidate in enumerate(pivot.index):
        result = _exact_flip(normalized[index], minimum[index], normalized, minimum)
        flips.append(
            dict(
                block=block,
                candidate=str(candidate),
                test_mean=float(test_mean[index]),
                validation_score=float(norm_scores[index]),
                feasible=result["feasible"],
                min_linf=result["min_linf"],
                weights=result["weights"],
            )
        )
    flip_table = pd.DataFrame(flips).sort_values("min_linf", na_position="last")
    uniform_winner = str(pivot.index[int(np.argmax(norm_scores))])
    protective = flip_table[
        flip_table.test_mean > test_mean[pivot.index.get_loc(uniform_winner)]
    ]
    # LOO for the two headline rules.
    loo = []
    for rule in ("minimax_regret", "paired_minimax", "mean_min"):
        for heldout in events:
            keep = [event for event in events if event != heldout]
            sample = pivot[keep].to_numpy(float) / scalar.loc[keep].to_numpy(float)[
                None, :
            ]
            scores = np.array(
                [
                    normalized_score(rule, sample[index], sample, np.ones(len(keep)))
                    for index in range(len(pivot))
                ]
            )
            best = int(np.argmax(scores))
            values = t_all[best]
            loo.append(
                dict(
                    block=block,
                    rule=rule,
                    heldout=heldout,
                    candidate=str(pivot.index[best]),
                    test_mean=float(values.mean()),
                    test_regret_oracle=float((oracle - values).mean()),
                    test_regret_scalar=float((scalar_t - values).mean()),
                )
            )
    # Event bootstrap for the headline normalized rules.
    bootstrap = []
    for rule in ("mean_min", "paired_minimax"):
        rng = np.random.default_rng(20261109)
        counts: dict[str, int] = {}
        means = []
        for _ in range(2000):
            indices = rng.integers(0, len(events), size=len(events))
            sample = normalized[:, indices]
            scores = np.array(
                [
                    normalized_score(rule, sample[index], sample, np.ones(len(events)))
                    for index in range(len(pivot))
                ]
            )
            best = int(np.argmax(scores))
            name = str(pivot.index[best])
            counts[name] = counts.get(name, 0) + 1
            means.append(float(t_all[best].mean()))
        bootstrap.append(
            dict(
                block=block,
                rule=rule,
                selection_counts={k: v / 2000 for k, v in sorted(counts.items())},
                test_mean_p05=float(np.quantile(means, 0.05)),
                test_mean_p50=float(np.quantile(means, 0.50)),
                test_mean_p95=float(np.quantile(means, 0.95)),
            )
        )
    return dict(
        block=block,
        validation_events=events,
        uniform_winner=uniform_winner,
        rank_raw=float(rho_raw),
        rank_raw_p=float(p_raw),
        rank_normalized=float(rho_norm),
        rank_normalized_p=float(p_norm),
        protective_feasible=protective[protective.feasible].candidate.tolist(),
        protective_never_selectable=protective[~protective.feasible].candidate.tolist(),
        table=table.to_dict("records"),
        flips=flip_table.to_dict("records"),
        loo=loo,
        bootstrap=bootstrap,
    )


def main() -> None:
    pivot = pd.read_csv(OUT / "v27_independent_pivot.csv", index_col=0)
    scalar = pd.read_csv(OUT / "v27_independent_scalar.csv").set_index("event").revenue
    payload = {}
    tables = []
    loos = []
    bootstraps = []
    for block, events in BLOCKS.items():
        result = _analyze(pivot, scalar, block, events)
        payload[block] = result
        tables.extend(result["table"])
        loos.extend(result["loo"])
        bootstraps.extend(result["bootstrap"])
        pd.DataFrame(result["flips"]).to_csv(
            OUT / f"v27_independent_reweighting_{block}.csv", index=False
        )
    table = pd.DataFrame(tables)
    table.to_csv(OUT / "v27_independent_selection.csv", index=False)
    pd.DataFrame(loos).to_csv(OUT / "v27_independent_loo.csv", index=False)
    pd.DataFrame(bootstraps).to_csv(OUT / "v27_independent_bootstrap.csv", index=False)
    (OUT / "v27_independent_selection.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    for block, result in payload.items():
        print(
            block,
            "winner",
            result["uniform_winner"],
            "rho",
            round(result["rank_normalized"], 3),
            "p",
            round(result["rank_normalized_p"], 3),
            "feasible",
            result["protective_feasible"],
            "never",
            result["protective_never_selectable"],
        )
    print(
        table[table.family == "normalized"][
            ["block", "rule", "candidate", "test_mean", "test_regret_scalar"]
        ].to_string(index=False)
    )
    print(pd.DataFrame(bootstraps).to_string(index=False))


if __name__ == "__main__":
    main()
