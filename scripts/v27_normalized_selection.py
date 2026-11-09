"""V27 scale-normalized selection.

The June 2025 high-opportunity event earns ~197k AUD, an order of magnitude
above the other validation events.  Raw-return rules are dominated by it.  This
script normalizes each event by the tuned scalar (fraction of scalar revenue)
before selection, then evaluates the selected ladder on raw test revenue.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v27_regime_selection import CLEAN6, HIGHOPP7, TEST, _mixture_weights
from v27_selection_rules import cvar_lower

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
RULES = [
    "mean_min",
    "cvar",
    "minimax_regret",
    "paired",
    "paired_minimax",
    "mixture_matched",
]


def _score(
    rule: str,
    values: np.ndarray,
    all_values: np.ndarray,
    weights: np.ndarray,
) -> float:
    values = np.asarray(values, dtype=float)
    if rule == "mean_min":
        return float(values.mean() + 0.25 * values.min())
    if rule == "cvar":
        return float(values.mean() + 0.5 * cvar_lower(values, 0.5))
    if rule == "minimax_regret":
        regret = all_values.max(axis=0) - values
        return float(-regret.mean())
    if rule == "max_regret":
        regret = all_values.max(axis=0) - values
        return float(-regret.max())
    if rule == "paired":
        diff = values - 1.0
        return float(diff.mean() + 0.5 * cvar_lower(diff, 0.5))
    if rule == "paired_minimax":
        return float((values - 1.0).min())
    if rule == "mixture_matched":
        weight = np.asarray(weights, dtype=float)
        weight = weight / weight.sum()
        return float(np.dot(weight, values) + 0.5 * cvar_lower(values, 0.5))
    raise ValueError(rule)


def _analyze(pivot, scalar, validation, name):
    v_all = pivot[validation].to_numpy(float)
    t_all = pivot[TEST].to_numpy(float)
    scalar_v = scalar.loc[validation].to_numpy(float)
    scalar_t = scalar.loc[TEST].to_numpy(float)
    norm_v = v_all / scalar_v[None, :]
    norm_t = t_all / scalar_t[None, :]
    mixture = _mixture_weights(validation, TEST)
    rows = []
    for rule in RULES:
        scores = np.array(
            [
                _score(rule, norm_v[index], norm_v, mixture)
                for index in range(len(pivot))
            ]
        )
        best = int(np.argmax(scores))
        candidate = str(pivot.index[best])
        raw = t_all[best]
        rows.append(
            dict(
                block=name,
                rule=rule,
                candidate=candidate,
                test_mean=float(raw.mean()),
                test_regret_oracle=float((t_all.max(axis=0) - raw).mean()),
                test_regret_scalar=float((scalar_t - raw).mean()),
                normalized_test_mean=float(norm_t[best].mean()),
            )
        )
    return rows


def main() -> None:
    pivot = pd.read_csv(OUT / "v27_regime_pivot.csv", index_col=0)
    validation_scalar = pd.read_csv(OUT / "v27_regime_scalar.csv").set_index(
        "event"
    ).revenue
    test_scalar = pd.read_csv(OUT / "v27_scalar_returns.csv").set_index(
        "event"
    ).revenue
    scalar = pd.concat([validation_scalar, test_scalar.loc[TEST]])
    rows = []
    for name, validation in (("clean6", CLEAN6), ("highopp7", HIGHOPP7)):
        rows.extend(_analyze(pivot, scalar, validation, name))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "v27_normalized_selection.csv", index=False)
    (OUT / "v27_normalized_selection.json").write_text(
        json.dumps(dict(table=table.to_dict("records")), indent=2) + "\n"
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
