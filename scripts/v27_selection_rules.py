"""V27 selection-rule comparison on the frozen candidate returns.

Rules: mean+0.25*min, CVaR-of-return, minimax regret, paired-difference vs the
tuned scalar, paired minimax, and a regime-weighted CVaR rule.  Evaluation:
frozen 14-window test panel, event bootstrap over validation events, and
leave-one-validation-event-out.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import EVENT_REGIME, load_event
from v26_common import SHIELD, TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"

RULES = [
    "mean_min",
    "cvar",
    "minimax_regret",
    "paired",
    "paired_minimax",
    "regime_weighted",
]


def cvar_lower(values, alpha: float) -> float:
    array = np.sort(np.asarray(values, dtype=float))
    count = max(1, int(np.ceil(alpha * len(array))))
    return float(array[:count].mean())


def rule_score(
    rule: str,
    values: np.ndarray,
    all_values: np.ndarray,
    scalar_values: np.ndarray,
    weights: np.ndarray,
) -> float:
    values = np.asarray(values, dtype=float)
    if rule == "mean_min":
        return float(values.mean() + 0.25 * values.min())
    if rule == "cvar":
        return float(values.mean() + 0.5 * cvar_lower(values, 0.5))
    if rule == "minimax_regret":
        regret = all_values.max(axis=0) - values
        return float(-regret.max())
    if rule == "paired":
        diff = values - scalar_values
        return float(diff.mean() + 0.5 * cvar_lower(diff, 0.5))
    if rule == "paired_minimax":
        return float((values - scalar_values).min())
    if rule == "regime_weighted":
        weight = np.asarray(weights, dtype=float)
        weight = weight / weight.sum()
        return float(np.dot(weight, values) + 0.5 * cvar_lower(values, 0.5))
    raise ValueError(f"unknown rule: {rule}")


def _features(event: str) -> dict:
    frame, start, steps, _, _ = load_event(event)
    price = frame.RRP.iloc[start : start + steps].to_numpy(float)
    qualifying = price >= 5000.0
    longest = 0
    run = 0
    for value in qualifying:
        run = run + 1 if value else 0
        longest = max(longest, run)
    return dict(
        n5k=int(qualifying.sum()),
        n15k=int((price >= 15000.0).sum()),
        max=float(price.max()),
        longest_run=int(longest),
        mean=float(price.mean()),
    )


def main() -> None:
    pivot = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    pool = json.loads((OUT / "v27_candidate_returns.json").read_text())["pool"]
    ladder = {item["candidate"]: item["ladder"] for item in pool}
    scalar = pd.read_csv(OUT / "v27_scalar_returns.csv").set_index("event").revenue
    validation = list(SHIELD)
    test = list(TEST)
    v_all = pivot[validation].to_numpy(float)
    t_all = pivot[test].to_numpy(float)
    scalar_v = scalar.loc[validation].to_numpy(float)
    scalar_t = scalar.loc[test].to_numpy(float)
    oracle_t = t_all.max(axis=0)
    best_fixed_index = int(np.argmax(t_all.mean(axis=1)))
    features = {event: _features(event) for event in validation}
    weights = np.array(
        [
            1.0
            + 0.2 * features[event]["n5k"]
            + features[event]["n15k"]
            + 0.5 * features[event]["longest_run"]
            for event in validation
        ]
    )

    rows = []
    selections = {}
    for rule in RULES:
        scores = np.array(
            [
                rule_score(rule, v_all[index], v_all, scalar_v, weights)
                for index in range(len(pivot))
            ]
        )
        best = int(np.argmax(scores))
        candidate = str(pivot.index[best])
        selections[rule] = candidate
        test_values = t_all[best]
        rows.append(
            dict(
                rule=rule,
                candidate=candidate,
                ladder=json.dumps(ladder[candidate]),
                validation_score=float(scores[best]),
                test_mean=float(test_values.mean()),
                test_min=float(test_values.min()),
                test_stress=float(
                    test_values[
                        [EVENT_REGIME[event] == "stress" for event in test]
                    ].sum()
                ),
                test_calm=float(
                    test_values[
                        [EVENT_REGIME[event] == "calm" for event in test]
                    ].sum()
                ),
                test_regret_oracle=float((oracle_t - test_values).mean()),
                test_regret_scalar=float((scalar_t - test_values).mean()),
            )
        )
    table = pd.DataFrame(rows).sort_values("test_mean", ascending=False)
    table.to_csv(OUT / "v27_selection_rules.csv", index=False)

    oracle_payload = dict(
        test_events=test,
        oracle_mean=float(oracle_t.mean()),
        scalar_mean=float(scalar_t.mean()),
        best_fixed_candidate=str(pivot.index[best_fixed_index]),
        best_fixed_ladder=ladder[str(pivot.index[best_fixed_index])],
        best_fixed_mean=float(t_all[best_fixed_index].mean()),
        best_fixed_regret_oracle=float(
            (oracle_t - t_all[best_fixed_index]).mean()
        ),
        oracle_values=oracle_t.tolist(),
        scalar_values=scalar_t.tolist(),
        validation_features=features,
        regime_weights=dict(zip(validation, weights.tolist())),
        per_event={
            event: {
                "oracle": float(oracle_t[index]),
                "scalar": float(scalar_t[index]),
            }
            for index, event in enumerate(test)
        },
    )
    (OUT / "v27_oracle.json").write_text(json.dumps(oracle_payload, indent=2) + "\n")

    rng = np.random.default_rng(20261109)
    bootstrap_rows = []
    for rule in RULES:
        selected = []
        means = []
        regrets = []
        for _ in range(2000):
            indices = rng.integers(0, len(validation), size=len(validation))
            v_sample = v_all[:, indices]
            scalar_sample = scalar_v[indices]
            weight_sample = weights[indices]
            scores = np.array(
                [
                    rule_score(
                        rule, v_sample[index], v_sample, scalar_sample, weight_sample
                    )
                    for index in range(len(pivot))
                ]
            )
            best = int(np.argmax(scores))
            selected.append(str(pivot.index[best]))
            means.append(float(t_all[best].mean()))
            regrets.append(float((oracle_t - t_all[best]).mean()))
        counts = pd.Series(selected).value_counts(normalize=True)
        bootstrap_rows.append(
            dict(
                rule=rule,
                selection_entropy=float(
                    -sum(p * np.log(p) for p in counts if p > 0)
                ),
                top_selection=str(counts.index[0]),
                top_probability=float(counts.iloc[0]),
                test_mean_p05=float(np.quantile(means, 0.05)),
                test_mean_p50=float(np.quantile(means, 0.50)),
                test_mean_p95=float(np.quantile(means, 0.95)),
                test_regret_p05=float(np.quantile(regrets, 0.05)),
                test_regret_p50=float(np.quantile(regrets, 0.50)),
                test_regret_p95=float(np.quantile(regrets, 0.95)),
                selection_counts=counts.to_dict(),
            )
        )
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(OUT / "v27_selection_bootstrap.csv", index=False)

    loo_rows = []
    for rule in RULES:
        for heldout in validation:
            keep = [index for index, event in enumerate(validation) if event != heldout]
            v_sample = v_all[:, keep]
            scalar_sample = scalar_v[keep]
            weight_sample = weights[keep]
            scores = np.array(
                [
                    rule_score(
                        rule, v_sample[index], v_sample, scalar_sample, weight_sample
                    )
                    for index in range(len(pivot))
                ]
            )
            best = int(np.argmax(scores))
            test_values = t_all[best]
            loo_rows.append(
                dict(
                    rule=rule,
                    heldout=heldout,
                    candidate=str(pivot.index[best]),
                    test_mean=float(test_values.mean()),
                    test_regret_oracle=float((oracle_t - test_values).mean()),
                    test_regret_scalar=float((scalar_t - test_values).mean()),
                )
            )
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(OUT / "v27_selection_loo.csv", index=False)

    payload = dict(
        rules=RULES,
        validation_events=validation,
        test_events=test,
        selections=selections,
        table=table.to_dict("records"),
        oracle=oracle_payload,
        bootstrap=bootstrap.to_dict("records"),
        loo=loo.to_dict("records"),
    )
    (OUT / "v27_selection_rules.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(table.to_string(index=False))
    print(
        bootstrap[
            ["rule", "top_selection", "top_probability", "test_mean_p50", "test_regret_p50"]
        ].to_string(index=False)
    )
    print(loo.to_string(index=False))


if __name__ == "__main__":
    main()
