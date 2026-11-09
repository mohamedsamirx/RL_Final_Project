"""V27 regime predictability diagnostic.

Can a causal pre-event classifier identify the events where the protective
6/4/2/0 ladder beats the mild 2/2/1/0 ladder?  Features use only the 24 hours
before the event.  Evaluation is leave-one-event-out on the 14 frozen test
windows (two positives).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from v25_common import load_event
from v26_common import TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"


def _features(event: str) -> dict:
    frame, start, steps, _, _ = load_event(event)
    pre = frame.RRP.iloc[max(0, start - 288) : start].to_numpy(float)
    prev12 = frame.RRP.iloc[max(0, start - 144) : start].to_numpy(float)
    timestamp = pd.Timestamp(frame.timestamp.iloc[start])
    return dict(
        pre_mean=float(pre.mean()),
        pre_max=float(pre.max()),
        pre_std=float(pre.std()),
        prev12_mean=float(prev12.mean()),
        prev12_max=float(prev12.max()),
        month_sin=float(np.sin(2 * np.pi * timestamp.month / 12)),
        month_cos=float(np.cos(2 * np.pi * timestamp.month / 12)),
        dow=float(timestamp.dayofweek),
    )


def main() -> None:
    events = pd.read_csv(OUT.parent / "v26" / "v26_test_events.csv")
    pivot = events.pivot(
        index="event", columns="controller", values="incremental_battery_aud"
    )
    mild = pivot["discrete"].reindex(TEST)
    protective = pivot["continuous"].reindex(TEST)
    features = pd.DataFrame([_features(event) for event in TEST], index=TEST)
    labels = (protective > mild).astype(int)
    X = features.to_numpy(float)
    y = labels.to_numpy(int)

    probabilities = np.zeros(len(y))
    for index in range(len(y)):
        train = np.arange(len(y)) != index
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=20261109
            ),
        )
        model.fit(X[train], y[train])
        probabilities[index] = model.predict_proba(X[index : index + 1])[0, 1]

    predicted = (probabilities >= 0.5).astype(int)
    accuracy = float((predicted == y).mean())
    balanced = float(
        0.5
        * (
            (predicted[y == 1] == 1).mean()
            if (y == 1).any()
            else 0.0
        )
        + 0.5
        * (
            (predicted[y == 0] == 0).mean()
            if (y == 0).any()
            else 0.0
        )
    )
    auc = float(roc_auc_score(y, probabilities)) if len(set(y)) > 1 else float("nan")

    policy_revenue = np.where(
        predicted == 1, protective.to_numpy(float), mild.to_numpy(float)
    )
    oracle_revenue = np.maximum(mild.to_numpy(float), protective.to_numpy(float))
    always_mild = mild.to_numpy(float)
    always_protective = protective.to_numpy(float)

    full_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=20261109
        ),
    )
    full_model.fit(X, y)
    coefficients = dict(
        zip(features.columns.tolist(), full_model[-1].coef_[0].tolist())
    )
    table = pd.DataFrame(
        dict(
            event=TEST,
            mild=mild.to_numpy(float),
            protective=protective.to_numpy(float),
            label=y,
            probability=probabilities,
            predicted=predicted,
            policy=policy_revenue,
        )
    )
    table.to_csv(OUT / "v27_regime_predictability.csv", index=False)
    payload = dict(
        positives=[TEST[index] for index in np.where(y == 1)[0]],
        loo_accuracy=accuracy,
        loo_balanced_accuracy=balanced,
        loo_auc=auc,
        policy_mean=float(policy_revenue.mean()),
        always_mild_mean=float(always_mild.mean()),
        always_protective_mean=float(always_protective.mean()),
        oracle_mean=float(oracle_revenue.mean()),
        policy_regret_oracle=float((oracle_revenue - policy_revenue).mean()),
        always_mild_regret_oracle=float(
            (oracle_revenue - always_mild).mean()
        ),
        always_protective_regret_oracle=float(
            (oracle_revenue - always_protective).mean()
        ),
        coefficients=coefficients,
        table=table.to_dict("records"),
    )
    (OUT / "v27_regime_predictability.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
