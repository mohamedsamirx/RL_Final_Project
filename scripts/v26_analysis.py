"""V26 analysis: quantify the protection-learning substitution curve.

Uses the information sweep and the bid-invariance sweep to estimate:
- the slope of the value-model spread in reserve depth;
- the slope of the learned-vs-hand gap;
- the slope of the identical-bid fraction;
- event-bootstrap confidence intervals for the spread slope.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from v26_common import OUT


def _ols(x: np.ndarray, y: np.ndarray) -> dict:
    design = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    prediction = design @ beta
    residual = y - prediction
    total = y - y.mean()
    r2 = 1.0 - float((residual**2).sum() / max((total**2).sum(), 1e-12))
    return dict(intercept=float(beta[0]), slope=float(beta[1]), r2=r2)


def main() -> None:
    payload = {}
    raw_path = OUT / "v26_information_sweep.csv"
    if raw_path.exists():
        raw = pd.read_csv(raw_path)
        pivot = raw.pivot_table(
            index=["event", "reserve_mwh"], columns="model", values="revenue"
        )
        spread = (pivot.max(axis=1) - pivot.min(axis=1)).reset_index()
        hand_columns = [
            column
            for column in pivot.columns
            if column.startswith("hand")
        ]
        hand_spread = (
            pivot[hand_columns].max(axis=1) - pivot[hand_columns].min(axis=1)
        ).reset_index()
        learned_gap = (
            pivot["learned_mean"] - pivot[hand_columns].mean(axis=1)
        ).reset_index()
        summary = (
            spread.groupby("reserve_mwh")[0].mean()
            if 0 in spread
            else spread.groupby("reserve_mwh").spread.mean()
        )
        # The pivot names the spread column 0 after reset_index.
        spread_column = 0 if 0 in spread.columns else "spread"
        hand_column = 0 if 0 in hand_spread.columns else "spread"
        learned_column = 0 if 0 in learned_gap.columns else "gap"
        fit = _ols(
            summary.index.to_numpy(float), summary.to_numpy(float)
        )
        hand_fit = _ols(
            hand_spread.groupby("reserve_mwh")[hand_column].mean().index.to_numpy(float),
            hand_spread.groupby("reserve_mwh")[hand_column].mean().to_numpy(float),
        )
        gap_fit = _ols(
            learned_gap.groupby("reserve_mwh")[learned_column].mean().index.to_numpy(float),
            learned_gap.groupby("reserve_mwh")[learned_column].mean().to_numpy(float),
        )
        events = spread.event.unique()
        rng = np.random.default_rng(20261108)
        slopes = []
        for _ in range(2000):
            sample = rng.choice(events, size=len(events), replace=True)
            rows = spread[spread.event.isin(sample)]
            means = rows.groupby("reserve_mwh")[spread_column].mean()
            slopes.append(_ols(means.index.to_numpy(float), means.to_numpy(float))["slope"])
        payload["information_sweep"] = dict(
            spread_fit=fit,
            spread_slope_ci=[
                float(np.quantile(slopes, 0.025)),
                float(np.quantile(slopes, 0.975)),
            ],
            hand_spread_fit=hand_fit,
            learned_gap_fit=gap_fit,
        )
    invariance_path = OUT / "v26_bid_invariance_summary.csv"
    if invariance_path.exists():
        frame = pd.read_csv(invariance_path)
        payload["bid_invariance"] = dict(
            identical_fit=_ols(
                frame.reserve_mwh.to_numpy(float),
                frame.identical_fraction.to_numpy(float),
            ),
            binding_fit=_ols(
                frame.reserve_mwh.to_numpy(float),
                frame.binding_fraction.to_numpy(float),
            ),
            table=frame.to_dict("records"),
        )
    for name in ("v26_dual_checks.json", "v26_selection_bound.json", "v26_test_summary.json"):
        path = OUT / name
        if path.exists():
            payload[name.removesuffix(".json")] = json.loads(path.read_text())
    (OUT / "v26_analysis.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload.get("information_sweep", {}), indent=2))
    print(json.dumps(payload.get("bid_invariance", {}), indent=2))


if __name__ == "__main__":
    main()
