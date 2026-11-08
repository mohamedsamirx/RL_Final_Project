"""Tests for the V22 PCIS and V23 reserve-opportunity artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_v22_pcis_summary_has_zero_infeasible_intervals():
    summary = pd.read_csv(ROOT / "reports/v22_pcis/v22_pcis_summary.csv")
    assert len(summary) == 6
    assert int(summary.total_infeasible.sum()) == 0
    for column in ("stress_total", "calm_total", "five_window_mean", "worst_window"):
        assert np.all(np.isfinite(summary[column]))


def test_v23_counterfactual_values_are_finite_and_consistent():
    values = pd.read_csv(ROOT / "reports/v23_reserve_opportunity/v23_counterfactual_values.csv")
    assert len(values) == 147
    reserve_columns = [f"value_R{level}" for level in (0, 2, 4, 6, 8)]
    for column in reserve_columns:
        assert np.all(np.isfinite(values[column]))
    matrix = values[reserve_columns].to_numpy(float)
    assert np.allclose(values.hindsight_value, matrix.max(axis=1), atol=1e-6)
    assert set(values.best_reserve.unique()).issubset({0.0, 2.0, 4.0, 6.0, 8.0})


def test_v23_fold_summary_covers_all_windows():
    folds = pd.read_csv(ROOT / "reports/v23_reserve_opportunity/v23_fold_summary.csv")
    assert set(folds.test_window) == {
        "oct_stress_2026",
        "jun_stress_2025",
        "dec_2025",
        "jul_2025",
        "fresh_nov_2026",
    }
    assert len(folds) == 5
    payload = json.loads(
        (ROOT / "reports/v23_reserve_opportunity/v23_summary.json").read_text()
    )
    assert payload["states"] == 147
    assert payload["horizon_hours"] == 12.0
