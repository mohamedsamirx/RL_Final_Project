"""V27 selection, identification and predictability artifact tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports/v27"


def test_candidate_returns():
    payload = json.loads((OUT / "v27_candidate_returns.json").read_text())
    assert payload["n_candidates"] == 14
    assert payload["n_runs"] == 238
    assert payload["total_infeasible"] == 0
    pivot = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    assert set(payload["validation_events"]).issubset(pivot.columns)
    assert set(payload["test_events"]).issubset(pivot.columns)
    assert len(pivot) == 14


def test_selection_rules_identify_the_failure():
    payload = json.loads((OUT / "v27_selection_rules.json").read_text())
    table = {row["rule"]: row for row in payload["table"]}
    for rule in ("mean_min", "cvar", "minimax_regret", "paired", "regime_weighted"):
        assert table[rule]["candidate"] == "pool_0"
        assert table[rule]["test_mean"] < 11_500
    assert table["paired_minimax"]["candidate"] == "pool_4"
    assert table["paired_minimax"]["test_mean"] < 10_000
    assert payload["oracle"]["best_fixed_candidate"] in {"pool_2", "pool_3", "pool_4"}
    assert payload["oracle"]["best_fixed_mean"] > 12_500


def test_two_point_identification_instance():
    pivot = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    validation_gap = abs(
        pivot.loc["pool_4", "feb_2025_long"] - pivot.loc["pool_3", "feb_2025_long"]
    )
    test_gap = abs(pivot.loc["pool_4", "jan_2026"] - pivot.loc["pool_3", "jan_2026"])
    assert 200 < validation_gap < 400
    assert test_gap > 40_000
    assert 0.5 * test_gap > 20_000


def test_regime_classifier_fails():
    payload = json.loads((OUT / "v27_regime_predictability.json").read_text())
    assert payload["positives"] == ["jan_2026", "oct_2026_stress"]
    assert payload["loo_accuracy"] <= 0.5
    assert payload["loo_balanced_accuracy"] < 0.5
    assert payload["loo_auc"] < 0.5
    assert payload["policy_mean"] < payload["always_mild_mean"]
    assert payload["always_protective_mean"] > payload["policy_mean"] + 1_500
    assert payload["policy_regret_oracle"] > payload["always_mild_regret_oracle"]


def test_preregistration_and_future_window_status():
    text = (OUT / "preregistration.md").read_text()
    assert "2026-12-01" in text
    assert "paired_minimax" in text
    status = json.loads((OUT / "v27_future_window_status.json").read_text())
    assert status["status"] == "not_yet_available"
    assert all(
        value == 404 or str(value).startswith("error")
        for value in status["checked"].values()
    )
