"""V28: corrected bounds, ten-event block, normalization, equivalence, DASS."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v28"
V27 = ROOT / "reports/v27"


def test_corrected_theory_withdraws_false_bounds():
    text = (ROOT / "docs/v27_selection_identifiability.md").read_text()
    assert "withdrawn" in text
    assert "pB>(1-p)c" in text or "pB > (1-p)c" in text
    assert "sign-flip" in text
    assert "311" in text
    # The old bounds must not survive as live claims.
    assert "gives 7,857 AUD" not in text
    assert "number is withdrawn" in text


def test_ten_event_selection_and_bootstrap():
    payload = json.loads((OUT / "v28_independent10_selection.json").read_text())
    assert payload["uniform_winner"] == "pool_2"
    assert payload["rank_normalized"] > 0.8
    boot = {row["rule"]: row for row in payload["bootstrap"]}
    assert boot["mean_min"]["selection_counts"]["pool_2"] > 0.5
    loo = pd.read_csv(OUT / "v28_independent10_loo.csv")
    mean_min = loo[loo.rule == "mean_min"]
    assert (mean_min.candidate == "pool_2").sum() == 8


def test_normalization_is_not_neutral():
    frame = pd.read_csv(OUT / "v28_normalization_robustness.csv")
    indep = frame[frame.block == "indep8"].set_index(["normalization", "rule"])
    assert indep.loc[("ratio", "mean_min"), "candidate"] == "pool_2"
    assert indep.loc[("gain_floor", "mean_min"), "candidate"] == "pool_2"
    assert indep.loc[("gain_median", "mean_min"), "candidate"] == "pool_11"
    assert indep.loc[("log_ratio", "mean_min"), "candidate"] == "pool_11"


def test_behavioral_equivalence_is_partial():
    payload = json.loads((OUT / "v28_equivalence.json").read_text())
    assert all(len(group) == 1 for group in payload["groups"]["jan_2026"])
    assert len(payload["groups"]["v27_val_2024_06_calm"]) == 4
    counts = payload["pair_equivalence_counts"]
    assert counts["grid_4_4_4_0"]["grid_4_4_0_0"] == 0
    assert counts["grid_4_4_4_0"]["grid_4_4_4_0"] == 5


def test_dass_does_not_beat_random():
    frame = pd.read_csv(OUT / "v28_dass_summary.csv")
    table = frame.set_index(["design", "size"])
    assert table.loc[("dass", 6), "test_mean"] < table.loc[("random", 6), "test_mean"] + 150
    assert table.loc[("dass", 8), "test_mean"] < table.loc[("random", 8), "test_mean"] + 20
    assert table.loc[("dass", 8), "dass_max"] < 0.07


def test_preregistration_addendum_and_frozen_secondary():
    text = (V27 / "preregistration.md").read_text()
    assert "V28 addendum" in text
    assert "ten_event_gain_median" in text or "ten-event gain-median" in text
    frozen = json.loads((V27 / "v27_frozen_selections.json").read_text())
    names = {item["name"]: item["candidate"] for item in frozen["secondary"]}
    assert names["ten_event_gain_median"] == "pool_11"
