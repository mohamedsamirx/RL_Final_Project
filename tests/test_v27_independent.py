"""V27 independent-block and frozen-protocol tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports/v27"


def test_independent_events_are_registered_and_sized():
    from v25_common import EVENTS

    names = [
        "v27_val_2024_01_long_moderate",
        "v27_val_2024_05_long_highopp",
        "v27_val_2024_06_calm",
        "v27_val_2024_09_single15k",
        "v27_val_2024_11_long",
        "v27_val_2024_12_short",
        "v27_val_2025_03_cluster",
        "v27_val_2025_05_long",
    ]
    for name in names:
        assert name in EVENTS
        quality = json.loads(
            (ROOT / "data/expanded/v27_events" / name / "quality.json").read_text()
        )
        assert quality["rows"] == 2304
        assert quality["eval_rows"] == 2016


def test_independent_selection_picks_the_best_fixed_ladder():
    payload = json.loads((OUT / "v27_independent_selection.json").read_text())
    block = payload["indep8"]
    assert block["rank_normalized"] > 0.5
    assert block["rank_normalized_p"] < 0.05
    table = pd.DataFrame(block["table"])
    normalized = table[table.family == "normalized"].set_index("rule")
    for rule in ("mean_min", "cvar", "minimax_regret", "paired", "mixture_matched"):
        assert normalized.loc[rule, "candidate"] == "pool_2"
        assert normalized.loc[rule, "test_mean"] > 13_000
    assert normalized.loc["paired_minimax", "candidate"] == "pool_11"
    assert normalized.loc["max_regret", "candidate"] == "pool_4"


def test_calm_week_is_the_stabilizer():
    payload = json.loads((OUT / "v27_independent_selection.json").read_text())
    with_calm = pd.DataFrame(payload["indep8"]["table"])
    without = pd.DataFrame(payload["indep7_nocalm"]["table"])
    w = with_calm[
        (with_calm.family == "normalized") & (with_calm.rule == "mean_min")
    ].iloc[0]
    o = without[
        (without.family == "normalized") & (without.rule == "mean_min")
    ].iloc[0]
    assert w.candidate == "pool_2"
    assert o.candidate == "pool_11"
    assert w.test_mean > o.test_mean


def test_long_moderate_event_is_a_null_separator():
    pivot = pd.read_csv(OUT / "v27_independent_pivot.csv", index_col=0)
    column = pivot["v27_val_2024_01_long_moderate"]
    for candidate in ("pool_0", "pool_2", "pool_3", "pool_9"):
        assert abs(float(column[candidate]) - float(column["pool_0"])) < 1e-6
    assert float(column["pool_12"]) < float(column["pool_0"]) - 500
    scalar = pd.read_csv(OUT / "v27_independent_scalar.csv").set_index("event").revenue
    assert float(column["pool_0"]) > float(scalar["v27_val_2024_01_long_moderate"])


def test_frozen_protocols_disagree_and_are_pinned():
    frozen = json.loads((OUT / "v27_frozen_selections.json").read_text())
    assert frozen["primary"]["candidate"] == "pool_2"
    assert frozen["primary"]["ladder"] == [[350.0, 4.0], [1500.0, 4.0], [5000.0, 4.0], [15000.0, 0.0]]
    names = {item["name"]: item["candidate"] for item in frozen["secondary"]}
    assert names["clean6_normalized_paired_minimax"] == "pool_3"
    assert names["three_event_mean_min"] == "pool_0"
    assert names["three_event_paired_minimax"] == "pool_4"
    assert names["grid210_normalized_mean_min"] == "grid_6_6_6_2"


def test_broad_grid_selects_a_near_tie_not_4_4_4_0():
    grid = json.loads((OUT / "v27_grid_selection.json").read_text())
    assert grid["selected"]["candidate"] == "grid_6_6_6_2"
    top = pd.DataFrame(grid["top20"])
    four = top[top.candidate == "grid_4_4_4_0"].iloc[0]
    assert grid["selected"]["score"] - four.score < 0.02
    assert 12_500 < grid["test"]["mean"] < 13_200
    assert grid["test"]["mean"] < 13_194


def test_grid_top10_validation_antiranks_test():
    payload = json.loads((OUT / "v27_grid_top_test.json").read_text())
    assert payload["spearman"] < -0.5
    assert payload["test_spread"] > 200
    assert payload["best_test"]["candidate"] == "grid_6_6_0_0"
    assert payload["worst_test"]["candidate"] == "grid_6_6_6_2"


def test_preregistration_names_the_independent_primary():
    text = (OUT / "preregistration.md").read_text()
    assert "Frozen primary protocol" in text
    assert "4/4/4/0" in text
    assert "The protocols **disagree**" in text
