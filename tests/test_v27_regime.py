"""V27 regime-diverse selection and normalization tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports/v27"


def test_catalog_and_windows():
    catalog = pd.read_csv(
        ROOT / "data/expanded/v27_events/catalog.csv"
    )
    assert len(catalog) == 148
    assert (catalog.n_15k > 0).sum() == 56
    windows = sorted((ROOT / "data/expanded/v27_events").glob("v27_val_*"))
    assert len(windows) == 12
    for path in windows:
        market = pd.read_csv(path / "market.csv")
        assert len(market) == 2304


def test_three_event_block_has_no_rank_information():
    payload = json.loads((OUT / "v27_rank_information.json").read_text())
    table = {row["statistic"]: row for row in payload["table"]}
    assert abs(table["mean_plus_min"]["spearman"]) < 0.3
    assert table["mean_plus_min"]["spearman_p"] > 0.3


def test_clean_six_restores_feasibility_and_selects_protection():
    payload = json.loads((OUT / "v27_regime_selection.json").read_text())
    clean = payload["clean6"]
    assert clean["uniform_winner"] == "pool_0"
    table = {row["rule"]: row for row in clean["table"]}
    assert table["minimax_regret"]["candidate"] == "pool_3"
    assert table["minimax_regret"]["test_mean"] > 13_000
    assert clean["rank_spearman"] > 0.4
    flips = {row["candidate"]: row for row in clean["flips"]}
    assert flips["pool_3"]["feasible"] is True
    assert flips["pool_3"]["min_linf"] < 0.1


def test_high_opportunity_block_ranks_but_raw_over_protects():
    payload = json.loads((OUT / "v27_regime_selection.json").read_text())
    high = payload["highopp7"]
    assert high["rank_spearman"] > 0.7
    assert high["rank_p"] < 0.01
    assert high["protective_never_selectable"] == []
    table = {row["rule"]: row for row in high["table"]}
    assert table["mean_min"]["candidate"] == "pool_11"
    assert table["mean_min"]["test_mean"] < 13_000


def test_normalized_selection_recovers_6_4_2_0():
    frame = pd.read_csv(OUT / "v27_normalized_selection.csv")
    clean = frame[frame.block == "clean6"].set_index("rule")
    assert clean.loc["paired_minimax", "candidate"] == "pool_3"
    assert clean.loc["paired_minimax", "test_mean"] > 13_000
    high = frame[frame.block == "highopp7"].set_index("rule")
    assert high.loc["mean_min", "candidate"] == "pool_3"
    assert high.loc["mixture_matched", "candidate"] == "pool_3"
    assert high.loc["mean_min", "test_mean"] > 13_000
