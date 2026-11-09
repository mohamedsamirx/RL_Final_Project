"""V26 artifact and protocol tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v26_common import (  # noqa: E402
    BASELINE,
    OUT,
    SHIELD,
    TEST,
    TRAIN,
    assert_chronology,
)


def test_v26_split_is_strict_and_disjoint():
    assert_chronology()
    groups = [set(TRAIN), set(BASELINE), set(SHIELD), set(TEST)]
    for index, group in enumerate(groups):
        for other in groups[index + 1 :]:
            assert group.isdisjoint(other)
    assert "feb_2025_long" in SHIELD
    assert "nov_2025_stress" in TEST
    assert "nov_2025" not in TEST


def test_expanded_training_panel():
    quality = json.loads(
        (ROOT / "data/expanded/v26_train_pre_feb_2025/quality.json").read_text()
    )
    assert quality["rows"] == 44064
    assert quality["severe_15k_intervals"] == 44
    assert quality["severe_5k_intervals"] == 89
    assert len(quality["valid_ranges"]) == 5
    assert quality["last"].startswith("2025-02-01")
    assert quality["first"].startswith("2024-09-01")


def test_v26_tuning_selections():
    payload = json.loads((OUT / "v26_tuning.json").read_text())
    assert [float(r) for _, r in payload["discrete"]["ladder"]] == [2.0, 2.0, 1.0, 0.0]
    assert [float(r) for _, r in payload["continuous"]["ladder"]] == [6.0, 4.0, 2.0, 0.0]
    assert [float(r) for _, r in payload["learned_ensemble"]["ladder"]] == [
        2.0,
        2.0,
        1.0,
        0.0,
    ]
    assert len(payload["learned_seeds"]) == 5
    assert len(payload["critic_paths"]) == 10
    assert all(
        "expanded_seed" in path for path in payload["critic_paths"]
    )


def test_information_protection_cap():
    summary = pd.read_csv(OUT / "v26_information_sweep_summary.csv")
    shallow = summary.loc[summary.reserve_mwh == 0.0, "spread"].iloc[0]
    deep = summary.loc[summary.reserve_mwh == 20.0, "spread"].iloc[0]
    assert shallow > 10_000
    assert deep < 500
    analysis = json.loads((OUT / "v26_analysis.json").read_text())
    slope = analysis["information_sweep"]["spread_fit"]["slope"]
    low, high = analysis["information_sweep"]["spread_slope_ci"]
    assert slope < 0
    assert high < 0
    assert low <= slope <= high


def test_bid_invariance_deep_shield():
    summary = pd.read_csv(OUT / "v26_bid_invariance_summary.csv").set_index(
        "reserve_mwh"
    )
    assert summary.loc[20.0, "binding_fraction"] == pytest.approx(1.0)
    assert summary.loc[20.0, "mean_band_distance"] == pytest.approx(0.0)
    assert summary.loc[20.0, "positive_dual_fraction"] == pytest.approx(1.0)


def test_dual_checks():
    summary = json.loads((OUT / "v26_dual_checks.json").read_text())
    assert summary["cases"] >= 700
    assert summary["identified_cases"] >= 400
    assert summary["kink_cases"] == 0
    assert summary["mean_relative_error"] < 1e-9
    assert summary["max_relative_error"] < 1e-9


def test_selection_bound_is_honest():
    payload = json.loads((OUT / "v26_selection_bound.json").read_text())
    table = {row["setting"]: row for row in payload["table"]}
    assert table["V26 three-event shield block"]["two_epsilon_aud"] > 40_000
    assert payload["required_events"]["full_range_B20000_K24"] > 2_000


def test_v26_test_panel():
    events = pd.read_csv(OUT / "v26_test_events.csv")
    daily = pd.read_csv(OUT / "v26_test_daily.csv")
    assert events.controller.nunique() == 22
    assert len(events) == 22 * 14
    assert len(daily) == 22 * 96
    assert int(events.infeasible_intervals.sum()) == 0
    summary = json.loads((OUT / "v26_test_summary.json").read_text())
    assert summary["tests"]["event_dual_rows"] > 150_000
    assert summary["tests"]["loo_included"] is True
    assert summary["seed_test_summary"]["n_seeds"] == 5


def test_v26_factorial_artifact():
    path = OUT / "v26_factorial.csv"
    if not path.exists():
        pytest.skip("factorial not yet generated")
    frame = pd.read_csv(path)
    assert len(frame) >= 5
    assert set(frame.tag) >= {"mean", "expanded", "pinball", "tail"}
    payload = json.loads((OUT / "v26_factorial.json").read_text())
    for item in payload["selected"].values():
        reserves = [float(reserve) for _, reserve in item["ladder"]]
        assert all(
            reserves[index] >= reserves[index + 1] - 1e-9
            for index in range(len(reserves) - 1)
        )
