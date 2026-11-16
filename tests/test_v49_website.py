"""Artifact checks for the V49 interactive website.

The browser consumes a precomputed JSON file.  These tests verify that the
export is internally consistent with the simulator accounting and that the
page exposes the interactive controls the JavaScript expects.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "website/v49_data.json"
INDEX = ROOT / "website/index.html"
CSS = ROOT / "website/v49.css"
JS = ROOT / "website/v49.js"


def _data() -> dict:
    return json.loads(DATA.read_text())


def test_website_data_exists_and_has_three_events() -> None:
    data = _data()
    assert data["schema"] == 1
    assert len(data["events"]) == 3
    assert set(data["events"]) == {
        "2024_02_cluster", "2024_11_long", "2025_04_short",
    }
    for event in data["events"].values():
        assert event["steps"] == 2016
        assert len(event["prices"]) == 2016
        assert len(event["times"]) == 2016
        assert set(event["policies"]) == {"scalar", "constant", "rule"}
        for policy in event["policies"].values():
            assert len(policy["trace"]["energy"]) == 2016
            assert len(policy["trace"]["cumulative"]) == 2016


def test_replay_accounting_matches_summary() -> None:
    data = _data()
    for event in data["events"].values():
        terminal = event["terminal_mark_aud"]
        for policy in event["policies"].values():
            trace = policy["trace"]
            summary = policy["summary"]
            expected = sum(trace["reward"]) + terminal * (
                summary["final_energy_mwh"] - data["battery"]["initial_mwh"]
            )
            assert summary["net_val_aud"] == pytest.approx(expected, abs=2e-3)
            assert trace["cumulative"][-1] == pytest.approx(
                sum(trace["reward"]), abs=2e-3
            )
            assert all(0.0 <= e <= 20.0 + 1e-9 for e in trace["energy"])
            assert all(0.0 <= d <= 5.0 + 1e-9 for d in trace["discharge"])


def test_counterfactual_offsets_and_signs() -> None:
    data = _data()
    event = data["events"]["2024_02_cluster"]
    assert len(data["counterfactuals"]) == 2
    for key, expected_sign in (("t443", -1), ("t516", 1)):
        cf = data["counterfactuals"][key]
        assert cf["reference"]["horizon"] == 288
        assert cf["intervention"]["horizon"] == 288
        assert cf["event_index"] == cf["t"] - event["start_index"]
        assert event["prices"][cf["event_index"]] == pytest.approx(
            cf["price0"], abs=1e-6
        )
        assert cf["advantage_aud"] * expected_sign > 0
        assert cf["shadow_aud_mwh"] > 0
        assert cf["cleared_delta_mw"] > 0


def test_page_exposes_the_interactive_surfaces() -> None:
    html = INDEX.read_text()
    for element_id in (
        "soc", "slope", "boundaryChart", "eventSelect", "daySelect",
        "timeSlider", "priceChart", "energyChart", "diffChart",
        "forkCard", "cfSlider", "cfEnergyChart", "cfDiffChart",
    ):
        assert f'id="{element_id}"' in html
    assert "v49.css" in html
    assert "v49.js" in html
    assert "v49_data.json" in JS.read_text()


def test_style_avoids_generic_default_fonts() -> None:
    css = CSS.read_text()
    assert "Inter" not in css
    assert "Roboto" not in css
    assert "Open Sans" not in css
    assert "background: var(--paper)" in css
