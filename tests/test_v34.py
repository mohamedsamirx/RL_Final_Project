"""V34: fixed-ladder search and exact separation theorem."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v34"


def test_four_band_fixed_ladder_has_no_gap():
    payload = json.loads((OUT / "v34_fixed_ladder_search.json").read_text())
    assert payload["tested"] == 419
    assert payload["shielded"] == 419
    assert payload["gaps"] == 0
    assert payload["first_gap"] is None


def test_theory_note_states_theorem_and_conjecture():
    text = (ROOT / "docs/v34_shield_representability.md").read_text()
    assert "For every real" in text or "for every real" in text
    assert "250" in text and "150" in text
    assert "Conjecture" in text
    assert "166.67" in text


def test_three_band_quantitative_gap():
    payload = json.loads((ROOT / "reports/v33/v33_quantitative_gap.json").read_text())
    assert abs(payload["best_max_objective_regret"] - 166.66666666666666) < 1e-6
