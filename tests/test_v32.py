"""V32: two-sided genuine-gap test."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v32"


def test_two_sided_search_finds_no_gap():
    payload = json.loads((OUT / "v32_realizable_search.json").read_text())
    assert payload["tested"] == 22734
    assert payload["shielded_feasible"] == 22734
    assert payload["genuine_gaps"] == 0
    assert payload["first_gap"] is None


def test_bounded_classes_find_no_gap():
    payload = json.loads((OUT / "v32_bounded_gap.json").read_text())
    assert len(payload["results"]) == 4
    for row in payload["results"]:
        assert row["shielded_tested"] == 22734
        assert row["genuine_gaps"] == 0


def test_v31_one_sided_counterexample_is_not_a_shield_gap():
    text = (ROOT / "reports/v31/README.md").read_text()
    assert "not jointly realizable" in text
    assert "withdrawn" in text
    v32 = (OUT / "README.md").read_text()
    assert "not a valid counterexample" in v32


def test_theory_note_has_corrected_derivative():
    text = (ROOT / "docs/v30_advantage_equivalence.md").read_text()
    assert "M_{sb}" in text
    assert "withdrawn" in text
