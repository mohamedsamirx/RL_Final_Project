"""V31: exact representability search and corrected V30 theory."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v31"


def test_two_band_search_has_no_counterexample():
    payload = json.loads((OUT / "v31_search.json").read_text())
    assert payload["trials"] == 5000
    assert payload["infeasible"] == 0
    assert payload["first_counterexample"] is None


def test_three_band_search_has_no_counterexample():
    payload = json.loads((OUT / "v31_search_general.json").read_text())
    assert payload["trials"] == 3262
    assert payload["infeasible"] == 0


def test_vertex_search_has_no_counterexample():
    payload = json.loads((OUT / "v31_vertex_search.json").read_text())
    assert payload["tested"] == 64000
    assert payload["infeasible"] == 0
    assert payload["first_counterexample"] is None


def test_v30_representation_claim_is_withdrawn():
    text = (ROOT / "docs/v30_advantage_equivalence.md").read_text()
    assert "withdrawn" in text
    assert "M_{sb}" in text or "clearing mask" in text
    assert "inverse" in text.lower()


def test_v31_report_counts_sum():
    two = json.loads((OUT / "v31_search.json").read_text())["trials"]
    three = json.loads((OUT / "v31_search_general.json").read_text())["trials"]
    vertex = json.loads((OUT / "v31_vertex_search.json").read_text())["tested"]
    assert two + three + vertex == 72262
