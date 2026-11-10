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


def test_three_band_search_finds_a_counterexample():
    payload = json.loads((OUT / "v31_search_general.json").read_text())
    assert payload["trials"] == 67
    assert payload["infeasible"] == 1
    assert payload["first_counterexample"] is not None


def test_vertex_search_finds_a_counterexample():
    payload = json.loads((OUT / "v31_vertex_search.json").read_text())
    assert payload["tested"] == 3
    assert payload["infeasible"] == 1
    assert payload["first_counterexample"] is not None


def test_v30_representation_claim_is_withdrawn():
    text = (ROOT / "docs/v30_advantage_equivalence.md").read_text()
    assert "withdrawn" in text
    assert "M_{sb}" in text or "clearing mask" in text
    assert "inverse" in text.lower()


def test_concavity_feasibility_check():
    from scripts.v31_representability import concavity_feasible

    assert concavity_feasible([0.0, 10.0], [2.0, 1.0])
    assert not concavity_feasible([0.0, 10.0], [1.0, 2.0])


def test_minimal_certificate():
    payload = json.loads((OUT / "v31_minimal_certificate.json").read_text())
    cert = payload["certificate"]
    assert cert["state1_requires_g_high_at_least"] > 600
    assert cert["state2_requires_g_low_at_most"] < 0
    assert cert["concavity_requires_g_low_at_least_g_high"]
