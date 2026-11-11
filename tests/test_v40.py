"""V40: certificate-guided structural completion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v40/v40_structural_completion.json"


def _payload() -> dict:
    return json.loads(PAYLOAD.read_text())


def test_completion_excludes_all_blockers():
    payload = _payload()
    assert payload["certificate_slack"] == pytest.approx(18.414742952064728, abs=1e-6)
    assert len(payload["blockers"]) == 9
    assert payload["minimal_completion"] == ["C1_discharge_cap"]
    assert payload["additional_constraints"] == []
    assert payload["joint_minimality"]["target_cap_optimal"] is True
    assert payload["fixed_value_completion"] == ["C1_discharge_cap", "C2_top_cap"]
    assert payload["completed_mean_slack"] == pytest.approx(0.0, abs=1e-9)
    assert payload["completed_candidate_count"] == 5
    assert "target" in payload["completed_candidate_labels"]


def test_target_satisfies_completion_constraints():
    payload = _payload()
    for name in payload["minimal_completion"]:
        assert payload["constraints"][name]["target_feasible"]
    for name in payload["fixed_value_completion"]:
        assert payload["constraints"][name]["target_feasible"]
