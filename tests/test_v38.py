"""V38: reduced full-model certificate with charging and CVaR."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v38/v38_full_model_certificate.json"


def _payload() -> dict:
    return json.loads(PAYLOAD.read_text())


def test_cap_target_is_cap_optimal_in_full_model():
    payload = _payload()
    assert payload["cap_target"] == pytest.approx([0.57, 0.0, 4.43, 0.0, 0.0, 0.0], abs=1e-9)
    assert payload["cap_solutions"][0]["objective"] == pytest.approx(
        2789.688888888888, abs=1e-6
    )
    assert payload["unshielded_solutions"][0]["q_d"] == pytest.approx(
        [5.0, 0.0, 0.0], abs=1e-9
    )
    assert payload["unshielded_solutions"][0]["objective"] == pytest.approx(
        2893.055555555555, abs=1e-6
    )


def test_full_model_is_not_representable():
    payload = _payload()
    assert payload["full_candidate_set"]["min_max_slack"] > 1000.0
    assert payload["minimal_zero_mid"]["min_max_slack"] > 700.0
    assert payload["minimal_zero_mid_single_state"]["min_max_slack"] > 700.0
    assert payload["mean_full_candidate_set"]["min_max_slack"] > 1000.0
    assert payload["mean_minimal_zero_mid"]["min_max_slack"] > 900.0


def test_v37_top_mid_pair_is_representable_but_zero_mid_is_not():
    payload = _payload()
    assert abs(payload["top_mid_pair"]["min_max_slack"]) < 1e-6
    assert payload["minimal_zero_mid"]["min_max_slack"] > 700.0
    assert len(payload["candidate_labels"]) == 17
    assert "d000c000" in payload["candidate_labels"]
    assert "d050c000" in payload["candidate_labels"]
