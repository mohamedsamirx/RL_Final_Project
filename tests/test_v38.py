"""V38: corrected reduced full-model certificate with charging and degradation."""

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


def test_mean_objective_certificate_is_valid():
    payload = _payload()
    status = payload["certificate_status"]
    assert status["mean_objective"]["target_aligned"] is True
    assert payload["mean_cap_solutions"][0]["q_d"] == pytest.approx(
        [0.57, 0.0, 4.43], abs=1e-9
    )
    assert status["mean_objective"]["status"] == "certified"
    assert status["mean_objective"]["slack_monotone"] == pytest.approx(
        18.414742952064728, abs=1e-6
    )
    assert status["mean_objective"]["slack_unrestricted"] == pytest.approx(
        10.538685517918278, abs=1e-6
    )
    assert status["mean_objective"]["pair_slack_unrestricted"] == pytest.approx(
        0.0, abs=1e-9
    )
    assert payload["mean_full_candidate_set"]["min_max_slack"] > 15.0
    assert payload["mean_minimal_zero_mid"]["min_max_slack"] == pytest.approx(0.0, abs=1e-9)
    assert payload["minimal_mean_pair"]["slack"] == pytest.approx(18.41474295206485, abs=1e-6)
    assert payload["minimal_mean_pair"]["labels"] == ["d005c005", "d050c000"]
    dual = payload["minimal_mean_pair"]["dual"]
    opt_rows = [row for row in dual if row["row"][0] == "opt"]
    assert len(opt_rows) == 2
    assert abs(sum(-row["marginal"] for row in opt_rows) - 1.0) < 1e-6


def test_audit_v1000e_witness_reproduces():
    payload = _payload()
    witness = payload["v1000e_witness"]
    for energy in ("4.0", "8.0"):
        rows = witness[energy]
        assert rows["target"]["mean_cvar"] > rows["zero"]["mean_cvar"]
        assert rows["target"]["mean_cvar"] > rows["mid"]["mean_cvar"]
        assert rows["top"]["mean_cvar"] > rows["target"]["mean_cvar"]
    assert witness["4.0"]["target"]["mean_cvar"] == pytest.approx(
        8585.156725146198, abs=1e-6
    )
    assert witness["4.0"]["zero"]["mean_cvar"] == pytest.approx(6000.0, abs=1e-6)
    assert witness["4.0"]["mid"]["mean_cvar"] == pytest.approx(
        8434.831871345028, abs=1e-6
    )


def test_cvar_impossibility_is_not_claimed():
    payload = _payload()
    status = payload["certificate_status"]
    assert status["cvar"]["status"] == "open"
    assert status["minimal_zero_mid"]["status"] == "feasible"
    assert payload["minimal_zero_mid"]["min_max_slack"] == pytest.approx(0.0, abs=1e-9)
    assert payload["top_mid_pair"]["min_max_slack"] > 2.0
    assert len(payload["candidate_labels"]) == 17
