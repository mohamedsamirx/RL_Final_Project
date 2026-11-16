"""V48: frozen prospective December 2026 addendum and pending status."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

REPORTS = ROOT / "reports/v48"
PREREG = REPORTS / "v48_preregistration.json"
STATUS = REPORTS / "v48_prospective_status.json"
EVAL = ROOT / "scripts/v48_prospective_eval.py"


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _prereg() -> dict:
    return json.loads(PREREG.read_text())


def test_protocol_hash_is_exact() -> None:
    payload = _prereg()
    digest = hashlib.sha256(
        _canonical(payload["protocol"]).encode("utf-8")
    ).hexdigest()
    assert digest == payload["protocol_sha256"]
    assert payload["status"] == "frozen"
    assert payload["freeze_before_window"] is True


def test_evaluation_code_hash_is_frozen() -> None:
    payload = _prereg()
    assert hashlib.sha256(EVAL.read_bytes()).hexdigest() == payload["protocol"][
        "analysis_code"
    ]["sha256"]


def test_amendment_preserves_original_and_pins_dependencies() -> None:
    original = _prereg()
    amendment = json.loads((REPORTS / "v48_amendment_01.json").read_text())
    body = dict(amendment)
    amendment_hash = body.pop("amendment_sha256")
    assert hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest() == (
        amendment_hash
    )
    assert amendment["amends_protocol_sha256"] == original["protocol_sha256"]
    assert amendment["original_code_sha256"] == original["protocol"][
        "analysis_code"
    ]["sha256"]
    effective = amendment["effective_protocol"]
    assert hashlib.sha256(
        _canonical(effective).encode("utf-8")
    ).hexdigest() == amendment["effective_protocol_sha256"]
    assert amendment["boundary_delta_mwh"] == pytest.approx(
        0.43920675745948756, abs=1e-12
    )
    assert "lower bound > 0" in effective["decision_rules"]["support"]
    v2 = ROOT / "scripts/v48_prospective_eval_v2.py"
    assert hashlib.sha256(v2.read_bytes()).hexdigest() == amendment[
        "effective_code_sha256"
    ]
    for relative, digest in amendment["dependency_sha256"].items():
        path = ROOT / relative
        assert path.exists(), relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, relative


def test_effective_decision_rule_rejects_zero_interval() -> None:
    from v48_prospective_eval_v2 import classify_decision

    primary = dict(mean=3.0 / 7.0, positive_days=5, bootstrap_ci95=[-0.429, 1.0])
    versus_const = dict(
        mean=3.0 / 7.0, positive_days=5, bootstrap_ci95=[-0.429, 1.0]
    )
    assert classify_decision(primary, versus_const) == "inconclusive"

    primary_ok = dict(mean=0.5, positive_days=5, bootstrap_ci95=[0.1, 1.0])
    versus_ok = dict(mean=0.4, positive_days=5, bootstrap_ci95=[0.05, 0.9])
    assert classify_decision(primary_ok, versus_ok) == "support"


def test_effective_status_is_pending_and_uses_corrected_delta() -> None:
    path = REPORTS / "v48_prospective_status_v2.json"
    status = json.loads(path.read_text())
    assert status["status"] == "pending"
    assert status["amendment_id"] == "V48-A1"
    assert status["evaluated"] is False
    assert status["window_complete"] is False
    assert status["delta_mwh"] == pytest.approx(0.43920675745948756, abs=1e-12)
    assert not (REPORTS / "v48_prospective_results_v2.json").exists()


def test_window_is_the_frozen_full_week() -> None:
    window = _prereg()["protocol"]["window"]
    assert window["timezone"] == "Etc/GMT-10"
    assert window["warmup_start"] == "2026-11-30"
    assert window["start"] == "2026-12-01"
    assert window["end"] == "2026-12-07"
    assert window["evaluation_intervals"] == 2016
    assert window["warmup_intervals"] == 288
    assert window["total_intervals"] == 2304
    assert window["full_week_required"] is True


def test_policies_are_frozen() -> None:
    policies = _prereg()["protocol"]["policies"]
    assert policies["scalar_r16"]["reserve_mwh"] == 16.0
    assert policies["const_15.80"]["reserve_mwh"] == 15.80
    assert policies["v46_rule"]["reserve_rule"] == "clip(16 - 4*max(0, E - 16), 0, 20)"
    assert policies["v46_rule"]["reserve_price_threshold"] == 5000.0
    assert policies["v46_rule"]["base_value"] == 110.0
    assert policies["v46_rule"]["scarcity_value"] == 40.0


def test_status_schema_and_current_pending_state() -> None:
    status = json.loads(STATUS.read_text())
    assert status["status"] in {"pending", "evaluated"}
    assert isinstance(status["evaluated"], bool)
    assert isinstance(status["window_complete"], bool)
    assert status["window"] == ["2026-12-01", "2026-12-07"]
    assert isinstance(status["availability"], dict)
    assert len(status["availability"]) == 16
    assert all(
        isinstance(value, int) or isinstance(value, str)
        for value in status["availability"].values()
    )
    if status["status"] == "pending":
        assert status["evaluated"] is False
        assert status["window_complete"] is False
        assert not (REPORTS / "v48_prospective_results.json").exists()
        assert "Partial December 1-2" in status["conclusion"]


def test_no_shortening_or_2025_substitution() -> None:
    protocol = _prereg()["protocol"]
    policy = protocol["partial_data_policy"]
    assert policy["primary_requires_complete_window"] is True
    assert policy["partial_evaluation"] == "not produced by the primary runner"
    assert policy["label_if_ever_reported"] == "interim_exploratory"
    assert policy["shortening_allowed"] is False
    assert protocol["data"]["historical_2025_december_folders_not_used"] == [
        "data/expanded/december_confirmatory",
        "data/expanded/december_stress",
    ]


def test_decision_rule_is_predeclared() -> None:
    rules = _prereg()["protocol"]["decision_rules"]
    assert "5 of 7 positive days" in rules["support"]
    assert "negative" in rules["contradiction"]
    assert rules["inconclusive"].startswith("All other outcomes")


def test_sign_flip_is_exact_for_seven_days() -> None:
    from v48_prospective_eval import sign_flip

    all_positive = sign_flip(np.ones(7))
    assert all_positive["patterns"] == 128
    assert all_positive["observed_mean"] == pytest.approx(1.0)
    # Two-sided: both the all-positive and all-negative sign patterns are as
    # extreme as the observed all-positive mean; one-sided counts only the
    # all-positive pattern.
    assert all_positive["two_sided_p"] == pytest.approx(2.0 / 128.0)
    assert all_positive["one_sided_positive_p"] == pytest.approx(1.0 / 128.0)

    symmetric = sign_flip(np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0]))
    assert symmetric["patterns"] == 128
    assert symmetric["two_sided_p"] == pytest.approx(1.0)
