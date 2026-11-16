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


def test_status_is_pending_and_nothing_was_evaluated() -> None:
    status = json.loads(STATUS.read_text())
    assert status["status"] == "pending"
    assert status["evaluated"] is False
    assert status["window_complete"] is False
    assert status["window"] == ["2026-12-01", "2026-12-07"]
    assert len(status["availability"]) == 16
    assert all(value == 404 for value in status["availability"].values())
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
