"""V39: certificate-guided cap selection and single15k exception."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / "reports/v39/v39_certificate_guided_cap.json"
EXC = ROOT / "reports/v39/v39_single15k_exception.json"
DEC = ROOT / "reports/v27/v27_future_window_status.json"


def _cap() -> dict:
    return json.loads(CAP.read_text())


def _exc() -> dict:
    return json.loads(EXC.read_text())


def test_only_single15k_has_representable_caps():
    payload = _cap()
    rows = {row["event"]: row for row in payload["rows"]}
    assert rows["v27_val_2024_09_single15k"]["representable_caps"] == [
        0.05, 0.10, 0.15, 0.20, 0.30
    ]
    for event, row in rows.items():
        if event != "v27_val_2024_09_single15k":
            assert row["representable_caps"] == []
            assert row["least_restrictive_controller"] == "scalar_r16"


def test_certificate_filter_economics():
    payload = _cap()
    summary = {row["policy"]: row for row in payload["summary"]}
    assert summary["scalar_r16"]["mean_revenue"] > 95_000.0
    assert summary["unfiltered_cap_0.05"]["mean_revenue"] < 85_000.0
    assert summary["certificate_filtered_largest_cap"]["mean_revenue"] > summary[
        "scalar_r16"
    ]["mean_revenue"]
    assert summary["certificate_filtered_smallest_cap"]["mean_revenue"] < summary[
        "scalar_r16"
    ]["mean_revenue"]


def test_leave_one_event_out_causal_selector_chooses_scalar():
    payload = _cap()
    loeo = payload["causal_leave_one_event_out"]["summary"]
    assert loeo["selected_counts"] == {"scalar_r16": 5}
    assert loeo["mean_revenue"] == loeo["scalar_mean"]
    assert loeo["wins_vs_scalar"] == 0


def test_expanding_window_causal_selector_chooses_scalar():
    payload = _cap()
    expanding = payload["causal_expanding_window"]["summary"]
    assert expanding["selected_counts"] == {"scalar_r16": 5}
    assert expanding["mean_revenue"] == expanding["scalar_mean"]
    assert expanding["wins_vs_scalar"] == 0


def test_single15k_is_near_linear_and_other_event_is_not():
    payload = _exc()
    rows = {row["event"]: row for row in payload["results"]}
    single = rows["v27_val_2024_09_single15k"]
    other = rows["v27_val_2024_05_long_highopp"]
    assert single["representable"] is True
    assert abs(single["exact_slack"]) < 1e-6
    assert single["max_abs_residual_aud"] < 10.0
    assert other["representable"] is False
    assert other["exact_slack"] > 1.0
    assert other["max_abs_residual_aud"] > 30.0
    assert single["n_scenarios_above_5000"] == 1
    assert other["n_scenarios_above_5000"] == 1


def test_december_window_remains_frozen_and_unavailable():
    payload = json.loads(DEC.read_text())
    assert payload["status"] == "not_yet_available"
    assert payload["window"] == ["2026-12-01", "2026-12-07"]
    assert payload["checked_on"] == "2026-11-11"
    assert len(payload["preregistration_sha256"]) == 64
    assert "no controller was evaluated" in payload["note"]
