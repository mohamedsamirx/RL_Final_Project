"""V47: boundary-layer mechanism and fine-constant challenge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/v47"


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def test_fine_constant_challenge_selects_15_80() -> None:
    payload = _json("v47_scalar_challenge.json")
    assert payload["selected"] == "const_15.80"
    assert payload["verdict"] == "rule survives the fine constant challenge"
    assert payload["share_of_rule_panel_gain_captured_by_constant"] == pytest.approx(
        0.8321427744, abs=1e-9
    )

    rule_panel = payload["rule_panel"]
    rule_comp = payload["rule_complement"]
    const_panel = payload["selected_panel"]
    const_comp = payload["selected_complement"]
    assert rule_panel["mean_event_gain"] == pytest.approx(101.134842, abs=1e-5)
    assert rule_comp["mean_event_gain"] == pytest.approx(172.819131, abs=1e-5)
    assert const_panel["mean_event_gain"] == pytest.approx(84.158628, abs=1e-5)
    assert const_comp["mean_event_gain"] == pytest.approx(159.614079, abs=1e-5)

    head = payload["rule_minus_selected"]
    assert head["panel_mean"] == pytest.approx(16.976214, abs=1e-5)
    assert head["complement_mean"] == pytest.approx(13.205052, abs=1e-5)
    assert head["panel_wins"] == 2
    assert head["complement_wins"] == 3
    assert head["day_stats"]["cluster_event_ci95"][0] < 0.0
    assert head["day_stats"]["cluster_event_ci95"][1] > 0.0

    # The constant has a much worse panel day tail; the rule's residual is a
    # mean/tail tradeoff, not uniform dominance.
    assert const_panel["cvar95_day_gain"] == pytest.approx(-61.178, abs=0.01)
    assert rule_panel["cvar95_day_gain"] == pytest.approx(-11.203, abs=0.01)


def test_boundary_geometry_and_local_equivalence() -> None:
    payload = _json("v47_boundary.json")
    geom = payload["geometry"]
    assert geom["delta_mwh"] == pytest.approx(0.4385964912, abs=1e-9)
    assert geom["fraction_of_capacity"] == pytest.approx(0.0219298246, abs=1e-9)
    assert geom["scalar_redundant_at"] == pytest.approx(16.4385964912, abs=1e-9)
    assert geom["v46_redundant_at"] == pytest.approx(16.0877192982, abs=1e-9)
    assert geom["max_effective_difference"] == pytest.approx(
        0.3508771930, abs=1e-9
    )

    assert payload["headline"]["local_s4_exact"] is True
    assert payload["headline"]["local_s4_max_abs_difference"] == 0.0
    comps = payload["comparisons"]
    assert comps["local_s4"]["max_abs_difference"] == 0.0
    assert comps["local_s5"]["max_abs_difference"] == pytest.approx(
        424.659100, abs=1e-5
    )
    assert comps["local_s5"]["losses"] == 2
    assert comps["local_s3"]["mean_difference"] == pytest.approx(
        -27.153847, abs=1e-5
    )
    assert comps["local_zero"]["mean_difference"] == pytest.approx(
        -82.328299, abs=1e-5
    )


def test_matched_state_audit_confines_differences() -> None:
    payload = _json("v47_matched_state.json")
    assert payload["states"] == 19488
    assert payload["boundary_states"] == 1282
    assert payload["boundary_bid_differences"] == 1282
    assert payload["boundary_protected_positive"] == 1282
    assert payload["boundary_protected_mean"] == pytest.approx(1.557256, abs=1e-5)
    assert payload["boundary_protected_max"] == pytest.approx(3.998982, abs=1e-5)
    assert payload["boundary_shadow_min"] == pytest.approx(-272.257684, abs=1e-5)

    assert payload["outside_boundary_states"] == 18206
    assert payload["outside_boundary_bid_differences"] == 12
    assert payload["outside_boundary_max_abs_protected"] == pytest.approx(
        0.0006233677, abs=1e-9
    )


def test_delayed_spike_stress_reveals_the_tail() -> None:
    short = _json("v47_spike_stress.json")
    assert short["rule_minus_scalar_min"] == pytest.approx(84.165340, abs=1e-5)
    assert short["rule_minus_const_min"] == pytest.approx(-4.653125, abs=1e-5)
    assert short["spike_rule_minus_scalar_min"] == 0.0

    long = _json("v47_spike_stress_long.json")
    assert long["rule_minus_scalar_mean"] == pytest.approx(-57.776049, abs=1e-5)
    assert long["rule_minus_scalar_min"] == pytest.approx(-1636.327190, abs=1e-5)
    assert long["rule_minus_const_min"] == pytest.approx(-4.653125, abs=1e-5)
    assert long["spike_rule_minus_scalar_min"] == pytest.approx(
        -1792.614194, abs=1e-5
    )
    worst = min(long["rows"], key=lambda row: row["rule_minus_scalar"])
    assert worst["base"] == "v27_val_2025_06_long_highopp"
    assert worst["delay"] == 288
    assert worst["revenue_scalar"] == pytest.approx(199950.122583, abs=1e-5)
    assert worst["revenue_rule"] == pytest.approx(198313.795393, abs=1e-5)
    assert worst["soc_rule"] == pytest.approx(15.811443, abs=1e-5)

    # The break-even frequency of the delayed-spike tail vs the scalar is
    # 147.218 / (147.218 + 1,636.327) = 8.25%.
    p_star = 147.217599 / (147.217599 + 1636.327190)
    assert p_star == pytest.approx(0.0825, abs=1e-3)


def test_baseline_anchored_hybrid_is_a_negative_result() -> None:
    payload = _json("v47_hybrid.json")
    assert payload["selected"] == "const_15.80"
    panel = {row["controller"]: row for row in payload["panel5"]}
    comp = {row["controller"]: row for row in payload["complement9"]}
    assert panel["hybrid16_s4"]["mean_gain_vs_const"] == pytest.approx(
        -317.454693, abs=1e-4
    )
    assert panel["shifted158_s4"]["mean_gain_vs_const"] == pytest.approx(
        -328.007789, abs=1e-4
    )
    assert comp["shifted158_s4"]["mean_gain_vs_const"] == pytest.approx(
        88.308590, abs=1e-4
    )
    assert panel["rule"]["mean_gain_vs_const"] == pytest.approx(
        16.976214, abs=1e-4
    )
    assert comp["rule"]["mean_gain_vs_const"] == pytest.approx(13.205052, abs=1e-4)
