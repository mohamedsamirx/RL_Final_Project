"""V45: exact mixed-CVaR certificate and threshold day-level audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

CVAR = ROOT / "reports/v45/v45_cvar_exact.json"
AUDIT = ROOT / "reports/v45/v45_threshold_audit.json"


def _cvar() -> dict:
    return json.loads(CVAR.read_text())


def _audit() -> dict:
    return json.loads(AUDIT.read_text())


def test_exact_cvar_certificate_is_382_over_21():
    payload = _cvar()
    cert = payload["certificate"]
    assert cert["t_exact_fraction"] == "382/21"
    assert cert["t"] == pytest.approx(382.0 / 21.0, abs=1e-6)
    assert cert["t_exact"] == pytest.approx(382.0 / 21.0, abs=1e-12)
    assert cert["valid"] is True


def test_true_gap_validates_the_certificate():
    cert = _cvar()["certificate"]
    # A valid impossibility certificate needs the exact objective gap at the
    # returned V to be no larger than t.
    assert cert["true_max_gap"] <= cert["t"] + 1e-6
    assert cert["true_max_gap"] == pytest.approx(cert["t"], abs=1e-6)
    assert cert["binding"] == {"state": 1, "label": "d050c500"}
    assert cert["per_state"]["0"]["max_gap"] == pytest.approx(cert["t"], abs=1e-6)
    assert cert["per_state"]["1"]["max_gap"] == pytest.approx(cert["t"], abs=1e-6)


def test_fixed_selection_lp_matches_the_milp():
    fixed = _cvar()["fixed_selection_check"]
    assert fixed["status"] == 0
    assert fixed["valid"] is True
    assert fixed["t"] == pytest.approx(18.190476190540494, abs=1e-9)
    assert abs(fixed["t_difference"]) <= 1e-9
    assert fixed["true_max_gap"] <= fixed["t"] + 1e-6


def test_mean_cross_check_reproduces_v38():
    mean = _cvar()["mean_cross_check"]
    assert mean["match"] is True
    assert mean["t"] == pytest.approx(18.414742952064728, abs=1e-9)
    assert mean["true_max_gap"] <= mean["t"] + 1e-6


def test_big_m_variants_are_stable():
    payload = _cvar()
    variants = payload["variants"]
    assert [variant["M"] for variant in variants] == [1.0e4, 1.0e5, 1.0e6]
    for variant in variants:
        assert variant["status"] == "ok"
        assert variant["valid"] is True
        assert variant["t"] == pytest.approx(382.0 / 21.0, abs=1e-6)
        assert variant["true_max_gap"] <= variant["t"] + 1e-6


def test_milp_reproduces_from_scratch_with_the_sign_convention():
    from v45_cvar_exact import build_slots, solve_exact, true_gaps

    slots, _, labels = build_slots()
    assert len(labels) == 17
    assert len(slots) == 34
    sol = solve_exact(slots, M=1.0e5)
    res = sol["res"]
    assert res.success
    V = res.x[sol["iV"] : sol["iV"] + sol["p"]]
    t = float(res.x[sol["it"]])
    gaps, _ = true_gaps(sol, V)
    # The old buggy lower bound (+M z) returned t=0 with a large true gap;
    # a valid certificate must have t positive and t >= the true gap.
    assert t == pytest.approx(382.0 / 21.0, abs=1e-6)
    assert t > 1.0
    assert gaps[0][0] <= t + 1e-6


def test_thresholds_351_627_1500_are_bid_equivalent():
    audit = _audit()
    equivalence = audit["threshold_equivalence"]
    for name in ("r16_t351", "r16_t627", "r16_t1500"):
        assert equivalence[name]["identical"] is True
        assert equivalence[name]["max_abs_event_difference"] == pytest.approx(
            0.0, abs=1e-9
        )
    summary = audit["summary"]
    for key in (
        "mean_day_gain",
        "min_day_gain",
        "max_day_gain",
        "boot_mean_ci95",
    ):
        assert summary["r16_t627"][key] == pytest.approx(
            summary["r16_t1500"][key], abs=1e-9
        )
        assert summary["r16_t627"][key] == pytest.approx(
            summary["r16_t351"][key], abs=1e-9
        )


def test_threshold_ladder_has_no_certified_day_level_gain():
    audit = _audit()
    row = audit["summary"]["r16_t627"]
    assert row["days"] == 35
    assert row["mean_day_gain"] > 0.0
    # Both intervals include zero; the gain is not certified.
    lo, hi = row["boot_mean_ci95"]
    assert lo < 0.0 < hi
    lo, hi = row["cluster_event_ci95"]
    assert lo <= 0.0 < hi
    assert row["min_day_gain"] < 0.0
    assert row["cvar95_day_gain"] < 0.0
    assert "No economic improvement" in audit["conclusion"]


def test_day_gains_match_saved_csv():
    import pandas as pd

    gains = pd.read_csv(ROOT / "reports/v45/v45_threshold_gains.csv")
    delta = gains["r16_t627"].to_numpy(dtype=float)
    row = _audit()["summary"]["r16_t627"]
    assert len(delta) == row["days"]
    assert float(delta.mean()) == pytest.approx(row["mean_day_gain"], abs=1e-6)
    assert float(delta.min()) == pytest.approx(row["min_day_gain"], abs=1e-6)
    assert float(np.quantile(delta, 0.05)) >= row["cvar95_day_gain"] - 1e-6
