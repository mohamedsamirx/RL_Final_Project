"""V37: minimal production-consistent absolute-cap certificate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from v35_common import (
    build_masks,
    exact_slack_occ,
    feasible_exact_occ,
    simplex_vertices,
)

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v37/v37_cap_certificate.json"


def _payload() -> dict:
    return json.loads(PAYLOAD.read_text())


def test_cap_target_is_cap_optimal():
    payload = _payload()
    assert payload["cap_lp"]["matches_target"]
    assert np.allclose(payload["cap_lp"]["target"], payload["target"])
    assert payload["unshielded_lp"]["target"][0] > payload["target"][0]


def test_cap_certificate_is_not_representable():
    payload = _payload()
    assert payload["exact"]["slack_monotone"] > 1e-3
    assert payload["exact"]["slack_unrestricted"] > 1e-3
    assert not payload["exact"]["feasible_monotone_1e_4"]
    assert not payload["exact"]["feasible_unrestricted_1e_4"]
    bands = np.array(payload["bands"])
    scenarios = np.array(payload["scenarios"])
    weights = np.array(payload["weights"])
    masks = build_masks(scenarios, bands)
    cash = np.array(payload["cash"])
    states = [
        dict(energy=float(energy), q=np.array(payload["target"]), c=cash)
        for energy in payload["energies"]
    ]
    vertices = [simplex_vertices(3, payload["qmax"])] * len(states)
    assert not feasible_exact_occ(
        states, vertices, masks, scenarios, weights,
        monotone=True, dt=payload["dt"], eta=payload["eta"],
    )
    assert exact_slack_occ(
        states, vertices, masks, scenarios, weights,
        monotone=True, dt=payload["dt"], eta=payload["eta"],
    )["slack"] > 1e-3


def test_analytic_contradiction_margin():
    payload = _payload()
    analytic = payload["analytic"]
    assert analytic["low_value_bound"] == pytest.approx(15.4375, abs=1e-6)
    assert analytic["high_required_drop"] == pytest.approx(177.458333, abs=1e-5)
    assert analytic["concavity_max_drop"] == pytest.approx(119.979167, abs=1e-5)
    assert analytic["contradiction_margin"] > 50.0
    assert analytic["high_required_drop"] > analytic["concavity_max_drop"]


def test_max_regret_is_positive():
    payload = _payload()
    assert payload["regret"]["max_regret_monotone"] > 0.0
    assert payload["regret"]["max_regret_unrestricted"] > 0.0
