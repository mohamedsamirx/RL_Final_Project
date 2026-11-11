"""V42.1: exact normal-cone minimal-shield synthesis."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v42/v42_separation_completion.json"


def _payload() -> dict:
    return json.loads(PAYLOAD.read_text())


def _row(payload: dict, event: str, cap: float) -> dict:
    return next(
        row for row in payload["rows"]
        if row["event"] == event and abs(row["cap"] - cap) < 1e-9
    )


def test_all_nonrepresentable_cells_are_completed():
    payload = _payload()
    assert payload["cells"] == 30
    assert payload["base_representable"] == 6
    assert payload["nonrepresentable"] == 24
    assert payload["minimal_completed"] == 24
    assert payload["minimal_failures"] == 0
    assert payload["lower_threshold_level_works"] == 0
    assert payload["minimal_thresholds"] == pytest.approx(
        [333.20772971909633, 627.0421789801134], abs=1e-9
    )


def test_may_boundary_matches_independent_audit():
    payload = _payload()
    row = _row(payload, "v27_val_2024_05_long_highopp", 0.05)
    assert row["base_representable"] is False
    assert row["minimal_threshold"] == pytest.approx(333.20772971909633, abs=1e-9)
    assert row["minimal_n_capped"] == 7
    assert row["minimal_n_vertices"] == 112
    assert row["minimal_slack"] == pytest.approx(0.0, abs=1e-9)
    assert row["previous_threshold"] == pytest.approx(242.89815929784982, abs=1e-9)
    assert row["previous_slack"] == pytest.approx(1.3861832502723626, abs=1e-6)
    assert row["certificate"] is not None


def test_november_boundary_is_verified():
    payload = _payload()
    row = _row(payload, "v27_val_2024_11_long", 0.05)
    assert row["base_representable"] is False
    assert row["minimal_threshold"] == pytest.approx(627.0421789801134, abs=1e-9)
    assert row["minimal_n_capped"] == 9
    assert row["minimal_n_vertices"] == 120
    assert row["minimal_slack"] == pytest.approx(0.0, abs=1e-9)
    assert row["previous_threshold"] == pytest.approx(457.0944113594902, abs=1e-9)
    assert row["previous_slack"] == pytest.approx(12.79574439997993, abs=1e-6)
    assert row["certificate"] is not None


def test_single15k_needs_no_shield():
    payload = _payload()
    rows = [
        row for row in payload["rows"]
        if row["event"] == "v27_val_2024_09_single15k"
    ]
    assert len(rows) == 6
    assert all(row["base_representable"] for row in rows)
    assert all(math.isnan(row["minimal_threshold"]) for row in rows)
    assert all(row["certificate"] is None for row in rows)


def test_lower_threshold_level_sweep_finds_nothing():
    payload = _payload()
    rows = [row for row in payload["rows"] if not row["base_representable"]]
    assert len(rows) == 24
    assert all(not row["lower_threshold_level_works"] for row in rows)


def test_capped_vertices_match_generic_active_set_enumeration():
    from v35_common import _constraint_vertices, capped_simplex_vertices
    for n, capped, level, qmax in [
        (3, [0, 1], 2.0, 5.0),
        (3, [0, 1, 2], 2.0, 5.0),
        (3, [0], 0.0, 5.0),
        (4, [0, 2], 1.5, 5.0),
    ]:
        rows = [np.ones(n)]
        row = np.zeros(n)
        row[list(capped)] = 1.0
        rows.append(row)
        generic = _constraint_vertices(rows, [qmax, level], n, qmax)
        formula = capped_simplex_vertices(n, qmax, capped, level)
        assert len(generic) == len(formula)
        assert all(any(np.allclose(v, g, atol=1e-8) for g in generic) for v in formula)
        assert all(any(np.allclose(v, c, atol=1e-8) for c in formula) for v in generic)


def test_nonbinding_cap_vertices_include_all_bands():
    from v35_common import capped_simplex_vertices
    verts = capped_simplex_vertices(20, 5.0, list(range(7)), 5.0)
    assert len(verts) == 21
    assert any(np.allclose(v, 5.0 * np.eye(20)[19]) for v in verts)


def test_every_completion_has_a_certificate():
    payload = _payload()
    rows = [row for row in payload["rows"] if not row["base_representable"]]
    assert len(rows) == 24
    for row in rows:
        assert row["minimal_slack"] == pytest.approx(0.0, abs=1e-9)
        assert row["previous_slack"] > 0.0
        assert row["certificate"] is not None
        assert len(row["certificate"]["v_values"]) > 0
        assert len(row["certificate"]["g_values"]) > 0
