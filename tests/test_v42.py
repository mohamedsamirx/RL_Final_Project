"""V42: exact separation-oracle minimal-shield synthesis."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v42/v42_separation_completion.json"


def _payload() -> dict:
    return json.loads(PAYLOAD.read_text())


def test_all_cells_are_capped_optimal_and_minimal_shields_exist():
    payload = _payload()
    assert payload["cells"] == 30
    assert payload["base_representable"] == 6
    assert payload["nonrepresentable"] == 24
    assert payload["original_capped_optimal"] == 30
    assert payload["minimal_completed"] == 24
    assert payload["minimal_failures"] == 0
    assert payload["minimal_thresholds"] == pytest.approx(
        [333.20772971909633, 627.0421789801134], abs=1e-9
    )
    assert payload["max_minimal_iterations"] <= 3


def test_example_cell_has_low_minimal_threshold():
    payload = _payload()
    example = next(
        row for row in payload["rows"]
        if row["event"] == "v27_val_2024_05_long_highopp"
        and abs(row["cap"] - 0.05) < 1e-9
    )
    assert example["base_representable"] is False
    assert example["original_ok"] is True
    assert example["minimal_ok"] is True
    assert example["minimal_threshold"] == pytest.approx(333.20772971909633, abs=1e-9)
    assert example["threshold_reduction"] == pytest.approx(5000.0 - 333.20772971909633, abs=1e-9)


def test_single15k_needs_no_shield():
    payload = _payload()
    rows = [
        row for row in payload["rows"]
        if row["event"] == "v27_val_2024_09_single15k"
    ]
    assert len(rows) == 6
    assert all(row["base_representable"] for row in rows)
    assert all(math.isnan(row["minimal_threshold"]) for row in rows)
