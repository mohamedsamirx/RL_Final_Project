"""V42: exact separation-oracle completion."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v42/v42_separation_completion.json"


def _payload() -> dict:
    return json.loads(PAYLOAD.read_text())


def test_all_cells_are_capped_optimal():
    payload = _payload()
    assert payload["cells"] == 30
    assert payload["base_representable"] == 6
    assert payload["capped_optimal"] == 30
    assert payload["failures"] == 0
    assert payload["max_iterations"] <= 3
    assert payload["threshold"] == 5000.0


def test_example_cell_uses_original_cap():
    payload = _payload()
    example = next(
        row for row in payload["rows"]
        if row["event"] == "v27_val_2024_05_long_highopp"
        and abs(row["cap"] - 0.05) < 1e-9
    )
    assert example["base_representable"] is False
    assert example["capped_optimal"] is True
    assert example["reason"] == "separation_empty"
    assert example["iterations"] <= 3


def test_single15k_is_base_and_capped_representable():
    payload = _payload()
    rows = [
        row for row in payload["rows"]
        if row["event"] == "v27_val_2024_09_single15k"
    ]
    assert len(rows) == 6
    assert all(row["base_representable"] for row in rows)
    assert all(row["capped_optimal"] for row in rows)
