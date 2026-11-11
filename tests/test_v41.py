"""V41: 20-band certificate-guided structural completion."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v41/v41_twenty_band_completion.json"


def _payload() -> dict:
    return json.loads(PAYLOAD.read_text())


def test_all_nonrepresentable_cells_are_completed():
    payload = _payload()
    assert payload["cells"] == 30
    assert payload["base_representable"] == 6
    assert payload["nonrepresentable"] == 24
    assert payload["completed"] == 24
    assert payload["completion_failures"] == []


def test_completion_is_the_next_threshold():
    payload = _payload()
    rows = [r for r in payload["rows"] if not r["base_representable"]]
    assert len(rows) == 24
    assert all(
        r["completion"] == [f"cap<5732.3@{r['cap']:.4f}"]
        for r in rows
    )
    example = next(
        r for r in rows
        if r["event"] == "v27_val_2024_05_long_highopp" and abs(r["cap"] - 0.05) < 1e-9
    )
    assert example["completion"] == ["cap<5732.3@0.0500"]
    assert example["completed_feasible"] is True
    assert 0 < example["completed_n"] <= 84


def test_single15k_needs_no_completion():
    payload = _payload()
    single = [
        r for r in payload["rows"]
        if r["event"] == "v27_val_2024_09_single15k"
    ]
    assert len(single) == 6
    assert all(r["base_representable"] for r in single)
    assert all(r["completion"] == [] for r in single)
