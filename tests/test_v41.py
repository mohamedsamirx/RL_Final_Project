"""V41 is withdrawn; the corrected result is V42."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v41/v41_twenty_band_completion.json"


def test_v41_is_withdrawn():
    payload = json.loads(PAYLOAD.read_text())
    assert payload["status"] == "withdrawn"
    assert payload["corrected_report"] == "reports/v42/README.md"
    assert payload["corrected_result"]["capped_optimal_under_original_cap"] == 30
    assert payload["corrected_result"]["threshold_change_needed"] is False
