"""V43: causal dynamic cap experiment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v43/v43_causal_dynamic_cap.json"


def _payload() -> dict:
    return json.loads(PAYLOAD.read_text())


def test_dynamic_rules_all_lose_to_scalar():
    payload = _payload()
    summary = {row["controller"]: row for row in payload["summary"]}
    scalar = summary["scalar_r16"]
    assert scalar["mean_revenue"] == 96_031.56536919874
    dynamic = {
        name: row for name, row in summary.items() if name.startswith("dyn_")
    }
    assert len(dynamic) == 5
    assert all(row["mean_revenue"] < scalar["mean_revenue"] for row in dynamic.values())
    best = max(dynamic.items(), key=lambda item: item[1]["mean_revenue"])
    assert best[0] == "dyn_soc_vol"
    assert best[1]["mean_revenue"] == pytest.approx(63_795.426715380316, abs=1e-6)


def test_fixed_cap_and_fixed_ladder_are_weaker():
    payload = _payload()
    summary = {row["controller"]: row for row in payload["summary"]}
    assert summary["fixed_cap_0.05"]["mean_revenue"] < summary["scalar_r16"]["mean_revenue"]
    assert summary["fixed_4_4_4_0"]["mean_revenue"] < summary["scalar_r16"]["mean_revenue"]
