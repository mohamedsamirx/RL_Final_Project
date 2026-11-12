"""V44: causal multi-period reserve MPC with LCB fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "reports/v44/v44_causal_reserve_mpc.json"


def _summary() -> dict:
    payload = json.loads(PAYLOAD.read_text())
    return {row["controller"]: row for row in payload["summary"]}


def test_conservative_lcb_stays_at_scalar():
    summary = _summary()
    scalar = summary["scalar_r16"]
    conservative = summary["mpc_lcb20"]
    assert conservative["mean_revenue"] == pytest.approx(
        scalar["mean_revenue"], abs=1e-6
    )
    assert conservative["min_revenue"] == pytest.approx(
        scalar["min_revenue"], abs=1e-6
    )
    assert conservative["mean_gain_vs_scalar"] == pytest.approx(0.0, abs=1e-6)


def test_aggressive_mpc_variants_lose_on_average():
    summary = _summary()
    scalar = summary["scalar_r16"]
    for name in ("mpc_lcb05", "mpc_lcb10"):
        assert summary[name]["mean_revenue"] < scalar["mean_revenue"]
    assert summary["mpc_lcb10"]["wins_vs_scalar"] >= 1


def test_event_count():
    payload = json.loads(PAYLOAD.read_text())
    assert len(payload["events"]) == 5
    assert len(payload["summary"]) == 6
