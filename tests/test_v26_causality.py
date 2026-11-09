"""V26 causality regression tests: no future price may affect a submitted bid."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from solar_bidding.bdu_bidding import MARKET_CAP_2025_AUD  # noqa: E402

from v25_common import (  # noqa: E402
    EnsembleCritic,
    _controller_bid,
    battery,
    causal_price_signals,
    load_critic,
    load_event,
)

V253 = ROOT / "reports/v25_3"
CRITIC_PATHS = [
    str(V253 / "checkpoints" / f"critic_seed_{seed}.pt") for seed in range(42, 52)
]
BASELINE_LADDER = [(350.0, 6.0), (1500.0, 4.0), (5000.0, 2.0), (15000.0, 0.25)]


def _prepare(controller: dict) -> dict:
    prepared = dict(controller)
    if prepared.get("value") == "critic":
        prepared["_critic"] = load_critic(prepared["critic_path"])
    if (
        prepared.get("value") == "critic_ensemble"
        or prepared.get("kind") == "dc_pcis"
    ):
        critics = [load_critic(path) for path in prepared["critic_paths"]]
        prepared["_critics"] = critics
        prepared["_critic"] = EnsembleCritic(critics)
    if prepared.get("kind") == "dc_pcis":
        prepared["_state"] = dict(
            ladder=[[float(a), float(b)] for a, b in prepared["baseline_ladder"]],
            last_update_t=-10**9,
        )
    return prepared


def _bands(bid) -> tuple:
    return (
        tuple((round(b.mw, 9), round(b.price_aud_mwh, 9)) for b in bid.consumption_bands),
        tuple((round(b.mw, 9), round(b.price_aud_mwh, 9)) for b in bid.generation_bands),
    )


def _controllers() -> dict[str, dict]:
    hand = dict(
        name="scalar",
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        reserve_mwh=16.0,
        beta_cvar=0.05,
    )
    continuous = dict(
        name="continuous",
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        ladder=[(350.0, 6.0), (1500.0, 4.0), (5000.0, 2.0), (15000.0, 0.0)],
        beta_cvar=0.05,
    )
    learned = dict(
        name="learned_ensemble",
        kind="lp",
        value="critic_ensemble",
        critic_paths=CRITIC_PATHS,
        ladder=[(350.0, 2.0), (1500.0, 2.0), (5000.0, 1.0), (15000.0, 0.0)],
        beta_cvar=0.05,
    )
    dc = dict(
        name="dc_pcis",
        kind="dc_pcis",
        value="critic_ensemble",
        critic_paths=CRITIC_PATHS,
        baseline_ladder=BASELINE_LADDER,
        beta_cvar=0.05,
        dc_mode="dual",
        dc_value_mode="risk_only",
        dc_kappa=2.0,
        dc_eta=1.0,
        dc_cadence=12,
        dc_step_cap=0.75,
        dc_scale=50.0,
        dc_gamma=20.0,
        dc_max_delta=3.0,
    )
    return {
        "scalar": hand,
        "continuous": continuous,
        "learned_ensemble": learned,
        "dc_pcis": dc,
    }


@pytest.mark.parametrize("name", list(_controllers()))
def test_future_prices_do_not_change_the_current_bid(name):
    frame, start, _steps, _, _ = load_event("nov_2025")
    t = start + 300
    controller = _controllers()[name]

    original = _prepare(controller)
    bid_original = _controller_bid(original, frame, t, 10.0, battery(), MARKET_CAP_2025_AUD)

    perturbed = frame.copy()
    for column in ("RRP", "RAISE6SECRRP"):
        index = perturbed.columns.get_loc(column)
        perturbed.iloc[t:, index] = 20_000.0
    changed = _prepare(controller)
    bid_changed = _controller_bid(changed, perturbed, t, 10.0, battery(), MARKET_CAP_2025_AUD)

    assert _bands(bid_original) == _bands(bid_changed)


def test_causal_signals_use_only_the_past():
    frame, start, _steps, _, _ = load_event("nov_2025")
    t = start + 300
    previous, scarcity = causal_price_signals(frame, t)
    assert previous == pytest.approx(float(frame.RRP.iloc[t - 1]))
    trailing = frame.RRP.iloc[t - 12 : t].to_numpy(float)
    assert scarcity == pytest.approx(float(np.max(trailing)))
    perturbed = frame.copy()
    perturbed.iloc[t:, perturbed.columns.get_loc("RRP")] = 99_999.0
    assert causal_price_signals(perturbed, t) == pytest.approx((previous, scarcity))
