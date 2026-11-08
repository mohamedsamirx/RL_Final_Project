"""V21 tests: hand-designed baselines and joint hybrid oracle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.baseline_bids import (
    fixed_threshold_bid,
    heuristic_value_cuts,
)
from solar_bidding.model import Battery
from v19_evaluation import (
    perfect_foresight_hybrid_joint_oracle,
    perfect_foresight_hybrid_oracle,
    perfect_foresight_oracle,
)


def _battery() -> Battery:
    return Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )


def _frame(n: int = 96) -> pd.DataFrame:
    prices = np.full(n, 100.0)
    prices[-12:] = 20000.0
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-10-08 00:05", periods=n, freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": prices,
            "solar_mw": np.linspace(0.0, 8.0, n),
            "RAISE6SECRRP": np.zeros(n),
        }
    )


def test_fixed_threshold_bid_is_valid_and_respects_reserve():
    frame = _frame()
    battery = _battery()
    for energy in [10.0, 6.0, 4.0]:
        bid = fixed_threshold_bid(
            frame, 60, energy, battery, 23200.0, reserve_mwh=6.0
        )
        bid.validate(
            min(battery.power_mw, max(0.0, battery.capacity_mwh - energy) / (battery.eta_charge * 5 / 60)),
            min(battery.power_mw, energy * battery.eta_discharge / (5 / 60)),
            market_cap_aud=23200.0,
        )
        ordinary_energy = sum(
            band.mw * (5 / 60) / battery.eta_discharge
            for band in bid.generation_bands
            if band.price_aud_mwh < 5000.0
        )
        assert ordinary_energy <= max(0.0, energy - 6.0) + 1e-6
    # At the reserve floor the spike band carries the available power.
    bid = fixed_threshold_bid(frame, 60, 6.0, battery, 23200.0, reserve_mwh=6.0)
    assert any(band.price_aud_mwh >= 5000.0 for band in bid.generation_bands)


def test_heuristic_value_cuts_are_concave():
    slopes, intercepts = heuristic_value_cuts(_battery())
    assert np.all(np.diff(slopes) <= 1e-8)
    assert np.all(np.isfinite(intercepts))


def test_joint_hybrid_oracle_dominates_replay():
    frame = _frame(96)
    battery = _battery()
    battery_oracle = perfect_foresight_oracle(
        frame, 0, len(frame), battery, terminal=80.0
    )
    replay = perfect_foresight_hybrid_oracle(
        frame,
        0,
        len(frame),
        battery,
        terminal=80.0,
        battery_oracle=battery_oracle,
    )
    joint = perfect_foresight_hybrid_joint_oracle(
        frame, 0, len(frame), battery, terminal=80.0
    )
    assert joint["net_val_aud"] >= replay["net_val_aud"] - 1e-6
    assert joint["simultaneous_charge_discharge"] <= 1e-8
    assert np.isfinite(joint["incremental_hybrid_spike_aud"])


def test_reserve_selector_data_covers_all_five_levels():
    root = Path(__file__).resolve().parents[1]
    payload = json.loads((root / "website/reserve_data.json").read_text())
    reserves = [float(item["reserve_mwh"]) for item in payload["reserves"]]
    assert reserves == [0.0, 2.0, 4.0, 6.0, 8.0]
    for item in payload["reserves"]:
        assert len(item["trajectory"]) == 2016
        for row in item["trajectory"]:
            assert set(row) == {"t", "p", "e", "d", "r"}
            assert row["r"] == item["reserve_mwh"]
            assert 0.0 <= row["e"] <= 20.0
            assert 0.0 <= row["d"] <= 5.0
    assert payload["threshold_aud_mwh"] == 5000.0
    assert "no browser policy recomputation" in payload["source"]["note"]


def test_dynamics_site_data_is_complete():
    root = Path(__file__).resolve().parents[1]
    payload = json.loads((root / "website/dynamics_data.json").read_text())
    assert len(payload["E"]) == 401
    assert len(payload["contexts"]) == 5
    for context in payload["contexts"]:
        assert len(context["V"]) == len(payload["E"])
        assert len(context["lambda"]) == len(payload["E"])
        assert all(np.isfinite(context["V"]))
        assert all(np.isfinite(context["lambda"]))
    assert payload["dp_defaults"]["gamma"] == 0.95
