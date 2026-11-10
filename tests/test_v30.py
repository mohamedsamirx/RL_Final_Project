"""V30: CABS mechanics, onset hazard, and corrected V29 consistency."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.bdu_bidding import BDUBand, BDUBid
from solar_bidding.model import DT
from v25_common import (
    CABS_EPSILON,
    CABS_SPIKE_EPISODE_H,
    _cabs_option_value,
    _cabs_post_energy,
    battery,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v30"


def test_cabs_predeclared_parameters():
    assert abs(CABS_SPIKE_EPISODE_H - 61.5 / 60.0) < 1e-12
    assert abs(CABS_EPSILON - 0.00107) < 1e-12


def test_option_value_is_energy_limited_then_power_capped():
    bat = battery()
    energy = np.array([0.0, 2.0, 4.0, 10.0])
    value = _cabs_option_value(energy, bat, 15000.0, episode_hours=1.0)
    assert value[0] == 0.0
    assert value[1] < value[2] < value[3]
    assert abs(value[3] - (15000.0 - 10.0) * 5.0) < 1e-6
    # A longer episode can monetize more of a full battery, but the inverter
    # power cap still binds at the top.
    longer = _cabs_option_value(energy, bat, 15000.0, episode_hours=2.0)
    assert longer[3] > value[3]
    assert abs(longer[3] - (15000.0 - 10.0) * 10.0 * bat.eta_discharge) < 1e-6


def test_post_energy_matches_band_clearing():
    bat = battery()
    bid = BDUBid(
        consumption_bands=[],
        generation_bands=[BDUBand(1, 2.0, 1000.0)],
    )
    cleared = _cabs_post_energy(bid, 10.0, bat, 2000.0)
    assert abs(cleared - (10.0 - 2.0 / bat.eta_discharge * DT)) < 1e-9
    uncleared = _cabs_post_energy(bid, 10.0, bat, 500.0)
    assert abs(uncleared - 10.0) < 1e-9


def test_onset_hazard_table():
    payload = json.loads((OUT / "v30_onset_hazard.json").read_text())
    assert payload["warning_base_onset_rate_2h"] < 0.01
    assert payload["unique_onsets"] == 148
    shares = payload["unique_onset_share_by_trailing_bin"]
    assert shares["0"] > 0.5
    bins = {row["trailing_bin"]: row for row in payload["bins"]}
    assert bins["(5%,20%]"]["warning_onset_rate_2h"] > bins["0"]["warning_onset_rate_2h"] * 10


def test_v29_consistency_is_corrected_for_ties():
    frame = pd.read_csv(ROOT / "reports/v29/v29_objective_summary.csv").set_index("size")
    assert frame.loc[6, "consistency_max"] > 0.6
    assert frame.loc[6, "identifiability_max"] > 0.8
    assert frame.loc[6, "stability_max"] < 0


def test_cabs_aggregate_is_negative_and_robust_beats_mean():
    frame = pd.read_csv(OUT / "v30_cabs_returns.csv")
    pivot = frame.pivot_table(
        index=["panel", "event"], columns="controller", values="revenue"
    )
    assert pivot["cabs_robust"].mean() < pivot["scalar"].mean()
    assert pivot["cabs_robust"].mean() > pivot["cabs_mean"].mean()
    assert (pivot["cabs_robust"] > pivot["scalar"]).sum() == 23


def test_cabs_choices_are_labeled_by_controller():
    frame = pd.read_csv(OUT / "v30_cabs_choices.csv")
    assert set(frame.controller) == {"cabs_robust", "cabs_mean"}
    assert len(frame) == 2 * frame.event.nunique()


def test_local_representation_gap_is_not_observed():
    payload = json.loads((OUT / "v30_representation_gap.json").read_text())
    assert payload["overall_nonzero_fraction"] == 0.0
    assert max(row["multi_dual_fraction"] for row in payload["summary"]) > 0.4
