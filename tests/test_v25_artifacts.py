"""Artifact checks for the frozen V25 chronological test and dual study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v25_chronological"


def test_v25_tuning_artifact_is_chronological_and_monotone():
    payload = json.loads((OUT / "v25_tuning.json").read_text())
    assert payload["cutoff"].startswith("2025-11-01")
    assert payload["baseline_validation_events"] == ["jun_2025", "jul_2025"]
    assert payload["shield_validation_events"] == ["sep_2025", "oct_2025"]
    assert 0.0 <= float(payload["scalar"]["reserve_mwh"]) <= 20.0
    for key in ("discrete", "continuous", "learned_shield"):
        reserves = [float(reserve) for _, reserve in payload[key]["ladder"]]
        assert all(0.0 <= reserve <= 20.0 for reserve in reserves)
        assert all(
            reserves[index] >= reserves[index + 1] - 1e-9
            for index in range(len(reserves) - 1)
        )


def test_v25_test_panel_has_zero_infeasibilities():
    events = pd.read_csv(OUT / "v25_test_events.csv")
    daily = pd.read_csv(OUT / "v25_test_daily.csv")
    controllers = events.controller.nunique()
    assert controllers == 13
    assert len(events) == controllers * 14
    assert int(events.infeasible_intervals.sum()) == 0
    assert np.all(np.isfinite(events.incremental_battery_aud))
    assert len(daily) == controllers * 96
    assert np.all(np.isfinite(daily.operating_aud))
    assert np.all(np.isfinite(daily.total_aud))
    assert set(events.regime) == {"stress", "calm", "mixed"}
    assert events[events.event == "nov_2026"].latest.all()
    assert events[events.event == "nov_2026"].prior_exposure.str.len().gt(0).all()


def test_v25_dual_rows_have_nonnegative_economic_shadow_prices():
    duals = pd.read_csv(OUT / "v25_test_duals.csv.gz")
    assert duals.controller.nunique() == 4
    assert len(duals) > 100_000
    assert duals.lp_success.mean() > 0.999
    assert np.all(duals.max_dual_aud_mwh >= 0.0)
    assert np.all(duals.reserve_derivative_aud_mwh >= 0.0)
    assert np.all(duals.n_binding_rows >= 0)
    assert np.all(duals.n_tight_rows >= duals.n_binding_rows)
    # A positive reserve derivative is only recorded when energy is above the
    # floor; below the floor the RHS shadow price can be positive while the
    # reserve derivative is zero.
    below = duals.energy_before_mwh <= duals.max_dual_reserve_mwh
    assert np.all(duals.loc[below, "reserve_derivative_aud_mwh"] == 0.0)


def test_v25_test_and_dual_summaries_agree():
    test_summary = json.loads((OUT / "v25_test_summary.json").read_text())
    dual_summary = json.loads((OUT / "v25_dual_summary.json").read_text())
    for name in ("scalar", "discrete", "continuous", "learned_shield"):
        test_row = test_summary["dual_integrity"][name]
        dual_row = dual_summary["controllers"][name]
        assert np.isclose(
            test_row["positive_dual_fraction"], dual_row["positive_dual_fraction"]
        )
        assert np.isclose(
            test_row["power_limited_fraction"], dual_row["power_limited_fraction"]
        )
        assert np.isclose(
            test_row["mean_max_dual"], dual_row["mean_dual"]
        )


def test_v25_dual_summary_and_finite_difference():
    summary = json.loads((OUT / "v25_dual_summary.json").read_text())
    finite = summary["finite_difference"]
    assert finite["n"] > 0
    assert finite["mean_relative_error"] < 1e-3
    assert finite["correlation"] > 0.99
    for controller in ("scalar", "discrete", "continuous", "learned_shield"):
        metrics = summary["controllers"][controller]
        assert metrics["intervals"] > 0
        assert metrics["max_dual"] >= 0.0
        assert 0.0 <= metrics["positive_dual_fraction"] <= 1.0


def test_v25_paired_daily_intervals_are_ordered():
    paired = pd.read_csv(OUT / "v25_paired_daily.csv")
    assert len(paired) == 12
    assert np.all(paired.day_bootstrap_ci_low <= paired.day_bootstrap_ci_high)
    assert np.all(paired.event_bootstrap_ci_low <= paired.event_bootstrap_ci_high)
    assert np.all(paired.days == 96)


def test_v25_exposure_ledger_covers_every_event():
    ledger = pd.read_csv(OUT / "v25_exposure_ledger.csv")
    assert len(ledger) == 21
    assert set(ledger.role) == {"train", "validation", "test"}
    assert set(ledger[ledger.role == "test"].regime) == {
        "stress",
        "calm",
        "mixed",
    }
    assert ledger.prior_exposure.str.len().gt(0).all()
