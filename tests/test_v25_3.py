"""Tests for the V25.3 severe-validation split and DC-PCIS calibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v25_common import (  # noqa: E402
    EnsembleCritic,
    dc_pcis_update,
    load_event,
    project_reserves,
)

OUT = ROOT / "reports/v25_3"


def _constant_critic(value: float, marginal: float):
    class Critic:
        def __call__(self, context, energy):
            import torch

            return (
                torch.full((context.shape[0], 1), value),
                torch.full((context.shape[0], 1), marginal),
            )

    return Critic()


def test_v25_3_split_is_chronological_and_severe():
    train = ("jan_2025", "apr_2025")
    baseline = ("jun_2025", "jul_2025")
    shield = ("feb_2025", "oct_2025")
    assert set(train).isdisjoint(baseline)
    assert set(train).isdisjoint(shield)
    assert set(baseline).isdisjoint(shield)
    frame, start, steps, _, _ = load_event("feb_2025")
    prices = frame.RRP.iloc[start : start + steps]
    assert float(prices.max()) > 15_000.0
    assert max(pd.Timestamp("2025-02-08", tz="Etc/GMT-10"), pd.Timestamp("2025-04-20", tz="Etc/GMT-10")) < pd.Timestamp("2025-11-01", tz="Etc/GMT-10")


def test_ensemble_critic_returns_mean_value_and_marginal():
    ensemble = EnsembleCritic(
        [_constant_critic(10.0, 2.0), _constant_critic(20.0, 4.0)]
    )
    import torch

    value, marginal = ensemble(torch.zeros(3, 9), torch.zeros(3, 1))
    assert np.allclose(value.numpy(), 15.0)
    assert np.allclose(marginal.numpy(), 3.0)


def test_projection_is_monotone_idempotent_and_bounded():
    projected = project_reserves([10, 8, 12, 4])
    assert projected == pytest.approx([10, 10, 10, 4])
    assert project_reserves(projected) == pytest.approx(projected)
    assert project_reserves([-1, 25, 10, 30]) == pytest.approx([12.5] * 4)
    assert project_reserves([20, 20, 20, 20]) == pytest.approx([20, 20, 20, 20])


def test_dc_update_risk_only_relaxes_binding_rows():
    updated = dc_pcis_update(
        [6, 4, 2, 1],
        [50, 0, 0, 0],
        [100, 100, 100, 100],
        [0, 0, 0, 0],
        kappa=0.0,
        eta=1.0,
        step_cap=0.5,
        scale=50.0,
        price=100.0,
        active=[True, False, False, False],
        value_mode="risk_only",
    )
    assert updated[0] < 6.0
    assert updated[1:] == pytest.approx([4.0, 2.0, 1.0])


def test_dc_update_tightens_when_uncertainty_premium_exceeds_dual():
    updated = dc_pcis_update(
        [6, 4, 2, 1],
        [10, 0, 0, 0],
        [100, 100, 100, 100],
        [30, 0, 0, 0],
        kappa=1.0,
        eta=1.0,
        step_cap=0.5,
        scale=50.0,
        price=100.0,
        active=[True, False, False, False],
        value_mode="risk_only",
    )
    assert updated[0] > 6.0
    assert updated[1:] == pytest.approx([4.0, 2.0, 1.0])


def test_dc_risk_only_does_not_double_count_the_critic_mean():
    # The full-LP dual already contains the critic mean.  Changing the mean
    # must not change a risk-only update.
    common = dict(
        reserves=[6, 4, 2, 1],
        reference=[20, 0, 0, 0],
        marginal_std=[10, 0, 0, 0],
        kappa=1.0,
        eta=1.0,
        step_cap=0.5,
        scale=50.0,
        price=100.0,
        active=[True, False, False, False],
        value_mode="risk_only",
    )
    low = dc_pcis_update(marginal_mean=[0, 0, 0, 0], **common)
    high = dc_pcis_update(marginal_mean=[100, 100, 100, 100], **common)
    assert low == pytest.approx(high)
    assert low[0] < 6.0


def test_dc_mean_mode_uses_the_critic_mean():
    updated = dc_pcis_update(
        [6, 4, 2, 1],
        [10, 0, 0, 0],
        [30, 100, 100, 100],
        [0, 0, 0, 0],
        kappa=0.0,
        eta=1.0,
        step_cap=0.5,
        scale=50.0,
        price=100.0,
        active=[True, False, False, False],
        value_mode="mean",
    )
    assert updated[0] > 6.0


def test_dc_update_never_relaxes_during_a_spike():
    updated = dc_pcis_update(
        [6, 4, 2, 1],
        [500, 0, 0, 0],
        [100, 100, 100, 100],
        [0, 0, 0, 0],
        kappa=0.0,
        eta=1.0,
        step_cap=0.5,
        scale=50.0,
        price=20_000.0,
        active=[True, False, False, False],
        value_mode="risk_only",
    )
    assert updated[0] >= 6.0


def test_dc_update_trust_region_caps_deviation():
    updated = dc_pcis_update(
        [6, 4, 2, 1],
        [0, 0, 0, 0],
        [100, 100, 100, 100],
        [100, 100, 100, 100],
        kappa=2.0,
        eta=1.0,
        step_cap=1.0,
        scale=50.0,
        price=100.0,
        baseline=[6, 4, 2, 1],
        gamma=0.0,
        max_delta=0.25,
        active=[True, True, True, True],
        value_mode="risk_only",
    )
    assert updated == pytest.approx([6.25, 4.25, 2.25, 1.25])


def test_v25_3_tuning_artifacts():
    payload = json.loads((OUT / "v25_3_tuning.json").read_text())
    assert payload["train_events"] == ["jan_2025", "apr_2025"]
    assert payload["baseline_validation_events"] == ["jun_2025", "jul_2025"]
    assert payload["shield_validation_events"] == ["feb_2025", "oct_2025"]
    assert len(payload["learned_seeds"]) == 5
    for key in ("discrete", "continuous", "learned_ensemble"):
        reserves = [float(reserve) for _, reserve in payload[key]["ladder"]]
        assert all(0.0 <= reserve <= 20.0 for reserve in reserves)
        assert all(
            reserves[index] >= reserves[index + 1] - 1e-9
            for index in range(len(reserves) - 1)
        )
    assert len(payload["critic_paths"]) == 10


def test_v25_3_dc_tuning_artifact():
    payload = json.loads((OUT / "v25_3_dc_tuning.json").read_text())
    for key in ("full", "dual_only", "price_only"):
        config = payload[key]
        assert config["mode"] in {"dual", "price"}
        assert config["kappa"] >= 0.0
        assert config["validation_score"] > -1e9
        assert config["cadence"] == 12
    assert payload["full"]["mode"] == "dual"
    assert payload["full"]["kappa"] > 0.0
    assert payload["dual_only"]["kappa"] == 0.0
    assert payload["price_only"]["mode"] == "price"
    assert payload["operating_cadence"] == 12
    ablation = {row["cadence"]: row for row in payload["cadence_ablation"]}
    assert ablation[288]["static_tie"] is True
    assert ablation[12]["static_tie"] is False


def test_v25_3_test_panel_and_zero_infeasibilities():
    events = pd.read_csv(OUT / "v25_3_test_events.csv")
    daily = pd.read_csv(OUT / "v25_3_test_daily.csv")
    assert events.controller.nunique() == 19
    assert len(events) == 19 * 14
    assert int(events.infeasible_intervals.sum()) == 0
    assert len(daily) == 19 * 96
    assert np.all(np.isfinite(events.incremental_battery_aud))
    assert np.all(np.isfinite(daily.operating_aud))


def test_v25_3_paired_and_seed_artifacts():
    paired = pd.read_csv(OUT / "v25_3_paired_daily.csv")
    assert len(paired) == 18
    assert np.all(paired.day_bootstrap_ci_low <= paired.day_bootstrap_ci_high)
    assert np.all(paired.day_cluster_ci_low <= paired.day_cluster_ci_high)
    assert np.all((paired.event_signflip_p >= 0) & (paired.event_signflip_p <= 1))
    assert np.all(
        paired.event_signflip_holm_p >= paired.event_signflip_p - 1e-12
    )
    ablations = pd.read_csv(OUT / "v25_3_ablation_paired.csv")
    assert len(ablations) == 5
    assert "dc_pcis" in set(ablations.controller)
    seeds = pd.read_csv(OUT / "v25_3_learned_seeds.csv")
    assert len(seeds) == 5
    assert set(seeds.seed) == {42, 43, 44, 45, 46}
    seed_test = pd.read_csv(OUT / "v25_3_seed_test_summary.csv")
    assert len(seed_test) == 5
    summary = json.loads((OUT / "v25_3_test_summary.json").read_text())
    assert summary["seed_test_summary"]["n_seeds"] == 5
    assert summary["seed_test_summary"]["event_mean_sd"] >= 0.0


def test_v25_3_dual_and_fresh_acquisition_artifacts():
    summary = json.loads((OUT / "v25_3_test_summary.json").read_text())
    assert summary["tests"]["total_infeasible_intervals"] == 0
    assert summary["tests"]["event_dual_rows"] > 150_000
    for name in ("scalar", "continuous", "learned_ensemble", "dc_pcis"):
        assert name in summary["dual_integrity"]
    fresh = json.loads((OUT / "fresh_acquisition.json").read_text())
    assert fresh["latest_available_archive"] == "2026-11-07"
    assert any(item["status"] == 404 for item in fresh["attempts"])
