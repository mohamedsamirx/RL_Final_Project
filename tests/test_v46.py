"""V46: learned SOC-release reserve control and negative enhancement audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

REPORTS = ROOT / "reports/v46"


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def test_global_learned_policy_recovers_the_hand_rule():
    payload = _json("v46_learned_global.json")
    assert payload["theta"] == [16.0, -4.0]
    assert payload["training"]["mean_gain"] == pytest.approx(101.134842, abs=1e-5)
    assert payload["training"]["min_gain"] == pytest.approx(18.556257, abs=1e-5)
    assert payload["test"]["learned_event_wins"] == 9
    assert payload["test"]["learned_event_mean_gain"] == pytest.approx(
        172.819131, abs=1e-5
    )
    assert payload["test"]["learned_event_min_gain"] == pytest.approx(
        9.993505, abs=1e-5
    )
    # The learned policy is the hand rule, not a new mechanism.
    assert payload["test"]["learned_event_mean_gain"] == pytest.approx(
        payload["test"]["grid_event_mean_gain"], abs=1e-9
    )


def test_narrow_protocol_is_the_documented_failure():
    payload = _json("v46_learned_narrow.json")
    assert payload["theta"] == [16.0, -3.185101]
    assert payload["training"]["mean_gain"] == pytest.approx(86.000186, abs=1e-5)
    assert payload["training"]["mean_gain"] < 101.134842
    assert "documented failure" in payload["conclusion"]
    # Rebuilt table: scalar and learned are not the same column.
    first = payload["training"]["event_table"][0]
    assert first["scalar"] != first["learned"]
    assert first["gain"] == pytest.approx(
        first["learned"] - first["scalar"], abs=1e-6
    )


def test_audit_headline_and_informative_events():
    pooled = _json("v46_audit.json")["pooled"]
    assert pooled["event_mean_gain"] == pytest.approx(147.217599, abs=1e-5)
    assert pooled["event_min_gain"] == pytest.approx(9.993505, abs=1e-5)
    assert pooled["event_wins"] == 14
    assert pooled["n_informative_events"] == 13
    assert pooled["informative_event_mean_gain"] == pytest.approx(
        157.773299, abs=1e-5
    )
    assert pooled["informative_event_min_gain"] == pytest.approx(
        18.556257, abs=1e-5
    )
    assert pooled["informative_event_wins"] == 13
    assert pooled["parameter_invariant_events"] == ["v27_val_2025_02_short"]
    assert pooled["day_mean_gain"] == pytest.approx(21.031086, abs=1e-5)
    assert pooled["boot_mean_ci95"] == pytest.approx([12.490006, 32.142448], abs=1e-5)
    assert pooled["cluster_event_ci95"] == pytest.approx(
        [12.924225, 30.567096], abs=1e-5
    )
    assert pooled["bootstrap_seed"] == 20261111
    assert pooled["cvar95_day_gain"] == pytest.approx(-11.322784, abs=1e-5)


def test_terminal_and_horizon_decomposition():
    pooled = _json("v46_audit.json")["pooled"]
    assert pooled["terminal_adjustment_mean_gain"] == pytest.approx(
        -13.258045, abs=1e-5
    )
    assert pooled["operating_mean_gain"] == pytest.approx(160.475644, abs=1e-5)
    assert pooled["operating_wins"] == 14
    assert pooled["ex_last_day_mean_gain"] == pytest.approx(135.445094, abs=1e-5)
    assert pooled["ex_last_day_wins"] == 13
    assert pooled["operating_mean_gain"] > pooled["event_mean_gain"]
    assert pooled["max_abs_spike_difference"] == 0.0


def test_spike_exposure_is_measured_and_identical():
    pooled = _json("v46_audit.json")["pooled"]
    exposure = pooled["spike_exposure"]
    assert exposure["events_with_spikes"] == 13
    assert exposure["events_with_soc_above_16_at_spike"] == 5
    assert exposure["soc_gt16_spike_intervals_rule"] == 9
    assert exposure["soc_gt16_spike_intervals_scalar"] == 9
    assert exposure["events_at_empty_during_spike"] == 3
    assert exposure["total_spike_intervals"] == 239
    assert exposure["first_spike_energy_delta_mean_mwh"] == pytest.approx(
        -0.065016, abs=1e-5
    )
    events = pd.read_csv(REPORTS / "v46_audit_events.csv")
    deficit = (
        events["rule_first_spike_energy_mwh"]
        - events["scalar_first_spike_energy_mwh"]
    ).dropna()
    assert deficit.min() == pytest.approx(-0.232, abs=0.001)
    assert (
        events["rule_spike_discharge_mwh"]
        - events["scalar_spike_discharge_mwh"]
    ).abs().max() == 0.0


def test_wear_sensitivity_and_break_even():
    payload = _json("v46_wear.json")
    summary = {row["wear"]: row for row in payload["summary"]}
    assert summary[10.0]["event_total_wins"] == 14
    assert summary[20.0]["event_total_wins"] == 14
    assert summary[40.0]["event_total_wins"] == 13
    assert summary[40.0]["mean_day_gain"] == pytest.approx(12.651115, abs=1e-5)
    assert summary[80.0]["event_total_wins"] == 6
    assert summary[80.0]["mean_day_gain"] == pytest.approx(1.197073, abs=1e-5)
    assert summary[80.0]["boot_mean_ci95"][0] < 0.0 < summary[80.0]["boot_mean_ci95"][1]
    assert payload["analytic_break_even_aud_mwh"] == pytest.approx(135.323, abs=0.002)
    assert payload["empirical_day_ci_lower_break_even_aud_mwh"] == pytest.approx(
        69.172, abs=0.01
    )
    # The event-total mean does not cross zero inside the tested range.
    assert summary[80.0]["mean_event_total_gain"] > 0.0


def test_enhancement_search_promotes_nothing():
    payload = _json("v46_enhance.json")
    assert payload["promoted"] == []
    summary = pd.read_csv(REPORTS / "v46_enhance_summary.csv")
    row = summary.set_index("controller")
    base_panel = row.loc["base_ref16_s4", "mean_event_gain_panel5"]
    base_comp = row.loc["base_ref16_s4", "mean_event_gain_complement9"]
    threshold = row.loc["thr627_s4"]
    assert threshold["mean_event_gain_panel5"] > 10 * base_panel
    assert threshold["mean_event_gain_complement9"] < -900.0
    assert threshold["min_event_gain_complement9"] < -23_000.0
    # The closest candidate improves the panel but loses on the complement.
    window = row.loc["window_85_5000_s4"]
    assert window["mean_event_gain_panel5"] > base_panel
    assert window["mean_event_gain_complement9"] < base_comp
    assert window["min_event_gain_complement9"] >= 0.0


def test_curvature_linear_is_the_panel_optimum():
    payload = _json("v46_curvature.json")
    assert payload["promoted"] == []
    summary = pd.read_csv(REPORTS / "v46_curvature_summary.csv").set_index(
        "controller"
    )
    panel_means = summary["mean_event_gain_panel5"]
    assert panel_means.loc["power_1"] == pytest.approx(101.134842, abs=1e-5)
    assert panel_means.loc["power_1"] == panel_means.max()
    # The complement prefers more conservative curves: a mean-tail tradeoff.
    assert (
        summary.loc["power_2", "mean_event_gain_complement9"]
        > summary.loc["power_1", "mean_event_gain_complement9"]
    )
    assert summary.loc["power_2", "mean_event_gain_panel5"] < 0.0


def test_boundary_cliff_and_pooled_optimum():
    payload = _json("v46_boundary.json")
    summary = pd.read_csv(REPORTS / "v46_boundary_summary.csv").set_index("slope")
    assert summary.loc[-4.0, "event_total_wins"] == 14
    assert summary.loc[-4.0, "panel5_min_gain"] > 0.0
    assert summary.loc[-4.5, "panel5_min_gain"] < -50.0
    assert summary.loc[-5.0, "panel5_min_gain"] == pytest.approx(-270.360, abs=0.01)
    assert summary["mean_event_total_gain"].idxmax() == -4.0
    assert payload["cliff"]["panel5"]["first_nonpositive_slope"] == -4.5
    assert payload["cliff"]["panel5"]["worst_event"] == (
        "v27_val_2025_06_long_highopp"
    )


def test_causal_selection_is_identification_not_learnability():
    payload = _json("v46_causal.json")
    feasible = payload["results"]["feasible"]
    counts = feasible["expanding_summary"]["selected_counts"]
    assert counts["slope-5.00"] == 10
    assert counts["slope-4.00"] == 1
    assert feasible["expanding_summary"]["mean_gain"] == pytest.approx(
        81.103567, abs=1e-5
    )
    assert feasible["expanding_summary"]["min_gain"] == pytest.approx(
        -270.359666, abs=1e-5
    )

    # The burn-in is a convention; from k=1 the selector picks -5.0 earlier
    # and the headline changes materially.
    k1 = feasible["expanding_min_train_1_summary"]
    assert k1["selected_counts"]["slope-5.00"] == 12
    assert k1["mean_gain"] == pytest.approx(101.706783, abs=1e-5)
    assert k1["wins"] == 12
    assert k1["min_gain"] == pytest.approx(-270.359666, abs=1e-5)

    # LOEO is retrospective, not causal.
    loeo_counts = feasible["loeo_summary"]["selected_counts"]
    assert loeo_counts["slope-4.00"] == 13
    assert loeo_counts["slope-5.00"] == 1
    assert feasible["loeo_summary"]["min_gain"] == pytest.approx(
        -270.359666, abs=1e-5
    )
    assert feasible["loeo_summary"]["causal"] is False
    assert payload["feasible_and_mean_identical"] is True
    assert payload["feasibility_constraint_binding"] is False

    # The family boundary determines the pre-cliff answer.
    families = payload["family_sensitivity"]
    assert families["fine"]["most_negative"] == -5.0
    assert families["cem_box"]["most_negative"] == -4.5
    assert families["coarse"]["most_negative"] == -4.0
    assert families["fine"]["expanding"]["1"]["mean_gain"] == pytest.approx(
        101.706783, abs=1e-5
    )
    assert families["cem_box"]["expanding"]["1"]["mean_gain"] == pytest.approx(
        108.7383, abs=1e-4
    )
    assert families["coarse"]["expanding"]["1"]["mean_gain"] == pytest.approx(
        115.4548, abs=1e-4
    )

    # Like-for-like decomposition: the burn-in accounts for 77.1% of the gap.
    decomp = payload["decomposition"]
    assert decomp["burn_in_fixed_gain"] == pytest.approx(713.944573, abs=1e-5)
    assert decomp["burn_in_share_of_gap"] == pytest.approx(0.771335, abs=1e-5)
    assert decomp["fixed_pre_cliff_mean"] == pytest.approx(112.835567, abs=1e-5)
    assert decomp["causal_pre_cliff_mean"] == pytest.approx(136.503036, abs=1e-5)
    assert decomp["fixed_incl_cliff_mean"] == pytest.approx(116.981954, abs=1e-5)
    assert decomp["causal_incl_cliff_mean"] == pytest.approx(95.816766, abs=1e-5)

    # Absolute cliff revenue, not an absolute 270 AUD loss.
    cliff = payload["cliff"]
    assert cliff["revenue"]["scalar_r16"] == pytest.approx(196701.958823, abs=1e-5)
    assert cliff["revenue"]["slope-5.00"] == pytest.approx(196431.599158, abs=1e-5)
    assert cliff["gain_vs_scalar"]["slope-5.00"] == pytest.approx(
        -270.359666, abs=1e-5
    )
    assert cliff["slope_minus5_pct_of_scalar"] == pytest.approx(
        -0.137446, abs=1e-6
    )

    # Day-level tail: -5.0 has a much worse CVaR95 than -4.0.
    day_risk = payload["day_risk"]
    assert day_risk["-4.0"]["negative_days"] == 18
    assert day_risk["-5.0"]["negative_days"] == 19
    assert day_risk["-4.0"]["cvar95_day_gain"] == pytest.approx(-11.322784, abs=1e-5)
    assert day_risk["-5.0"]["cvar95_day_gain"] == pytest.approx(-99.357663, abs=1e-5)
    paired = payload["paired_minus5_minus4"]
    assert paired["event_cluster_ci95"] == pytest.approx(
        [-11.239120, 4.314942], abs=1e-5
    )

    assert payload["fixed_slope_minus4"]["wins"] == 14
    assert payload["fixed_slope_minus4"]["mean_gain"] == pytest.approx(
        147.217599, abs=1e-5
    )
    assert payload["fixed_slope_minus4"]["informative_wins"] == 13
    assert payload["fixed_slope_minus4"]["informative_min_gain"] == pytest.approx(
        18.556257, abs=1e-5
    )


def test_continuous_cvar_certificate_supersedes_finite_only():
    payload = _json("v46_cvar_continuous.json")
    finite = payload["finite_certificate"]
    assert finite["t_exact_fraction"] == "382/21"
    assert finite["t"] == pytest.approx(382.0 / 21.0, abs=1e-6)

    cert = payload["continuous_certificate"]
    assert cert["valid"] is True
    assert cert["lower_bound"] == pytest.approx(24.7065155467, abs=1e-6)
    assert cert["upper_bound"] == pytest.approx(24.7065155772, abs=1e-6)
    assert cert["bracket_width"] < 1e-6
    assert cert["lower_bound"] > finite["t"] + 6.0
    assert cert["worst_energy"] == 4.0
    assert len(payload["variants"]) == 3
    assert payload["big_m_max_spread"] < 1e-9
    q = cert["worst_q"]
    assert q[1] == pytest.approx(0.57, abs=1e-6)
    assert q[2] == pytest.approx(4.43, abs=1e-6)
    assert q[5] == pytest.approx(5.0, abs=1e-6)

    # The exchange must expose the finite certificate's failure before it
    # certifies the continuous value.
    iterations = payload["iterations"]
    assert len(iterations) == 4
    assert iterations[0]["t"] == pytest.approx(382.0 / 21.0, abs=1e-6)
    assert iterations[0]["worst_gap"] == pytest.approx(25.824404745, abs=1e-6)

    # The previously claimed witness is not a violation at either V.
    claimed = payload["claimed_witness"]
    assert claimed["claimed_value"] == 315.09
    assert "invalid" in claimed["verdict"]
    assert claimed["gap_at_finite_V"]["4.0"] < -2000.0
    assert claimed["gap_at_continuous_V"]["4.0"] < -2000.0


def test_rule_reserve_piecewise_and_clipping():
    from v46_reserve_sweep import RULE, rule_reserve

    battery = SimpleNamespace(capacity_mwh=20.0)
    controller = {"_rule": dict(RULE)}
    values = {
        energy: rule_reserve(None, 0, energy, battery, controller)
        for energy in (0.0, 10.0, 16.0, 18.0, 20.0, 25.0)
    }
    assert values[0.0] == 16.0
    assert values[16.0] == 16.0
    assert values[18.0] == pytest.approx(8.0)
    assert values[20.0] == 0.0
    assert values[25.0] == 0.0


def test_paired_stats_separates_event_totals_from_event_day_means():
    from v46_reserve_sweep import paired_stats

    index = pd.MultiIndex.from_tuples(
        [("a", "d1"), ("a", "d2"), ("b", "d1"), ("b", "d2")],
        names=["event", "date"],
    )
    gains = pd.Series([1.0, 3.0, 2.0, 4.0], index=index)
    stats = paired_stats(gains, seed=1)
    assert stats["mean_day_gain"] == pytest.approx(2.5)
    assert stats["mean_event_day_gain"] == pytest.approx(2.5)
    assert stats["mean_event_total_gain"] == pytest.approx(5.0)
    # Event totals are 1+3=4 and 2+4=6, so the minimum is 4.
    assert stats["min_event_total_gain"] == pytest.approx(4.0)
    assert stats["event_total_wins"] == 2


def test_spike_metrics_on_a_synthetic_trajectory():
    from v46_audit import spike_metrics

    frame = pd.DataFrame(
        {
            "price": [100.0, 6000.0, 7000.0, 100.0],
            "energy_before_mwh": [18.0, 17.0, 0.0, 0.0],
            "energy_after_mwh": [18.0, 12.0, 0.0, 0.0],
            "discharge_mw": [0.0, 5.0, 5.0, 0.0],
            "charge_mw": [0.0, 0.0, 0.0, 0.0],
        }
    )
    metrics = spike_metrics(frame)
    assert metrics["spike_intervals"] == 2
    assert metrics["first_spike_energy_mwh"] == 17.0
    assert metrics["min_spike_energy_mwh"] == 0.0
    assert metrics["spike_intervals_soc_gt16"] == 1
    assert metrics["spike_intervals_at_empty"] == 1
    assert metrics["spike_intervals_max_discharge"] == 2
    # DT is a 5-minute interval, i.e. 1/12 hour: two 5 MW spike intervals.
    assert metrics["spike_discharge_mwh"] == pytest.approx(10.0 / 12.0)
