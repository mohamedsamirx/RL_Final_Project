"""V49: corrected boundary, effective equivalence, tail decomposition, and advantage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/v49"
sys.path.insert(0, str(ROOT / "scripts"))
from v49_inverse_common import (  # noqa: E402
    cvar_projection,
    cvar_subgradient_valid,
    cvar_value,
    cvar_weights,
    supporting_lines,
    value_at,
)


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def test_effective_constraint_equivalence() -> None:
    payload = _json("v49_equivalence.json")
    assert payload["delta_mwh"] == pytest.approx(0.43920675745948756, abs=1e-12)
    assert payload["scalar_redundant_at"] == pytest.approx(
        16.439206757459488, abs=1e-12
    )
    assert payload["v46_redundant_at"] == pytest.approx(
        16.087841351491896, abs=1e-12
    )
    assert payload["max_effective_difference_vs_scalar"] == pytest.approx(
        0.35136540596759, abs=1e-12
    )
    assert payload["v46_constant_crossing"] == pytest.approx(16.05, abs=1e-9)
    assert payload["v46_constant_rejoin"] == pytest.approx(
        16.23920675745949, abs=1e-9
    )
    assert payload["matched_state"]["outside_bid_differences"] == 0
    assert payload["matched_state"]["boundary_bid_differences"] == 1294
    assert payload["matched_state"]["boundary_states"] == 1294

    table = {row["energy"]: row for row in payload["allowance_table"]}
    assert table[16.05]["v46_rule"] == pytest.approx(0.25, abs=1e-9)
    assert table[16.05]["const_15.80"] == pytest.approx(0.25, abs=1e-9)
    assert table[15.90]["const_15.80"] == pytest.approx(0.10, abs=1e-9)
    assert table[16.20]["v46_rule"] == pytest.approx(
        0.43920675745948756, abs=1e-9
    )
    assert table[16.20]["const_15.80"] == pytest.approx(0.40, abs=1e-9)

    equivalent = {
        (pair["left"], pair["right"])
        for pair in payload["pairwise_equivalence"]
        if pair["equivalent"]
    }
    assert ("v46_rule", "local_s4") in equivalent
    assert ("v46_rule", "scalar_r16") not in equivalent
    assert ("v46_rule", "const_15.80") not in equivalent


def test_spike_decomposition_attributes_loss_to_later_spike() -> None:
    payload = _json("v49_spike_decomposition.json")
    assert payload["base_event"] == "v27_val_2025_06_long_highopp"
    assert payload["delay_intervals"] == 288
    for row in payload["decompositions"]:
        group = row["by_group"]
        assert group["inserted_spike"] == pytest.approx(0.0, abs=1e-9)
        assert group["other_spikes"] == pytest.approx(-1792.614194, abs=1e-5)
        assert group["non_spikes"] == pytest.approx(174.918157, abs=1e-5)
        assert group["terminal_adjustment"] == pytest.approx(-18.631153, abs=1e-5)
        assert group["total"] == pytest.approx(-1636.327190, abs=1e-5)
        assert row["inserted_scalar_discharge_mw"] == pytest.approx(5.0, abs=1e-9)
        assert row["inserted_rule_discharge_mw"] == pytest.approx(5.0, abs=1e-9)
    worst = payload["decompositions"][0]["top_negative_noninserted"][0]
    assert worst["t"] == 832
    assert worst["price"] == pytest.approx(10031.32264, abs=1e-4)
    assert worst["delta_reward"] == pytest.approx(-1792.614194, abs=1e-5)
    assert worst["scalar_discharge"] == pytest.approx(2.146560, abs=1e-5)
    assert worst["rule_discharge"] == 0.0


def test_boundary_bids_are_nonrepresentable_in_the_reduced_class() -> None:
    payload = _json("v49_representability.json")
    assert payload["n_tested"] == 3
    assert payload["n_nonrepresentable"] == 3
    assert payload["n_representable"] == 0
    slacks = {
        row["event"]: row["slack"] for row in payload["results"]
    }
    assert slacks["v27_val_2024_02_cluster"] == pytest.approx(17.577057, abs=1e-5)
    assert slacks["v27_val_2024_11_long"] == pytest.approx(10.223139, abs=1e-5)
    assert slacks["v27_val_2025_04_short"] == pytest.approx(6.558170, abs=1e-5)
    assert all(not row["representable"] for row in payload["results"])


def test_single_state_supporting_hyperplane_certificate() -> None:
    full = _json("v49_representability_full.json")
    assert full["n_representable"] == 3
    assert full["n_forward_verified"] == 3
    assert full["n_verified_representable"] == 3
    assert full["n_unconverged"] == 0
    assert full["max_objective_regret"] < 1e-4
    for row in full["results"]:
        assert row["status"] == "representable"
        assert row["slack"] == pytest.approx(0.0, abs=1e-6)
        assert row["cvar_converged"] is True
        assert row["cvar_weights_valid"] is True
        assert row["forward_verified"] is True
        assert row["verified_representable"] is True
        check = row["forward_check"]
        assert check["match"] is True
        assert check["objective_match"] is True
        assert check["max_abs_q_difference"] < 1e-6
        assert abs(check["objective_regret_aud"]) < 1e-4


def test_flat_left_extension_corrupts_the_reconstruction() -> None:
    full = _json("v49_representability_full.json")
    row = full["results"][0]
    points = np.asarray(row["points"], dtype=float)
    values = np.asarray(row["v_values"], dtype=float)
    slopes = []
    intercepts = []
    for j in range(len(points) - 1):
        slope = (values[j + 1] - values[j]) / (points[j + 1] - points[j])
        slopes.append(float(slope))
        intercepts.append(float(values[j] - slope * points[j]))
    old_slopes = [0.0] + slopes + [0.0]
    old_intercepts = [float(values[0])] + intercepts + [float(values[-1])]
    old_value = value_at(points, old_slopes, old_intercepts)
    # The flat left line is the minimum everywhere above the first knot.
    assert np.max(np.abs(old_value - values)) > 10.0
    assert old_value[1] == pytest.approx(values[0], abs=1e-9)

    post = np.asarray(row["post"], dtype=float)
    gradients = np.asarray(row["g_values"], dtype=float)
    new_slopes, new_intercepts = supporting_lines(
        points, values, post, gradients
    )
    new_value = value_at(points, new_slopes, new_intercepts)
    assert np.max(np.abs(new_value - values)) < 1e-7
    full = _json("v49_representability_full.json")
    for row in full["results"]:
        points = np.asarray(row["points"], dtype=float)
        values = np.asarray(row["v_values"], dtype=float)
        post = np.asarray(row["post"], dtype=float)
        gradients = np.asarray(row["g_values"], dtype=float)
        slopes, intercepts = supporting_lines(points, values, post, gradients)
        reconstructed = value_at(points, slopes, intercepts)
        assert np.max(np.abs(reconstructed - values)) < 1e-7
        assert np.all(np.diff(values) >= -1e-8)
        segment_slopes = np.diff(values) / np.diff(points)
        assert np.all(np.diff(segment_slopes) <= 1e-6)


def test_cvar_subgradient_membership_and_projection() -> None:
    payoffs = np.linspace(-10.0, 10.0, 52)
    weights = cvar_weights(payoffs)
    assert cvar_subgradient_valid(weights, payoffs)
    assert float(weights @ payoffs) == pytest.approx(
        cvar_value(payoffs), abs=1e-9
    )

    invalid = weights.copy()
    worst = int(np.argmin(payoffs))
    best = int(np.argmax(payoffs))
    invalid[worst] = 0.0
    invalid[best] += float(weights[worst])
    assert not cvar_subgradient_valid(invalid, payoffs)

    projected = cvar_projection(invalid, payoffs)
    assert projected is not None
    assert cvar_subgradient_valid(projected, payoffs)


def test_forward_objective_accounting_matches_the_inverse_payoff() -> None:
    full = _json("v49_representability_full.json")
    for row in full["results"]:
        check = row["forward_check"]
        assert check["forward_objective_aud"] is not None
        assert check["objective_regret_aud"] == pytest.approx(
            check["forward_objective_aud"]
            - check["target_objective_aud"],
            abs=1e-9,
        )


def test_controlled_joint_three_state_test_is_nonrepresentable_when_converged() -> None:
    joint = _json("v49_representability_joint.json")
    assert joint["n_tests"] == 18
    assert joint["n_joint_representable"] == 0
    assert joint["n_joint_nonrepresentable"] == 13
    assert joint["n_unconverged"] == 5
    assert joint["n_converged"] == 13
    rows = {
        (row["event"], row["slope_cap"]): row for row in joint["rows"]
    }
    assert rows[("v27_val_2024_02_cluster", 150.0)]["slack"] == pytest.approx(
        7.170349, abs=1e-5
    )
    assert rows[("v27_val_2024_02_cluster", None)]["slack"] == pytest.approx(
        4.001699, abs=1e-5
    )
    assert rows[("v27_val_2024_11_long", None)]["slack"] == pytest.approx(
        2.422334, abs=1e-5
    )
    assert rows[("v27_val_2025_04_short", None)]["slack"] > 1.0
    for row in joint["rows"]:
        assert row["status"] in {
            "joint_nonrepresentable",
            "joint_unconverged_subgradient",
        }
        assert row["cvar_consistent"] is row["cvar_converged"]
        if row["status"] == "joint_nonrepresentable":
            assert row["cvar_converged"] is True
            assert row["cvar_weights_valid"] is True
            assert row["slack"] > 1e-4
        else:
            assert row["cvar_converged"] is False
            assert row["cvar_weights_valid"] is False


def test_joint_nonrepresentability_is_robust_across_initializations() -> None:
    payload = _json("v49_representability_joint_robust.json")
    assert payload["n_tests"] == 63
    assert payload["n_joint_representable"] == 0
    assert payload["n_joint_nonrepresentable"] == 49
    assert payload["n_unconverged"] == 14
    assert payload["n_converged"] == 49
    assert payload["n_converged_nonrepresentable"] == 49
    assert payload["initializations"] == [
        "hand",
        "zero",
        "constant_100",
        "linear_50",
        "linear_100",
        "linear_150",
        "linear_500",
    ]
    for row in payload["rows"]:
        assert row["status"] in {
            "joint_nonrepresentable",
            "joint_unconverged_subgradient",
        }
        assert row["cvar_consistent"] is row["cvar_converged"]
        assert row["slack"] > 1.0
        if row["status"] == "joint_nonrepresentable":
            assert row["cvar_converged"] is True
        else:
            assert row["cvar_converged"] is False


def test_implementability_and_profitability_are_separate() -> None:
    full = _json("v49_representability_full.json")
    joint = _json("v49_representability_joint.json")
    advantage = _json("v49_advantage.json")
    adv = {
        (row["event"], row["t"]): row["advantage_aud"]
        for row in advantage["results"]
    }
    # The single-state certificates are forward-verified, but the controlled
    # joint three-state test has no representable case and several unconverged
    # fixed-weight runs. The economic signs still differ across the states.
    states = [
        ("v27_val_2024_02_cluster", 516),
        ("v27_val_2024_11_long", 2216),
        ("v27_val_2025_04_short", 1073),
    ]
    for event, t in states:
        assert any(
            row["event"] == event and row["t"] == t
            and row["forward_verified"] is True
            for row in full["results"]
        )
    assert joint["n_joint_representable"] == 0
    assert joint["n_joint_nonrepresentable"] > 0
    assert joint["n_unconverged"] > 0
    assert adv[("v27_val_2024_02_cluster", 516)] > 0.0
    assert adv[("v27_val_2024_11_long", 2216)] < 0.0
    assert adv[("v27_val_2025_04_short", 1073)] > 0.0


def test_counterfactual_advantage_is_not_ranked_by_shadow() -> None:
    payload = _json("v49_advantage.json")
    assert payload["selection_mode"] == "cleared-action scan"
    assert payload["action_states_total"] == 100
    assert payload["states"] == 28
    assert payload["action_differs_states"] == 28
    assert payload["mean_advantage"] == pytest.approx(61.906844, abs=1e-5)
    assert payload["median_advantage"] == pytest.approx(32.409324, abs=1e-5)
    assert payload["min_advantage"] == pytest.approx(-584.502035, abs=1e-5)
    assert payload["max_advantage"] == pytest.approx(833.907463, abs=1e-5)
    assert payload["positive_advantage"] == 21
    assert payload["negative_advantage"] == 7
    assert payload["mean_shadow"] == pytest.approx(67.695910, abs=1e-5)
    assert payload["spearman_shadow_advantage"] == pytest.approx(
        -0.0977145, abs=1e-5
    )
    assert payload["pearson_shadow_advantage"] == pytest.approx(
        0.329793, abs=1e-5
    )
    assert payload["confusion"]["shadow_pos_adv_pos"] == 21
    assert payload["confusion"]["shadow_pos_adv_neg"] == 7

    frame = pd.read_csv(REPORTS / "v49_advantage.csv")
    assert len(frame) == 28
    cluster = frame[frame.event == "v27_val_2024_02_cluster"].set_index("t")
    assert cluster.loc[443, "scalar_shadow"] == pytest.approx(72.087955, abs=1e-5)
    assert cluster.loc[443, "advantage_aud"] == pytest.approx(-584.502035, abs=1e-5)
    assert cluster.loc[516, "scalar_shadow"] == pytest.approx(172.631789, abs=1e-5)
    assert cluster.loc[516, "advantage_aud"] == pytest.approx(833.907463, abs=1e-5)
    assert (frame.action_differs.astype(bool)).all()
