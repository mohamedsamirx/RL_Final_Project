import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from expert_opportunity_core import (
    branch_continued_score,
    branch_expected,
    chosen_gap,
    deterministic_sample_offsets,
    first_representative_groups,
    pairwise_equivalence,
    shaped_marked_value,
    summarize_strata,
    top_gap_concentration,
)


def test_sampling_is_stride_union_rare_offsets_and_predeclared_stop():
    p = np.zeros(30)
    q = np.zeros(30)
    p[3] = -1000
    q[21] = 100
    offsets, reasons = deterministic_sample_offsets(p, q, stop=24, stride=12)
    assert offsets == (0, 3, 12, 21)
    assert reasons[0] == ("stride",)
    assert reasons[3] == ("rare_energy_price",)
    assert reasons[12] == ("stride",)
    assert reasons[21] == ("rare_reserve_price",)
    assert 24 not in offsets


def test_sample_rejects_invalid_dimensions_or_limits():
    with pytest.raises(ValueError):
        deterministic_sample_offsets([1, 2], [1], stop=1)
    with pytest.raises(ValueError):
        deterministic_sample_offsets([1, 2], [1, 2], stop=3)


def test_first_representative_grouping_is_intentionally_nontransitive():
    tol = 1e-7
    labels, reps = first_representative_groups([[0.0], [.75*tol], [1.5*tol]], tol)
    assert labels.tolist() == [0, 0, 1]
    assert reps.shape == (2, 1)


def test_pairwise_equivalence_has_six_pairs_for_four_actions():
    rows = pairwise_equivalence("s0", ["a", "b", "c", "d"],
                                np.eye(4), "controls")
    assert len(rows) == 6
    assert all(row["sample_id"] == "s0" and row["action_kind"] == "controls" for row in rows)
    assert all(not row["equivalent"] for row in rows)


def test_branch_expected_uses_exact_two_outcome_probability():
    result = branch_expected(np.array([10., 20.]), np.array([30., 40.]), .25)
    np.testing.assert_allclose(result, [15., 25.])
    with pytest.raises(ValueError):
        branch_expected([1], [2, 3], .5)


def test_marked_and_shaped_values_match_telescoping_reward_units():
    marked, shaped = shaped_marked_value(12., 4., 2., 3., 10., 100.)
    assert marked == pytest.approx(22.)
    assert shaped == pytest.approx(.18)


def test_frozen_continuation_is_one_expected_backup_in_scaled_units():
    score = branch_continued_score(.1, 1., .3, 2., .25)
    assert score == pytest.approx(1.4)


def test_chosen_gap_and_top_gap_concentration():
    assert chosen_gap([1., 4., 2., 3.], 2) == pytest.approx(2.)
    result = top_gap_concentration([4., 3., 2., 1.], fractions=(.25, .5, 1.))
    assert [row["top_state_count"] for row in result] == [1, 2, 4]
    assert [row["share_of_sample_gap_sum"] for row in result] == pytest.approx([.4, .7, 1.])
    with pytest.raises(ValueError):
        chosen_gap([1., 2.], 0)


def test_strata_summary_is_overlapping_and_reports_empty_strata():
    data = pd.DataFrame([
        dict(low_soc=True, high_soc=False, energy_spike=True, reserve_price_high=False,
             selected_reserve=True, metric=2.),
        dict(low_soc=False, high_soc=False, energy_spike=False, reserve_price_high=True,
             selected_reserve=False, metric=4.),
    ])
    summary = summarize_strata(data, ["metric"])
    all_row = summary[(summary.stratum == "all_sample_states")].iloc[0]
    assert all_row.state_count == 2
    assert all_row["mean"] == pytest.approx(3.)
    empty = summary[(summary.stratum == "high_soc")]
    assert empty.iloc[0].state_count == 0
