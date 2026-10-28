import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from policy_tail_core import (  # noqa: E402
    expected_branch_score,
    marked_total,
    winner_set,
    winner_set_shortfall,
    suffix_cache_key,
    concentration_top5,
)
from run_policy_tail import TailSimulator, summarize  # noqa: E402
from solar_bidding.model import Battery  # noqa: E402


def test_expected_branch_score_weights_only_explicit_current_branches():
    np.testing.assert_allclose(expected_branch_score([10, 20], [30, 40], 1/96),
                               [10+20/96, 20+20/96])
    with pytest.raises(ValueError):
        expected_branch_score([1], [1, 2], .5)


def test_marked_total_uses_endpoint_soc_against_starting_soc():
    assert marked_total(100., 10., 12., 50.) == pytest.approx(200.)


def test_tie_winner_set_includes_every_candidate_within_aud_tolerance():
    scores = [10., 10.-.5e-6, 9., 8.]
    assert winner_set(scores) == (0, 1)


def test_rank_miss_uses_best_tail_candidate_inside_reference_tie_set():
    x = winner_set_shortfall([5., 5.-.5e-6, 0., 0.], [2., 4., 8., 1.])
    assert x["reference_winner_indices"] == (0, 1)
    assert x["continuation_winner_indices"] == (2,)
    assert x["winner_sets_disjoint"]
    assert x["continuation_best_minus_reference_winner_set_aud"] == pytest.approx(4.)
    assert x["materially_costly"]


def test_shortfall_under_one_aud_is_not_material():
    x = winner_set_shortfall([1., 0., 0., 0.], [0.4, 1., 0., 0.])
    assert not x["materially_costly"]


def test_suffix_cache_key_is_exact_in_soc_path_and_endpoint():
    key = suffix_cache_key(10, 2.5, 1701, 33)
    assert key == (10, float(2.5).hex(), 1701, 33, "joint_nominal", "original")
    assert key != suffix_cache_key(10, np.nextafter(2.5, 3.), 1701, 33)
    assert key != suffix_cache_key(10, 2.5, 1702, 33)
    assert key != suffix_cache_key(10, 2.5, 1701, 34)


def test_top_five_concentration_is_descriptive_and_nonnegative():
    result = concentration_top5([4., 3., 2., 1.])
    assert result["top_count"] == 1
    assert result["top_share"] == pytest.approx(.4)
    assert "not weekly recoverable" in result["interpretation"]
    with pytest.raises(ValueError):
        concentration_top5([])


class FakePlanner:
    def __init__(self, battery):
        self.b = battery
        self.start = 0
        self.cache = {}
        self.rows = []
        self.frozen_v5_bank_rows = 0

    def query(self, t, energy, reserve_limit, variant):
        key = (int(t), float(energy).hex(), float(reserve_limit).hex(), variant)
        if key in self.cache:
            action, solve_id = self.cache[key]
            return action.copy(), solve_id, True
        action = np.asarray([1., 0., 0., energy+self.b.eta_charge/12, 1., 0.])
        solve_id = len(self.rows)
        self.rows.append({"solve_id": solve_id})
        self.cache[key] = (action, solve_id)
        return action.copy(), solve_id, False


def test_fixed_joint_tail_length_prefix_terminal_state_and_exact_cache():
    battery = Battery(power_mw=10., capacity_mwh=20., initial_mwh=10.,
                      eta_charge=.95, eta_discharge=.95, degradation_aud_mwh=1.,
                      connection_mw=15., reserve_duration_h=1/12)
    frame = pd.DataFrame(dict(
        timestamp=[f"t{i}" for i in range(24)], RRP=[12.]*24,
        RAISE6SECRRP=[1.]*24, solar_mw=[0.]*24))
    paths = pd.DataFrame({"iid_1701": np.zeros(24), "iid_1702": np.zeros(24)})
    planner = FakePlanner(battery)
    tail = TailSimulator(frame, paths, planner, battery, start=0, end_index=23,
                         output_folder=Path("."))
    result, hit = tail.suffix(1, 10., 1701, 23)
    assert not hit
    assert result.intervals == 23
    assert result.cash_to_end == pytest.approx(-23*13/12)
    assert result.prefix_cash[11] == pytest.approx(-11*13/12)
    assert result.prefix_soc[11] == pytest.approx(10+11*.95/12)
    assert result.endpoint_soc == pytest.approx(10+23*.95/12)
    assert len(planner.rows) == 23
    same, hit = tail.suffix(1, 10., 1701, 23)
    assert hit and same == result and len(planner.rows) == 23
    other_path, hit = tail.suffix(1, 10., 1702, 23)
    assert not hit and len(planner.rows) == 23
    assert len(tail.memo) == len(tail.steps) == 46
    assert other_path.cash_to_end == pytest.approx(result.cash_to_end)
    assert other_path.endpoint_soc == pytest.approx(result.endpoint_soc)
    assert other_path.tail_id != result.tail_id
    assert len(planner.rows) == 23  # planner action is path-independent at the same exact state


def test_summary_smoke_uses_actual_columns_and_keeps_empty_strata_missing(tmp_path):
    states = pd.DataFrame([dict(
        trajectory_seed=42, activation_seed=1701,
        tail24_gap_to_old_fqi_selected_aud=0.5,
        tail24_gap_to_advantage_selected_aud=0.4,
        tail24_gap_to_joint_aud=1.2,
        mark_best_set_tail_shortfall24_aud=0.0,
        fqi_best_set_tail_shortfall24_aud=0.1,
        adv_best_set_tail_shortfall24_aud=0.2,
        expected_tail_correction_span_aud=2.0,
        tail12_gap_to_old_fqi_selected_aud=0.3,
        materially_costly_mark_miss24=False,
        mark_vs_tail24_disjoint=False,
        tail12_vs_tail24_winner_sets_disjoint=False,
        low_soc=False, high_soc=False, energy_spike=False,
        reserve_price_high=False, selected_reserve=False,
    )])
    tail = SimpleNamespace(steps=[], memo={}, memo_hits=0,
                           planner=SimpleNamespace(rows=[]))
    result = summarize([], [], states, tail, {}, tmp_path)
    assert result["material_rank_miss_count"] == 0
    assert result["mark_vs_tail_winner_set_disjoint_fraction"] == 0.0
    assert result["tail12_vs_tail24_winner_set_disjoint_fraction"] == 0.0
    strata = pd.read_csv(tmp_path/"strata_summary.csv")
    no_low = strata[(strata.stratum=="low_soc") &
                    (strata.metric=="tail24_gap_to_old_fqi_selected_aud")].iloc[0]
    assert no_low.state_count == 0
    assert pd.isna(no_low["mean"])
