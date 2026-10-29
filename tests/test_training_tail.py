import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from training_tail_core import (  # noqa: E402
    origin_table,
    stratified_summary,
    summarize_origins,
    summarize_values,
    weighted_mean,
    weighted_median,
)


def test_weighted_mean_uses_inverse_inclusion_weights():
    assert weighted_mean([1.0, 2.0, 100.0], [1.0, 2.0, 0.0]) == pytest.approx(5.0 / 3.0)
    assert np.isnan(weighted_mean([], []))


def test_weighted_median_is_step_at_half_cumulative_weight():
    assert weighted_median([1.0, 10.0, 100.0], [1.0, 1.0, 1.0]) == 10.0
    assert weighted_median([1.0, 10.0, 100.0], [1.0, 3.0, 1.0]) == 10.0


def test_origin_table_keeps_soc_grid_inside_one_origin():
    states = pd.DataFrame(
        dict(
            week=["w"] * 4,
            decision_index=[100, 100, 200, 200],
            timestamp=["a", "a", "b", "b"],
            weight=[12.0, 12.0, 1.0, 1.0],
            energy_mwh=[0.0, 20.0, 0.0, 20.0],
            rare=[False, False, True, True],
            energy_spike=[False, False, True, True],
            reserve_price_high=[False, False, False, False],
            shortfall_aud=[0.0, 2.0, 0.5, 0.5],
            correction_span_aud=[1.0, 3.0, 0.0, 0.0],
            joint_gap_aud=[0.0, 0.0, 0.0, 0.0],
            disjoint=[False, True, False, False],
            material=[False, True, False, False],
            prefix_disjoint=[False, False, False, False],
            distinct_controls=[True, True, False, False],
        )
    )
    table = origin_table(states)
    assert len(table) == 2
    first = table.iloc[0]
    assert first.soc_states == 2
    assert first.weight == 12.0
    assert first.mean_shortfall_aud == 1.0
    assert first.any_material
    assert first.material_soc_states == 1
    assert first.max_shortfall_aud == 2.0
    second = table.iloc[1]
    assert second.rare and second.energy_spike
    assert not second.any_material


def test_origin_presence_weighting_does_not_count_soc_cells_as_origins():
    origins = pd.DataFrame(
        dict(
            weight=[12.0, 1.0, 1.0],
            any_disjoint=[False, True, False],
            any_material=[True, False, False],
            any_prefix_disjoint=[False, False, False],
            any_distinct_controls=[True, True, False],
        )
    )
    result = summarize_origins(origins).set_index("property")
    assert result.loc["any_material", "origins"] == 1
    assert result.loc["any_material", "origin_fraction"] == pytest.approx(1 / 3)
    assert result.loc["any_material", "weighted_fraction"] == pytest.approx(12 / 14)
    assert result.loc["any_disjoint", "weighted_fraction"] == pytest.approx(1 / 14)


def test_summarize_values_reports_raw_and_weighted_means():
    frame = pd.DataFrame(
        dict(
            weight=[1.0, 3.0],
            shortfall_aud=[1.0, 3.0],
            correction_span_aud=[0.0, 2.0],
            joint_gap_aud=[0.0, 1.0],
        )
    )
    result = summarize_values(
        frame, value_columns=("shortfall_aud", "correction_span_aud", "joint_gap_aud")
    ).set_index("metric")
    assert result.loc["shortfall_aud", "raw_mean"] == 2.0
    assert result.loc["shortfall_aud", "weighted_mean"] == 2.5
    assert result.loc["shortfall_aud", "over_one_aud"] == 1


def test_stratified_summary_uses_origin_ids_not_state_rows():
    states = pd.DataFrame(
        dict(
            week=["w", "w"],
            decision_index=[1, 1],
            weight=[2.0, 2.0],
            shortfall_aud=[0.0, 2.0],
            correction_span_aud=[0.0, 1.0],
            joint_gap_aud=[0.0, 0.0],
            material=[False, True],
            disjoint=[False, False],
        )
    )
    origins = pd.DataFrame(
        dict(
            week=["w"],
            decision_index=[1],
            weight=[2.0],
            rare=[False],
            energy_spike=[False],
            reserve_price_high=[False],
            any_material=[True],
        )
    )
    result = stratified_summary(
        states, origins, {"all": np.ones(len(states), dtype=bool)}
    ).iloc[0]
    assert result.origins == 1
    assert result.state_occurrences == 2
    assert result.weighted_material_origin_fraction == 1.0
    assert result.weighted_mean_shortfall_aud == 1.0
