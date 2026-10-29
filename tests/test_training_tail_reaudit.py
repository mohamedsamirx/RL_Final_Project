"""Regression for a material mid-SOC cell outside a low-SOC stratum."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_training_tail_dependencies import stratum_origin_semantics  # noqa: E402


def test_origin_materiality_inside_stratum_differs_from_full_grid():
    states = pd.DataFrame(
        dict(
            week=["a", "a", "b", "b"],
            decision_index=[1, 1, 1, 1],
            energy_mwh=[0.0, 10.0, 0.0, 10.0],
            material=[False, True, True, False],
            weight=[12.0, 12.0, 1.0, 1.0],
        )
    )
    row = stratum_origin_semantics(
        states,
        {
            "low": states.energy_mwh.to_numpy() <= 1,
        },
    ).iloc[0]
    assert row.origins == 2  # Same local decision index, different weeks.
    assert row.origin_weight_denominator == 13
    assert row.legacy_any_soc_material_origin_fraction == 1
    assert row.within_stratum_material_origin_fraction == pytest.approx(1 / 13)
