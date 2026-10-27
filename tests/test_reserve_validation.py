"""Guard causal forecast variants, exact cache identities and activation aliases."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reserve_validation_core import Planner, activation_paths, issue_for
from run_reserve_validation import simulate
from solar_bidding.model import Battery


def test_forecast_variant_changes_only_reserve_without_mutating_cache():
    points = np.array([[[100.0, 900.0, 2.0], [110.0, 800.0, 3.0]]])
    original = points.copy()
    issued = issue_for(points, np.array([0.38]), 0, "persistence")
    np.testing.assert_array_equal(issued[:, 1], [0.38, 0.38])
    np.testing.assert_array_equal(issued[:, [0, 2]], points[0, :, [0, 2]].T)
    np.testing.assert_array_equal(points, original)
    with pytest.raises(ValueError):
        issue_for(points, np.array([0.38]), 0, "oracle")


def test_exact_cache_separates_soc_forecast_and_reserve_limit():
    points = np.array([[[100.0, 200.0, 0.0]]])
    planner = Planner(Battery(), points, np.array([0.38]), 1, 80.0)
    a, identity, hit = planner.query(1, 5.0, 4.0, "original")
    assert not hit
    a[0] = 1234  # Caller mutations must never pollute a cached first control.
    again, same, reused = planner.query(1, 5.0, 4.0, "original")
    assert reused and same == identity and again[0] != 1234
    planner.query(1, np.nextafter(5.0, 6.0), 4.0, "original")
    planner.query(1, 5.0, 0.0, "original")
    planner.query(1, 5.0, 4.0, "persistence")
    assert len(planner.rows) == 4
    assert planner.rows[0]["forecast_q"] == 200.0
    assert planner.rows[3]["forecast_q"] == 0.38
    assert planner.rows[0]["energy_hex"] != planner.rows[1]["energy_hex"]


def test_request_streams_repeat_but_change_with_window():
    c = dict(
        activation_seeds=[1701, 1702, 1703],
        activation_seed_salt=20261026,
        activation_probability=1 / 96,
    )
    paths = activation_paths(2016, c, 1)
    same = activation_paths(2016, c, 1)
    other = activation_paths(2016, c, 2)
    for case in paths:
        np.testing.assert_array_equal(paths[case], same[case])
        assert set(np.unique(paths[case])) <= {0.0, 1.0}
    assert paths["none"].sum() == 0
    assert not np.array_equal(paths["iid_1701"], other["iid_1701"])
    assert not np.array_equal(paths["iid_1701"], paths["iid_1702"])


def test_zero_reserve_activation_alias_preserves_all_physical_cash_outputs():
    frame = pd.DataFrame(
        dict(
            timestamp=pd.date_range(
                "2025-01-01", periods=3, freq="5min", tz="Etc/GMT-10"
            ),
            RRP=[100.0, 120.0, 150.0],
            RAISE6SECRRP=[0.38, 10.0, 20.0],
            solar_mw=[0.0, 0.0, 0.0],
        )
    )
    points = np.array([[[110.0, 50.0, 0.0]], [[120.0, 60.0, 0.0]]])
    planner = Planner(Battery(), points, np.array([0.38, 10.0]), 1, 80.0)
    c = dict(activation_probability=1 / 96)
    none = simulate(frame, c, planner, "energy_only", "none", np.zeros(2), 80.0)
    full = simulate(frame, c, planner, "energy_only", "full", np.ones(2), 80.0)
    for col in none[0].columns:
        if col not in ["timestamp", "activation_fraction"]:
            np.testing.assert_allclose(none[0][col], full[0][col])
    assert full[0].activation_fraction.sum() == 2
    assert full[4]["requested_full_intervals"] == 2
    assert full[4]["net_value_aud"] == pytest.approx(none[4]["net_value_aud"])
    assert full[2].cache_hit.all()
    assert len(planner.rows) == 2
