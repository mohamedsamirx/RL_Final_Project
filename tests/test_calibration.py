import numpy as np
import pandas as pd
import pytest
from solar_bidding.calibration import MaturedResidualEnsemble, ensemble_crps


def frame():
    t = np.arange(1500)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01", periods=len(t), freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": 100 * np.sin(t / 20),
            "RAISE6SECRRP": np.ones(len(t)),
            "solar_mw": np.maximum(np.sin(t / 50), 0) * 20,
        }
    )


def test_eight_member_quantile_convention_has_known_uniform_coverage_bias():
    rng = np.random.default_rng(42)
    samples = rng.uniform(size=(100000, 8))
    truth = rng.uniform(size=100000)
    for method, expected in [("linear", 7 * 0.75 / 9), ("weibull", 0.75)]:
        lo, hi = np.quantile(samples, [0.125, 0.875], axis=1, method=method)
        coverage = np.mean((truth >= lo) & (truth <= hi))
        assert abs(coverage - expected) < 0.004


def test_empirical_crps_known_cases():
    assert ensemble_crps(np.array([[0.0], [2.0]]), np.array([1.0]))[0] == pytest.approx(
        0.5
    )
    assert ensemble_crps(np.array([[1.0]]), np.array([3.0]))[0] == pytest.approx(2.0)


def test_rolling_paths_use_only_completely_matured_errors():
    f = frame()
    m = MaturedResidualEnsemble(horizon=12, scenarios=4, stride=2).fit(f, 600, 850)
    p = m.point_cube(f, 900, 901)[0]
    m.paths(p, 900, f.timestamp.iloc[900])
    row = m.trace[-1]
    assert row["latest_target_index"] < 900
    assert row["pool_max_origin"] + 12 <= 900
    assert row["pool_max_origin"] > m.origins.max()


def test_future_mutations_do_not_change_rolling_or_ecc_scenarios():
    for variant in ["rolling", "ecc"]:
        original = frame()
        changed = original.copy()
        changed.loc[900:, ["RRP", "solar_mw"]] = 999999
        a = MaturedResidualEnsemble(
            horizon=12, scenarios=4, stride=2, variant=variant
        ).fit(original, 600, 850)
        b = MaturedResidualEnsemble(
            horizon=12, scenarios=4, stride=2, variant=variant
        ).fit(changed, 600, 850)
        p = a.point_cube(original, 900, 901)[0]
        q = b.point_cube(changed, 900, 901)[0]
        x, _ = a.paths(p, 900, original.timestamp.iloc[900])
        y, _ = b.paths(q, 900, changed.timestamp.iloc[900])
        np.testing.assert_allclose(x, y)


def test_cached_future_records_cannot_leak_into_earlier_replay():
    f = frame()
    m = MaturedResidualEnsemble(horizon=12, scenarios=4, stride=2).fit(f, 600, 850)
    point = m.point_cube(f, 900, 1201)
    before, _ = m.paths(point[0], 900, f.timestamp.iloc[900])
    m.paths(point[-1], 1200, f.timestamp.iloc[1200])
    after, _ = m.paths(point[0], 900, f.timestamp.iloc[900])
    np.testing.assert_allclose(before, after)
    assert m.trace[-1]["latest_target_index"] < 900


def test_ecc_quantiles_and_template_ranks_before_solar_clipping():
    f = frame()
    m = MaturedResidualEnsemble(horizon=12, scenarios=4, stride=2, variant="ecc").fit(
        f, 600, 850
    )
    p = m.point_cube(f, 900, 901)[0]
    origins, bank = m.pool(900, f.timestamp.iloc[900])
    paths, selected = m.paths(p, 900, f.timestamp.iloc[900])
    quantiles = np.quantile(bank, np.arange(1, 5) / 5, axis=0)
    np.testing.assert_allclose(
        np.sort(paths[:, :, 0] - p[None, :, 0], axis=0), quantiles[:, :, 0]
    )
    template = bank[[np.flatnonzero(origins == o)[0] for o in selected]]
    np.testing.assert_array_equal(
        np.argsort(template[:, :, 0], axis=0), np.argsort(paths[:, :, 0], axis=0)
    )


def test_rolling_window_excludes_old_origins_even_if_cached():
    f = frame()
    m = MaturedResidualEnsemble(horizon=12, scenarios=4, stride=2, window_days=1).fit(
        f, 600, 850
    )
    origins, _ = m.pool(1200, f.timestamp.iloc[1200])
    assert origins.min() >= 1200 - 288
    assert origins.max() + 12 <= 1200


def test_crps_matches_independent_sorted_ensemble_formula():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 20))
    y = rng.normal(size=20)
    ordered = np.sort(x, axis=0)
    weights = (2 * np.arange(1, 9) - 8 - 1)[:, None]
    expected = np.abs(x - y).mean(axis=0) - (weights * ordered).sum(axis=0) / 64
    np.testing.assert_allclose(ensemble_crps(x, y), expected, atol=1e-12)
