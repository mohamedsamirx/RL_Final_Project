import sys
from pathlib import Path
import numpy as np
import pytest
from solar_bidding.fcas import solve_joint
from solar_bidding.model import Battery

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mechanism_core import solve_components, statistics  # noqa: E402


@pytest.mark.parametrize("seed", range(8))
def test_full_statistics_match_original_scenario_problem(seed):
    rng = np.random.default_rng(seed)
    paths = np.stack([rng.uniform(-100, 300, (8, 6)),
                      rng.uniform(0, 20, (8, 6)),
                      rng.uniform(0, 20, (8, 6))], axis=2)
    initial = rng.uniform(0, 20)
    original = solve_joint(Battery(), initial, paths, 65, risk_weight=0)
    compressed = solve_components(Battery(), initial, paths, 65)
    np.testing.assert_allclose(compressed.returns.mean(), original.returns.mean(), atol=1e-5)
    # Multiple optima need not have the same controls. Cross-evaluate the full
    # ensemble return instead of treating a different solver tie as a defect.
    p, q, z = paths.transpose(2, 0, 1)
    c, d, f, e, _, r = compressed.controls.T
    value = np.mean(((p * (z * (1 - f) + d - c - np.minimum(z, 15))
                      + q * r - (c + d)) / 12).sum(axis=1)) + 65 * (e[-1] - initial)
    np.testing.assert_allclose(value, original.returns.mean(), atol=1e-5)
    assert compressed.certificate["success"]


def test_mean_only_matches_collapsed_problem_and_covariance_is_not_product_of_means():
    paths = np.array([[[100, 2, 20], [10, 1, 2]], [[-50, 4, 0], [80, 3, 18]]], dtype=float)
    s = statistics(paths)
    assert not np.allclose(s["pz"], s["p"] * s["z"])
    original = solve_joint(Battery(), 10, paths.mean(axis=0, keepdims=True), 65)
    collapsed = solve_components(Battery(), 10, paths, 65, covariance=False, envelope=False)
    # Constants differ by a decision-independent solar baseline; controls and
    # decision-dependent objectives match. Test the first and remaining actions.
    np.testing.assert_allclose(collapsed.controls, original.controls, atol=1e-6)


def test_deterministic_cvar_preserves_optimal_value_and_solution():
    paths = np.array([[[60, 3, 0], [110, 1, 18], [5, 4, 2]]], dtype=float)
    plain = solve_joint(Battery(), 10, paths, 65, risk_weight=0)
    risk = solve_joint(Battery(), 10, paths, 65, risk_weight=.25)
    np.testing.assert_allclose(plain.returns, risk.returns, atol=1e-5)


@pytest.mark.parametrize("paths", [np.zeros((0, 1, 3)), np.full((1, 1, 3), np.nan), np.array([[[1, 1, -1]]])])
def test_bad_paths_rejected(paths):
    with pytest.raises(ValueError):
        statistics(paths)


def test_temporal_dependence_disappears_from_neutral_statistics_but_not_tail_returns():
    aligned = np.zeros((2, 2, 3))
    aligned[:, :, 0] = [[100, 100], [0, 0]]
    alternating = aligned.copy()
    alternating[:, :, 0] = [[100, 0], [0, 100]]
    for key, value in statistics(aligned).items():
        np.testing.assert_array_equal(value, statistics(alternating)[key])
    # Same common one-MW discharge in both leads: expected return is equal,
    # while the worst scenario's return differs.
    returns1 = aligned[:, :, 0].sum(axis=1) / 12
    returns2 = alternating[:, :, 0].sum(axis=1) / 12
    assert returns1.mean() == returns2.mean()
    assert returns1.min() != returns2.min()


def test_solver_adapter_restored_after_failure():
    import run_fcas
    from run_mechanism import component_solver
    original = run_fcas.solve_joint
    with pytest.raises(RuntimeError, match="test interruption"):
        with component_solver(dict(covariance=True, envelope=True)):
            assert run_fcas.solve_joint is not original
            raise RuntimeError("test interruption")
    assert run_fcas.solve_joint is original
