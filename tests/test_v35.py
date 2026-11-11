"""V35: corrected rationalizability, E1-E7 regression tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v35_common import (
    best_max_regret,
    build_masks,
    exact_slack_occ,
    feasible,
    feasible_exact,
    feasible_exact_occ,
    max_regret_occ,
    prefix_ladder_vertices,
    simplex_vertices,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v35"


def _v33_states():
    prices = np.array([150.0, 350.0, 650.0])
    bands = np.array([100.0, 300.0, 500.0])
    weights = np.ones(3) / 3.0
    masks = (prices[:, None] >= bands[None, :]).astype(float)
    coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    states = [
        dict(energy=6.0, q=np.array([5.0, 0.0, 0.0]), c=coeff),
        dict(energy=15.0, q=np.array([0.0, 0.0, 5.0]), c=coeff),
    ]
    vertices = [simplex_vertices(3, 5.0)] * 2
    return states, vertices, masks, prices, weights


def test_corrected_v33_certificate():
    states, vertices, masks, prices, weights = _v33_states()
    assert not feasible(states, vertices, masks, prices, weights, monotone=True)
    payload = best_max_regret(states, vertices, masks, prices, weights, monotone=True)
    assert payload["success"]
    assert abs(payload["best_max_regret"] - 500.0 / 3.0) < 1e-6
    assert all(abs(r - 500.0 / 3.0) < 1e-6 for r in payload["state_regrets"])


def test_e1_20_band_directed_gap():
    frame = pd.read_csv(OUT / "v35_e1_band_gap.csv")
    cell = frame[
        (frame.family == "directed")
        & (frame.n_bands == 20)
        & (frame.n_scen == 10)
    ]
    assert len(cell) == 100
    assert bool(cell.gap_monotone.all())


def test_e2_fixed_ladder_no_genuine_gap():
    frame = pd.read_csv(OUT / "v35_e2_fixed_ladder.csv")
    assert len(frame) >= 300
    assert int(frame.gap_monotone.sum()) == 0


def test_e3_general_and_prefix_fixed_ladder_no_genuine_gap():
    frame = pd.read_csv(OUT / "v35_e3_general_ladder.csv")
    assert len(frame) >= 580
    assert int(frame.gap_monotone.sum()) == 0


def test_e4_charging_standard_gap_and_charge_active_absence():
    frame = pd.read_csv(OUT / "v35_e4_full_lp.csv")
    standard = frame[frame.family == "standard"]
    charge_active = frame[frame.family == "charge_active"]
    assert len(standard) > 0
    assert int(standard.gap.sum()) >= 1
    assert len(charge_active) > 0
    assert int(charge_active.gap.sum()) == 0


def test_e5_corrected_cap_frontier_exists():
    summary = pd.read_csv(OUT / "v35_e5_summary.csv").set_index("controller")
    for name in ("scalar_r16", "fixed_4_4_4_0", "no_reserve", "absolute_cap_0.10"):
        assert name in summary.index
    # The original 2/4 MWh caps were non-binding; the no-reserve row is the
    # correct comparison, and it is much worse than the scalar.
    assert float(summary.loc["no_reserve", "mean_revenue"]) < float(
        summary.loc["scalar_r16", "mean_revenue"]
    )


def test_e6_pear_normal_projection_is_zero():
    payload = json.loads((OUT / "v35_e6_pear.json").read_text())
    assert payload["inverse_feasible"] is False
    assert abs(payload["best_max_regret"] - 500.0 / 3.0) < 1e-6
    assert payload["projection_normal_norm"] < 1e-9
    assert payload["projection_tangent_norm"] > 0.1


def test_e7_minimal_shield_is_single_prefix_cap():
    payload = json.loads((OUT / "v35_e7_minimal_shield.json").read_text())
    minimal = payload["minimal"]
    assert len(minimal) == 3
    for row in minimal:
        assert row["subset"] == [0, 1]
        assert row["n_constraints"] == 1
        assert row["gap"] is True


def test_e8_targeted_prefix_search_no_gap():
    payload = json.loads((OUT / "v35_e8_prefix_search.json").read_text())
    assert payload["cells"] >= 4000
    assert payload["gaps"] == 0


def test_e9_cvar_inverse_no_gap():
    summary = pd.read_csv(OUT / "v35_e9_cvar_inverse_summary.csv")
    assert int(summary["infeasible"].sum()) == 0


def test_e10_dabnet_shape_is_state_invariant():
    payload = json.loads((OUT / "v35_e10_dabnet_curve.json").read_text())
    assert payload["shape_max_abs_dev"] == 0.0
    assert payload["representable"] is False


def test_december_2026_window_is_still_preregistered():
    text = (ROOT / "reports/v27/preregistration.md").read_text()
    assert "2026-12-01 00:05" in text
    assert "2026-12-07 24:00" in text
    assert "FROZEN: 2026-11-09" in text


def test_e11_active_set_boundary_no_gap():
    payload = json.loads((OUT / "v35_e11_active_set.json").read_text())
    assert payload["valid_boundary_cells"] >= 5000
    assert payload["gaps"] == 0


def test_e12_real_20band_curve_representable():
    payload = json.loads((OUT / "v35_e12_real_20band_grid.json").read_text())
    assert all(row["non_representable"] == 0 for row in payload["summary"])


def test_e13_december_provenance():
    payload = json.loads((OUT / "v35_e13_december_check.json").read_text())
    assert payload["data_available"] is False
    assert payload["fwer_claim"] is False
    assert len(payload["preregistration_sha256"]) == 64
    assert payload["frozen"] == "2026-11-09"


def test_e14_prefix_post_energy_monotonicity():
    payload = json.loads((OUT / "v35_e14_monotonicity.json").read_text())
    assert payload["prefix_violations"] == 0
    assert payload["prefix_cells"] >= 10000
    assert payload["results"]["e3_general"]["violations"] > 0


def test_e17_smooth_v0_supports_monotonicity():
    payload = json.loads((OUT / "v35_e17_smooth_v0.json").read_text())
    assert payload["valid_boundary_cells"] >= 100
    assert payload["monotonicity_violations"] == 0
    assert payload["gaps"] == 0


def test_y_change_of_variables_identity():
    rng = np.random.default_rng(2026)
    def V(x):
        return 2.0 * x - 0.01 * x * x
    for _ in range(100):
        B, S = 4, 5
        qmax = 5.0
        E = float(rng.uniform(8.0, 16.0))
        prices = np.sort(rng.uniform(50.0, 800.0, S))
        bands = np.sort(rng.uniform(20.0, 700.0, B))
        weights = rng.dirichlet(np.ones(S))
        masks = (prices[:, None] >= bands[None, :]).astype(float)
        c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
        q = rng.dirichlet(np.ones(B)) * qmax
        s = np.cumsum(q)
        y = E - s
        ks = [
            int(np.max(np.where(masks[k] > 0)[0])) if np.any(masks[k] > 0) else -1
            for k in range(S)
        ]
        J = float(c @ q)
        for k, idx in enumerate(ks):
            post = E if idx < 0 else y[idx]
            J += weights[k] * V(post)
        w0 = sum(weights[k] for k, idx in enumerate(ks) if idx < 0)
        phi = sum((c[b + 1] - c[b]) * y[b] for b in range(B - 1)) - c[B - 1] * y[B - 1]
        for k, idx in enumerate(ks):
            if idx >= 0:
                phi += weights[k] * V(y[idx])
        rhs = c[0] * E + w0 * V(E) + phi
        assert abs(J - rhs) < 1e-8


def test_prefix_feasible_set_is_ascending_lattice():
    rng = np.random.default_rng(2027)
    B, qmax = 4, 5.0
    reserves = np.array([1.0, 0.5, 0.0])
    E1, E2 = 8.0, 12.0

    def feasible(y, E):
        m = max(0.0, E - qmax)
        if y[0] > E + 1e-9:
            return False
        if np.any(np.diff(y) > 1e-9):
            return False
        if y[-1] < m - 1e-9:
            return False
        if np.any(y[:-1] < reserves - 1e-9):
            return False
        return True

    def sample(E):
        for _ in range(1000):
            q = rng.dirichlet(np.ones(B)) * min(qmax, E)
            s = np.cumsum(q)
            if np.all(s[:-1] <= E - reserves + 1e-9):
                return E - s
        raise RuntimeError("no feasible sample")

    for _ in range(100):
        y1 = sample(E1)
        y2 = sample(E2)
        assert feasible(y1, E1) and feasible(y2, E2)
        assert feasible(np.minimum(y1, y2), E1)
        assert feasible(np.maximum(y1, y2), E2)

    # E < qmax: physical nonnegativity m(E)=0, not E-qmax.
    E0 = 3.0
    y0 = sample(E0)
    y2 = sample(E2)
    assert feasible(y0, E0)
    assert feasible(np.minimum(y0, y2), E0)
    assert feasible(np.maximum(y0, y2), E2)


def test_prefix_vertex_enumeration_nonnegative():
    verts = prefix_ladder_vertices(3, 10.0, [5.0, 2.0], 5.0)
    assert len(verts) >= 4
    for q in verts:
        assert np.all(q >= -1e-9)
        assert q.sum() <= 5.0 + 1e-9
    for i in range(3):
        target = np.zeros(3)
        target[i] = 5.0
        assert any(np.allclose(q, target, atol=1e-8) for q in verts)


def test_exact_v33_certificate_is_infeasible():
    states, vertices, masks, prices, weights = _v33_states()
    assert not feasible(states, vertices, masks, prices, weights, monotone=True)
    assert not feasible_exact(
        states, vertices, masks, prices, weights, monotone=True
    )


def test_exact_linear_witness_is_feasible():
    prices = np.array([150.0, 350.0])
    bands = np.array([100.0, 300.0])
    weights = np.array([0.5, 0.5])
    masks = (prices[:, None] >= bands[None, :]).astype(float)
    c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    q = np.array([3.0, 2.0])
    states = [dict(energy=6.0, q=q, c=c)]
    vertices = [prefix_ladder_vertices(2, 6.0, [3.0], 5.0)]
    assert feasible_exact(
        states, vertices, masks, prices, weights, monotone=False
    )


def test_same_model_e15_binding_caps_are_exposed():
    payload = json.loads((OUT.parent / "v36/v36_e15_consistent.json").read_text())
    summary = {row["controller"]: row for row in payload["summary"]}
    cap_cells = sum(
        row["non_representable"]
        for name, row in summary.items()
        if name.startswith("cap_")
    )
    assert cap_cells == 24
    assert all(
        summary[name]["non_representable"] == 4
        for name in summary
        if name.startswith("cap_")
    )
    assert summary["fixed_4_4_4_0"]["non_representable"] == 0
    frame = pd.read_csv(OUT.parent / "v36/v36_e15_consistent.csv")
    caps = frame[frame.controller.str.startswith("cap_")]
    assert (caps.cap_used > 0).all()
    for _, row in caps.iterrows():
        assert abs(row.cap_used - float(row.controller.split("_")[1])) < 1e-9
    # The single15k event is the representable exception; the cap still binds.
    single = caps[caps.event == "v27_val_2024_09_single15k"]
    assert single.representable.all()
    assert (single.cap_used > 0).all()


def test_occurrence_test_handles_nonsmooth_kinks():
    frame = pd.read_csv(OUT / "v35_e8_prefix_search.csv")
    for trial in (229, 1003):
        row = frame[frame.trial == trial].iloc[0]
        energies = np.array(ast.literal_eval(row.energies))
        targets = np.array(ast.literal_eval(row.targets))
        bands = np.array(ast.literal_eval(row.bands))
        prices = np.array(ast.literal_eval(row.prices))
        weights = np.array(ast.literal_eval(row.weights))
        masks = build_masks(prices, bands)
        c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
        states = [
            dict(energy=float(e), q=q, c=c)
            for e, q in zip(energies, targets)
        ]
        vertices = [simplex_vertices(targets.shape[1], 5.0)] * len(states)
        assert feasible_exact_occ(
            states, vertices, masks, prices, weights, monotone=False
        )


def test_occurrence_test_rejects_v33():
    states, vertices, masks, prices, weights = _v33_states()
    assert not feasible_exact_occ(
        states, vertices, masks, prices, weights, monotone=False
    )


def test_general_h_counterexamples_are_numerical_boundaries():
    payload = json.loads((OUT.parent / "v36/v36_occ_check.json").read_text())
    assert payload["results"]["e3_general"]["exact_infeasible"] == 0
    frame = pd.read_csv(OUT / "v35_e3_general_ladder.csv")
    for trial in (819, 832, 1067):
        row = frame[frame.trial == trial].iloc[0]
        energies = np.array(ast.literal_eval(row.energies), dtype=float)
        targets = np.array(ast.literal_eval(row.targets), dtype=float)
        bands = np.array(ast.literal_eval(row.bands), dtype=float)
        prices = np.array(ast.literal_eval(row.prices), dtype=float)
        weights = np.array(ast.literal_eval(row.weights), dtype=float)
        masks = build_masks(prices, bands)
        c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
        states = [
            dict(energy=float(e), q=q, c=c)
            for e, q in zip(energies, targets)
        ]
        vertices = [simplex_vertices(targets.shape[1], 5.0)] * len(states)
        slack = exact_slack_occ(
            states, vertices, masks, prices, weights, monotone=False
        )["slack"]
        assert slack is not None and slack < 1e-6
        assert feasible_exact_occ(
            states, vertices, masks, prices, weights, monotone=False,
            slack_tol=1e-4,
        )


def test_occurrence_max_regret_reproduces_v33_bound():
    states, vertices, masks, prices, weights = _v33_states()
    for monotone in (True, False):
        payload = max_regret_occ(
            states, vertices, masks, prices, weights, monotone=monotone
        )
        assert payload["success"]
        assert abs(payload["max_regret"] - 500.0 / 3.0) < 1e-6


def test_occurrence_max_regret_linear_witness_is_zero():
    prices = np.array([150.0, 350.0])
    bands = np.array([100.0, 300.0])
    weights = np.array([0.5, 0.5])
    masks = build_masks(prices, bands)
    c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    states = [dict(energy=6.0, q=np.array([3.0, 2.0]), c=c)]
    vertices = [simplex_vertices(2, 5.0)]
    for monotone in (True, False):
        payload = max_regret_occ(
            states, vertices, masks, prices, weights, monotone=monotone
        )
        assert payload["success"]
        assert abs(payload["max_regret"]) < 1e-8
