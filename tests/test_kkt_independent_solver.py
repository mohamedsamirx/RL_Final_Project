"""Independent validation of the certified hypograph QP layer.

Every reference problem is rebuilt from the mathematical formulation with
CVXPY/Clarabel, not from the layer's internal matrix builder.  The custom
implicit KKT gradients are compared with central finite differences of the
independent solver.

V18 scope:
- discharging and charging, including negative-price charging;
- binding power, energy, slice and capacity constraints;
- several active-set configurations and scenario counts;
- a degenerate identical-cut case (primal and KKT only);
- explicit proof that a failed SciPy QP is never replaced by an LP solution.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import cvxpy as cp

import solar_bidding.differentiable_hypograph_lp as layer_module
from solar_bidding.differentiable_hypograph_lp import (
    DifferentiableHypographLPLayer,
    HypographLPFunction,
    QPKKTCertificationError,
)


DT = 5.0 / 60.0
ETA = 0.94868
DEG = 10.0
BETA = 0.05
ALPHA = 0.20
REG_EPS = 1e-3
REG_DOLLAR = 1e-8
CAPACITY = 20.0


def _reference_solve(spec, slopes, intercepts, E0, Pmax_d, Pmax_c):
    """Independently rebuild and solve the regularized hypograph QP."""
    scenarios = np.asarray(spec["scenarios"], dtype=float)
    p_d = np.asarray(spec["p_d"], dtype=float)
    p_c = np.asarray(spec.get("p_c", []), dtype=float)
    S, Bd = len(scenarios), len(p_d)
    Bc = len(p_c)
    D = (scenarios[:, None] >= p_d[None, :]).astype(float)
    C = (scenarios[:, None] <= p_c[None, :]).astype(float) if Bc else np.empty((S, 0))
    cash_d = np.where(D, (scenarios[:, None] - DEG) * DT, 0.0)
    cash_c = np.where(C, (-scenarios[:, None] - DEG) * DT, 0.0)

    qd = cp.Variable(Bd)
    qc = cp.Variable(Bc) if Bc else None
    z = cp.Variable(S)
    u = cp.Variable()
    v = cp.Variable(S)

    cost = -np.mean(cash_d, axis=0) @ qd - (1.0 / S) * cp.sum(z)
    if Bc:
        cost += -np.mean(cash_c, axis=0) @ qc
    cost += BETA * u + (BETA / (ALPHA * S)) * cp.sum(v)
    cost += 0.5 * REG_EPS * cp.sum_squares(qd)
    if Bc:
        cost += 0.5 * REG_EPS * cp.sum_squares(qc)
    cost += 0.5 * REG_DOLLAR * (
        cp.sum_squares(z) + cp.square(u) + cp.sum_squares(v)
    )

    cons = [qd >= 0, v >= 0, cp.sum(qd) <= Pmax_d]
    if Bc:
        cons += [qc >= 0, cp.sum(qc) <= Pmax_c]
    if spec.get("slice_limits", False):
        cons.append(qd <= Pmax_d / Bd)
        if Bc:
            cons.append(qc <= Pmax_c / Bc)
    for s in range(S):
        cons.append((DT / ETA) * (D[s, :] @ qd) <= E0)
        if Bc:
            cons.append((ETA * DT) * (C[s, :] @ qc) <= CAPACITY - E0)
        for k in range(len(slopes)):
            cons.append(
                z[s]
                + slopes[k] * (DT / ETA) * (D[s, :] @ qd)
                - (slopes[k] * ETA * DT) * (C[s, :] @ qc if Bc else 0.0)
                <= slopes[k] * E0 + intercepts[k]
            )
        cons.append(
            -cash_d[s, :] @ qd
            - (cash_c[s, :] @ qc if Bc else 0.0)
            - z[s]
            - u
            - v[s]
            <= 0
        )

    problem = cp.Problem(cp.Minimize(cost), cons)
    problem.solve(
        solver=cp.CLARABEL,
        tol_gap_abs=1e-10,
        tol_gap_rel=1e-10,
        tol_feas=1e-10,
        max_iter=500,
    )
    assert problem.status == cp.OPTIMAL, problem.status
    qd_val = qd.value
    qc_val = qc.value if Bc else np.empty(0)
    return np.asarray(qd_val), np.asarray(qc_val), np.asarray(z.value)


SPECS = {
    "discharge_interior": dict(
        scenarios=[50.0, 200.0],
        p_d=[60.0, 150.0],
        slopes=[80.0, 40.0],
        intercepts=[20.0, 100.0],
        E0=3.0,
        Pmax_d=4.0,
    ),
    "discharge_power_binding": dict(
        scenarios=[500.0, 1500.0],
        p_d=[85.0, 150.0, 350.0],
        slopes=[120.0, 70.0, 35.0],
        intercepts=[0.0, 50.0, 100.0],
        E0=10.0,
        Pmax_d=2.0,
    ),
    "discharge_energy_binding": dict(
        scenarios=[500.0, 1500.0],
        p_d=[85.0, 150.0, 350.0],
        slopes=[120.0, 70.0, 35.0],
        intercepts=[0.0, 50.0, 100.0],
        E0=0.5,
        Pmax_d=10.0,
    ),
    "charge_negative_price": dict(
        scenarios=[-200.0, -50.0, 100.0],
        p_d=[85.0, 150.0],
        p_c=[-25.0, 15.0, 45.0],
        slopes=[100.0, 50.0],
        intercepts=[0.0, 50.0],
        E0=10.0,
        Pmax_d=5.0,
        Pmax_c=4.0,
    ),
    "charge_capacity_binding": dict(
        scenarios=[-500.0, -100.0, 200.0],
        p_d=[85.0],
        p_c=[-450.0, -25.0, 15.0],
        slopes=[90.0],
        intercepts=[10.0],
        E0=18.5,
        Pmax_d=5.0,
        Pmax_c=5.0,
    ),
    "bidirectional": dict(
        scenarios=[-100.0, 50.0, 200.0, 20000.0],
        p_d=[85.0, 150.0, 350.0, 1500.0, 15000.0],
        p_c=[-25.0, 15.0, 45.0],
        slopes=[140.0, 100.0, 60.0, 35.0],
        intercepts=[0.0, 40.0, 80.0, 120.0],
        E0=8.0,
        Pmax_d=5.0,
        Pmax_c=4.0,
    ),
    "slice_limits": dict(
        scenarios=[-100.0, 50.0, 200.0, 1500.0, 20000.0],
        p_d=[85.0, 150.0, 350.0, 1500.0, 15000.0],
        p_c=[-25.0, 15.0, 45.0],
        slopes=[140.0, 100.0, 60.0, 35.0],
        intercepts=[0.0, 40.0, 80.0, 120.0],
        E0=8.0,
        Pmax_d=5.0,
        Pmax_c=4.0,
        slice_limits=True,
    ),
    "many_scenarios": dict(
        scenarios=[-50.0, 30.0, 100.0, 300.0, 1000.0, 5000.0],
        p_d=[85.0, 150.0, 350.0],
        p_c=[-25.0, 15.0],
        slopes=[150.0, 90.0, 50.0, 25.0],
        intercepts=[0.0, 30.0, 70.0, 120.0],
        E0=12.0,
        Pmax_d=5.0,
        Pmax_c=3.0,
    ),
    "degenerate_cuts": dict(
        scenarios=[0.0, 0.0],
        p_d=[-100.0, -50.0],
        slopes=[60.0, 60.0],
        intercepts=[10.0, 10.0],
        E0=5.0,
        Pmax_d=3.0,
        grad=False,
        compare_primal=False,
    ),
}

GRAD_PARAMS = {
    "discharge_interior": ["slopes", "intercepts", "E0", "Pmax_d"],
    "discharge_power_binding": ["slopes", "intercepts", "Pmax_d"],
    "discharge_energy_binding": ["slopes", "E0"],
    "charge_negative_price": ["slopes", "intercepts", "E0", "Pmax_c"],
    "charge_capacity_binding": ["slopes", "E0", "Pmax_c"],
    "bidirectional": ["slopes", "intercepts", "E0", "Pmax_d", "Pmax_c"],
    "slice_limits": ["slopes", "intercepts", "Pmax_d", "Pmax_c"],
    "many_scenarios": ["slopes", "intercepts"],
    "degenerate_cuts": [],
}


def _custom_solve(spec, slopes, intercepts, E0, Pmax_d, Pmax_c, *, solver="clarabel"):
    layer = DifferentiableHypographLPLayer(
        candidate_prices_d=tuple(spec["p_d"]),
        candidate_prices_c=tuple(spec.get("p_c", [])) or None,
        capacity_mwh=CAPACITY,
        dt_hours=DT,
        eta_d=ETA,
        eta_c=ETA,
        degradation_cost=DEG,
        cvar_beta=BETA,
        cvar_alpha=ALPHA,
        reg_eps=REG_EPS,
        reg_dollar=REG_DOLLAR,
        enforce_slice_limits=spec.get("slice_limits", False),
        qp_solver=solver,
    )
    slopes_t = torch.tensor(slopes, dtype=torch.float64, requires_grad=True)
    intercepts_t = torch.tensor(intercepts, dtype=torch.float64, requires_grad=True)
    E0_t = torch.tensor([E0], dtype=torch.float64, requires_grad=True)
    Pmax_d_t = torch.tensor([Pmax_d], dtype=torch.float64, requires_grad=True)
    Pmax_c_t = (
        torch.tensor([Pmax_c], dtype=torch.float64, requires_grad=True)
        if spec.get("p_c")
        else None
    )
    scenarios_t = torch.tensor(spec["scenarios"], dtype=torch.float64)
    output = layer(
        slopes_t, intercepts_t, E0_t, Pmax_d_t, scenarios_t, Pmax_c_t
    )
    if spec.get("p_c"):
        qd, qc, z = output
    else:
        qd, z = output
        qc = torch.empty(0, dtype=torch.float64)
    return layer, qd, qc, z, (slopes_t, intercepts_t, E0_t, Pmax_d_t, Pmax_c_t)


def _custom_loss(qd, qc, z):
    weights_d = np.linspace(1.0, 0.3, len(qd.detach().numpy()))
    weights_c = np.linspace(0.7, 0.2, len(qc.detach().numpy())) if qc.numel() else []
    loss = torch.sum(torch.tensor(weights_d) * qd)
    if qc.numel():
        loss = loss + torch.sum(torch.tensor(weights_c) * qc)
    return loss + 0.5 * z


def _reference_loss(spec, slopes, intercepts, E0, Pmax_d, Pmax_c):
    qd, qc, z = _reference_solve(spec, slopes, intercepts, E0, Pmax_d, Pmax_c)
    weights_d = np.linspace(1.0, 0.3, len(qd))
    weights_c = np.linspace(0.7, 0.2, len(qc)) if len(qc) else np.empty(0)
    return (
        float(weights_d @ qd)
        + (float(weights_c @ qc) if len(qc) else 0.0)
        + 0.5 * float(np.mean(z))
    )


@pytest.mark.parametrize("name", list(SPECS))
def test_primal_and_kkt_match_independent_solver(name):
    spec = SPECS[name]
    slopes = np.asarray(spec["slopes"], dtype=float)
    intercepts = np.asarray(spec["intercepts"], dtype=float)
    E0 = float(spec["E0"])
    Pmax_d = float(spec["Pmax_d"])
    Pmax_c = float(spec.get("Pmax_c", 0.0))
    layer, qd, qc, z, _ = _custom_solve(
        spec, slopes, intercepts, E0, Pmax_d, Pmax_c
    )
    qd_ref, qc_ref, z_ref = _reference_solve(
        spec, slopes, intercepts, E0, Pmax_d, Pmax_c
    )

    if spec.get("compare_primal", True):
        assert np.allclose(qd.detach().numpy(), qd_ref, atol=2e-5, rtol=1e-5)
        if qc.numel():
            assert np.allclose(qc.detach().numpy(), qc_ref, atol=2e-5, rtol=1e-5)
        assert np.isclose(z.item(), float(np.mean(z_ref)), atol=2e-5, rtol=1e-5)

    diagnostics = layer.last_diagnostics
    assert diagnostics["certified"] is True, diagnostics
    for residual_name, value in diagnostics["residuals"].items():
        assert value <= 1e-6, (residual_name, value, diagnostics)


@pytest.mark.parametrize(
    "name,param",
    [
        (name, parameter)
        for name in SPECS
        for parameter in GRAD_PARAMS[name]
    ],
)
def test_implicit_gradients_match_finite_differences(name, param):
    spec = SPECS[name]
    slopes = np.asarray(spec["slopes"], dtype=float)
    intercepts = np.asarray(spec["intercepts"], dtype=float)
    E0 = float(spec["E0"])
    Pmax_d = float(spec["Pmax_d"])
    Pmax_c = float(spec.get("Pmax_c", 0.0))

    layer, qd, qc, z, tensors = _custom_solve(
        spec, slopes, intercepts, E0, Pmax_d, Pmax_c
    )
    loss = _custom_loss(qd, qc, z)
    loss.backward()

    # A 1e-4 step is small relative to the parameter scale and large enough to
    # keep the independent solver's active-set/accuracy noise below tolerance.
    h = 1e-4
    if param == "slopes":
        custom = tensors[0].grad.detach().numpy()
        finite = []
        for k in range(len(slopes)):
            plus = slopes.copy()
            plus[k] += h
            minus = slopes.copy()
            minus[k] -= h
            finite.append(
                (
                    _reference_loss(spec, plus, intercepts, E0, Pmax_d, Pmax_c)
                    - _reference_loss(spec, minus, intercepts, E0, Pmax_d, Pmax_c)
                )
                / (2 * h)
            )
    elif param == "intercepts":
        custom = tensors[1].grad.detach().numpy()
        finite = []
        for k in range(len(intercepts)):
            plus = intercepts.copy()
            plus[k] += h
            minus = intercepts.copy()
            minus[k] -= h
            finite.append(
                (
                    _reference_loss(spec, slopes, plus, E0, Pmax_d, Pmax_c)
                    - _reference_loss(spec, slopes, minus, E0, Pmax_d, Pmax_c)
                )
                / (2 * h)
            )
    elif param == "E0":
        custom = float(tensors[2].grad.item())
        finite = [
            (
                _reference_loss(spec, slopes, intercepts, E0 + h, Pmax_d, Pmax_c)
                - _reference_loss(spec, slopes, intercepts, E0 - h, Pmax_d, Pmax_c)
            )
            / (2 * h)
        ]
    elif param == "Pmax_d":
        custom = float(tensors[3].grad.item())
        finite = [
            (
                _reference_loss(spec, slopes, intercepts, E0, Pmax_d + h, Pmax_c)
                - _reference_loss(spec, slopes, intercepts, E0, Pmax_d - h, Pmax_c)
            )
            / (2 * h)
        ]
    elif param == "Pmax_c":
        custom = float(tensors[4].grad.item())
        finite = [
            (
                _reference_loss(spec, slopes, intercepts, E0, Pmax_d, Pmax_c + h)
                - _reference_loss(spec, slopes, intercepts, E0, Pmax_d, Pmax_c - h)
            )
            / (2 * h)
        ]
    else:  # pragma: no cover
        raise AssertionError(param)

    custom_arr = np.atleast_1d(np.asarray(custom, dtype=float))
    finite_arr = np.atleast_1d(np.asarray(finite, dtype=float))
    scale = max(1.0, float(np.max(np.abs(finite_arr))))
    assert np.allclose(custom_arr, finite_arr, atol=2e-4 * scale, rtol=2e-4), (
        name,
        param,
        custom_arr,
        finite_arr,
    )


def test_one_cut_interior_gradient_and_binding_limit():
    """Confirm the one-cut interior formula and the binding-cap zero gradient.

    In a one-cut interior region the analytic slope sensitivity is
    -dt / (eta_d * eps).  If the power cap binds instead, the slope sensitivity
    is zero.  Neither case involves a hypograph crease crossing.
    """
    dt = 5.0 / 60.0
    eta = 0.94868
    eps = 1e-3
    a0, b0 = 180.15, 100.0
    E0, price = 10.0, 200.0

    def solve(a, pmax):
        slopes = torch.tensor([a], dtype=torch.float64, requires_grad=True)
        qd, _, _, _ = HypographLPFunction.apply(
            slopes,
            torch.tensor([b0], dtype=torch.float64),
            torch.tensor([E0], dtype=torch.float64),
            torch.tensor([pmax], dtype=torch.float64),
            torch.tensor([price], dtype=torch.float64),
            torch.tensor([0.0], dtype=torch.float64),
            None,
            None,
            20.0,
            dt,
            eta,
            eta,
            10.0,
            0.0,
            0.20,
            eps,
            1e-8,
            1e-10,
            False,
            "auto",
            1e-6,
            1e-6,
            "error",
        )
        return qd, slopes

    # Interior: the cut is active and the power cap is slack.
    qd, slopes = solve(a0, 50.0)
    qd.sum().backward()
    analytic = -dt / (eta * eps)
    assert 0.0 < qd.item() < 50.0
    assert np.isclose(slopes.grad.item(), analytic, rtol=2e-2)

    h = 1e-5
    q_plus, _ = solve(a0 + h, 50.0)
    q_minus, _ = solve(a0 - h, 50.0)
    finite = (q_plus.item() - q_minus.item()) / (2 * h)
    assert np.isclose(slopes.grad.item(), finite, rtol=2e-3, atol=1e-3)

    # Binding power cap: the local slope sensitivity is zero.
    qd_cap, slopes_cap = solve(a0, 5.0)
    qd_cap.sum().backward()
    assert np.isclose(qd_cap.item(), 5.0, atol=1e-4)
    assert abs(slopes_cap.grad.item()) < 1e-8


def test_scipy_path_is_certified_too():
    """The dependency-light SciPy path must also satisfy the full KKT system."""
    spec = SPECS["bidirectional"]
    slopes = np.asarray(spec["slopes"], dtype=float)
    intercepts = np.asarray(spec["intercepts"], dtype=float)
    layer, qd, qc, z, _ = _custom_solve(
        spec, slopes, intercepts, spec["E0"], spec["Pmax_d"], spec["Pmax_c"],
        solver="scipy",
    )
    assert layer.last_diagnostics["certified"] is True, layer.last_diagnostics
    qd_ref, qc_ref, _ = _reference_solve(
        spec, slopes, intercepts, spec["E0"], spec["Pmax_d"], spec["Pmax_c"]
    )
    assert np.allclose(qd.detach().numpy(), qd_ref, atol=5e-5, rtol=2e-5)
    assert np.allclose(qc.detach().numpy(), qc_ref, atol=5e-5, rtol=2e-5)


def test_failed_qp_is_never_replaced_by_lp(monkeypatch):
    """Force SLSQP to fail and assert that the feasible LP point is rejected."""
    spec = SPECS["discharge_interior"]
    layer = DifferentiableHypographLPLayer(
        candidate_prices_d=tuple(spec["p_d"]),
        capacity_mwh=CAPACITY,
        dt_hours=DT,
        eta_d=ETA,
        eta_c=ETA,
        degradation_cost=DEG,
        cvar_beta=BETA,
        cvar_alpha=ALPHA,
        reg_eps=REG_EPS,
        reg_dollar=REG_DOLLAR,
        qp_solver="scipy",
        on_kkt_failure="error",
    )

    # Produce a genuinely feasible LP point on the same constraints.
    from solar_bidding.differentiable_hypograph_lp import build_hypograph_qp

    problem = build_hypograph_qp(
        np.asarray(spec["slopes"], float),
        np.asarray(spec["intercepts"], float),
        spec["E0"],
        spec["Pmax_d"],
        np.asarray(spec["scenarios"], float),
        np.asarray(spec["p_d"], float),
        candidate_prices_c=None,
        capacity_mwh=CAPACITY,
        dt_hours=DT,
        eta_d=ETA,
        eta_c=ETA,
        degradation_cost=DEG,
        cvar_beta=BETA,
        cvar_alpha=ALPHA,
        reg_eps=REG_EPS,
        reg_dollar=REG_DOLLAR,
    )
    from scipy.optimize import linprog

    lp = linprog(problem.c, A_ub=problem.A, b_ub=problem.b, bounds=[(None, None)] * problem.N)

    class FailedResult:
        x = lp.x
        success = False
        status = 9
        message = "forced iteration limit"
        nit = 300

    monkeypatch.setattr(layer_module, "minimize", lambda *a, **k: FailedResult())

    with pytest.raises(QPKKTCertificationError) as excinfo:
        layer(
            torch.tensor(spec["slopes"], dtype=torch.float64),
            torch.tensor(spec["intercepts"], dtype=torch.float64),
            torch.tensor([spec["E0"]], dtype=torch.float64),
            torch.tensor([spec["Pmax_d"]], dtype=torch.float64),
            torch.tensor(spec["scenarios"], dtype=torch.float64),
        )
    assert "full KKT" in str(excinfo.value)
    assert excinfo.value.diagnostics["attempts"][0]["certified"] is False
