"""
Independent Solver Validation for Custom KKT Hypograph Optimization Layer.

Directly compares primal solutions and implicit gradients computed by the custom
HypographLPFunction against an independent QP solver (Clarabel via CVXPY) using
central finite differences.
"""

import pytest
import numpy as np
import torch
import cvxpy as cp
from solar_bidding.differentiable_hypograph_lp import HypographLPFunction


def test_custom_kkt_vs_independent_solver():
    """Verify that custom KKT implicit gradients match independent Clarabel solver derivatives."""
    K = 2
    S = 2
    Bd = 2
    dt_hours = 5.0 / 60.0
    eta_d = 0.94868
    degradation_cost = 10.0
    cvar_beta = 0.05
    cvar_alpha = 0.20
    reg_eps = 1e-3
    reg_dollar = 1e-8
    kkt_delta = 1e-7

    scenarios_val = np.array([50.0, 200.0], dtype=np.float64)
    candidate_prices_d_val = np.array([60.0, 150.0], dtype=np.float64)
    p_avail_d_val = 4.0
    energy_init_val = 3.0
    slopes = np.array([80.0, 40.0], dtype=np.float64)
    intercepts = np.array([20.0, 100.0], dtype=np.float64)

    def solve_independent_qp(slopes_in, intercepts_in):
        D = (scenarios_val[:, None] >= candidate_prices_d_val[None, :]).astype(np.float64)
        cash_d = np.zeros((S, Bd))
        for s in range(S):
            for b in range(Bd):
                if D[s, b]:
                    cash_d[s, b] = (scenarios_val[s] - degradation_cost) * dt_hours
        c_q = - np.mean(cash_d, axis=0)

        q = cp.Variable(Bd)
        z = cp.Variable(S)
        u = cp.Variable(1)
        v = cp.Variable(S)

        cost = (
            c_q @ q - (1.0 / S) * cp.sum(z) + cvar_beta * u + (cvar_beta / (cvar_alpha * S)) * cp.sum(v)
            + 0.5 * reg_eps * cp.sum_squares(q) + 0.5 * reg_dollar * cp.sum_squares(z)
            + 0.5 * reg_dollar * cp.sum_squares(u) + 0.5 * reg_dollar * cp.sum_squares(v)
        )
        cons = [q >= 0, cp.sum(q) <= p_avail_d_val, v >= 0]
        for s in range(S):
            cons.append((dt_hours / eta_d) * (D[s, :] @ q) <= energy_init_val)
        for s in range(S):
            for k in range(K):
                cons.append(
                    z[s] + slopes_in[k] * (dt_hours / eta_d) * (D[s, :] @ q)
                    <= slopes_in[k] * energy_init_val + intercepts_in[k]
                )
        for s in range(S):
            cons.append(- cash_d[s, :] @ q - z[s] - u - v[s] <= 0)

        prob = cp.Problem(cp.Minimize(cost), cons)
        prob.solve(solver=cp.CLARABEL)
        assert prob.status == cp.OPTIMAL
        return q.value, z.value

    # Primal comparison
    q_clarabel, z_clarabel = solve_independent_qp(slopes, intercepts)

    slopes_t = torch.tensor(slopes, dtype=torch.float64, requires_grad=True)
    intercepts_t = torch.tensor(intercepts, dtype=torch.float64, requires_grad=True)
    energy_init_t = torch.tensor([energy_init_val], dtype=torch.float64)
    p_avail_d_t = torch.tensor([p_avail_d_val], dtype=torch.float64)
    scenarios_t = torch.tensor(scenarios_val, dtype=torch.float64)
    p_d_t = torch.tensor(candidate_prices_d_val, dtype=torch.float64)

    qd_custom, _, z_custom, _ = HypographLPFunction.apply(
        slopes_t, intercepts_t, energy_init_t, p_avail_d_t, scenarios_t, p_d_t,
        None, None, 20.0, 5.0 / 60.0, eta_d, eta_d, degradation_cost,
        cvar_beta, cvar_alpha, reg_eps, reg_dollar, kkt_delta, False
    )

    assert np.allclose(qd_custom.detach().numpy(), q_clarabel, atol=1e-4)
    assert np.isclose(z_custom.item(), np.mean(z_clarabel), atol=1e-4)

    # Backward gradient comparison
    loss_custom = qd_custom.sum() + z_custom
    loss_custom.backward()

    custom_grad_slopes = slopes_t.grad.detach().numpy()
    custom_grad_intercepts = intercepts_t.grad.detach().numpy()

    h = 1e-5
    fd_slopes = []
    for k in range(K):
        s_p = slopes.copy(); s_p[k] += h
        qp, zp = solve_independent_qp(s_p, intercepts)
        s_m = slopes.copy(); s_m[k] -= h
        qm, zm = solve_independent_qp(s_m, intercepts)
        fd_slopes.append((np.sum(qp) + np.mean(zp) - (np.sum(qm) + np.mean(zm))) / (2 * h))

    fd_intercepts = []
    for k in range(K):
        i_p = intercepts.copy(); i_p[k] += h
        qp, zp = solve_independent_qp(slopes, i_p)
        i_m = intercepts.copy(); i_m[k] -= h
        qm, zm = solve_independent_qp(slopes, i_m)
        fd_intercepts.append((np.sum(qp) + np.mean(zp) - (np.sum(qm) + np.mean(zm))) / (2 * h))

    assert np.allclose(custom_grad_slopes, fd_slopes, atol=1e-3, rtol=1e-2)
    assert np.allclose(custom_grad_intercepts, fd_intercepts, atol=1e-3, rtol=1e-2)
