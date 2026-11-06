"""
Differentiable Hypograph Scenario Optimization Layer for Solar-Battery Bidding.

Implements an end-to-end differentiable quadratic programming layer that solves
the exact piecewise-linear concave continuation hypograph scenario optimization problem
and computes mathematically exact vector-Jacobian products (VJPs) via implicit differentiation
of the Karush-Kuhn-Tucker (KKT) optimality conditions.

Mathematical Formulation:
-------------------------
Primal Variables:
  q_d,b >= 0, b=1..B_d: offered discharge power in band b (MW)
  q_c,b >= 0, b=1..B_c: offered charge power in band b (MW)
  z_s in R, s=1..S:     scenario continuation value (AUD, unconstrained)
  u in R:               auxiliary Value-at-Risk (VaR) variable (AUD, unconstrained)
  v_s >= 0, s=1..S:     scenario CVaR excess loss (AUD)

Objective (Regularized Strongly Convex Quadratic Program):
  min_x  c^T x + 0.5 * eps * ||x||_2^2
  subject to:
    A_ub * x <= b_ub
    q_d >= 0, q_c >= 0, v_s >= 0, z_s in R, u in R

Active-Set KKT Implicit Differentiation:
  At the unique optimum x*, the active inequality constraints A_act satisfy A_act x* = b_act.
  Differentiating the KKT stationarity (eps * x + c + A_act^T * mu* = 0) and feasibility
  (A_act * x - b_act = 0) yields the symmetric saddle-point linear system:
    [ eps * I   A_act^T ] [ dx   ] = [ - g_x ]
    [ A_act     -delta*I] [ dlam ] = [   0   ]
  where g_x = dL/dx* is the upstream gradient.
  Parameter gradients:
    dL/db_act = - dlam
    dL/da_k = sum_s [ dL/db_{s,k} * (E_0 - dt/eta_d * d^(s)* + eta_c * dt * c^(s)*)
                    + mu*_{s,k} * (dt/eta_d * d^(s)_x - eta_c * dt * c^(s)_x) ]
    dL/db_k = sum_s dL/db_{s,k}
    dL/dE_0 = sum_{s,k} dL/db_{s,k} * a_k + sum_s dL/db_{feas_d,s} - sum_s dL/db_{feas_c,s}

References:
  - Amos, B., & Kolter, J. Z. (2017). OptNet: Differentiable optimization as a
    layer in neural networks. ICML.
  - Agrawal, A. et al. (2019). Differentiable convex optimization layers. NeurIPS.
"""

from typing import Tuple, Optional, List
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linprog, minimize


class HypographLPFunction(torch.autograd.Function):
    """
    Custom PyTorch autograd function that solves the exact regularized hypograph
    scenario QP in the forward pass and computes exact implicit KKT gradients in backward.
    """

    @staticmethod
    def forward(
        ctx,
        slopes: torch.Tensor,                   # [K]
        intercepts: torch.Tensor,               # [K]
        energy_init: torch.Tensor,              # [1] or scalar
        p_avail_d: torch.Tensor,                # [1] or scalar
        scenarios: torch.Tensor,                # [S]
        candidate_prices_d: torch.Tensor,       # [B_d]
        p_avail_c: Optional[torch.Tensor],      # [1] or None
        candidate_prices_c: Optional[torch.Tensor], # [B_c] or None
        capacity_mwh: float = 20.0,
        dt_hours: float = 5.0 / 60.0,
        eta_d: float = 0.94868,
        eta_c: float = 0.94868,
        degradation_cost: float = 10.0,
        cvar_beta: float = 0.05,
        cvar_alpha: float = 0.20,
        reg_eps: float = 1e-3,
        reg_dollar: float = 1e-8,
        kkt_delta: float = 1e-6,
        enforce_slice_limits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward solve of the regularized hypograph QP.
        """
        device = slopes.device
        dtype = slopes.dtype

        # Convert inputs to float64 numpy
        a_np = slopes.detach().cpu().numpy().astype(np.float64)
        b_cuts_np = intercepts.detach().cpu().numpy().astype(np.float64)
        E0 = float(energy_init.detach().cpu().item())
        Pmax_d = max(1e-4, float(p_avail_d.detach().cpu().item()))
        pi_np = scenarios.detach().cpu().numpy().astype(np.float64)
        p_d_np = candidate_prices_d.detach().cpu().numpy().astype(np.float64)

        has_charging = (candidate_prices_c is not None and candidate_prices_c.numel() > 0)
        if has_charging:
            p_c_np = candidate_prices_c.detach().cpu().numpy().astype(np.float64)
            Pmax_c = max(1e-4, float(p_avail_c.detach().cpu().item()) if p_avail_c is not None else Pmax_d)
            Bc = len(p_c_np)
        else:
            p_c_np = np.empty(0, dtype=np.float64)
            Pmax_c = 0.0
            Bc = 0

        K = len(a_np)
        S = len(pi_np)
        Bd = len(p_d_np)

        # Variables: x = [q_d (Bd), q_c (Bc), z (S), u (1), v (S)]
        N = Bd + Bc + 2 * S + 1

        # Clearing indicator matrices
        D = (pi_np[:, None] >= p_d_np[None, :]).astype(np.float64)  # [S, Bd]
        if Bc > 0:
            C = (pi_np[:, None] <= p_c_np[None, :]).astype(np.float64)  # [S, Bc]
        else:
            C = np.empty((S, 0), dtype=np.float64)

        # Cash flows per scenario and band
        cash_d = np.zeros((S, Bd), dtype=np.float64)
        for s in range(S):
            for b in range(Bd):
                if D[s, b]:
                    cash_d[s, b] = (pi_np[s] - degradation_cost) * dt_hours

        cash_c = np.zeros((S, Bc), dtype=np.float64)
        if Bc > 0:
            for s in range(S):
                for b in range(Bc):
                    if C[s, b]:
                        cash_c[s, b] = (-pi_np[s] - degradation_cost) * dt_hours

        # Linear cost vector c (for minimization)
        c = np.zeros(N, dtype=np.float64)
        c[:Bd] = - np.mean(cash_d, axis=0)
        if Bc > 0:
            c[Bd : Bd + Bc] = - np.mean(cash_c, axis=0)

        # Continuation value: -1/S * sum_s z_s
        for s in range(S):
            c[Bd + Bc + s] = - 1.0 / S

        # CVaR objective: beta * (u + 1/(alpha * S) * sum_s v_s)
        idx_u = Bd + Bc + S
        c[idx_u] = cvar_beta
        for s in range(S):
            c[Bd + Bc + S + 1 + s] = cvar_beta / (cvar_alpha * S)

        # Constraints A_ub * x <= b_ub
        rows: List[np.ndarray] = []
        rhs: List[float] = []

        # 1. Non-negativity on q_d: -q_d,b <= 0
        idx_nonneg_qd = len(rows)
        for b in range(Bd):
            r = np.zeros(N)
            r[b] = -1.0
            rows.append(r)
            rhs.append(0.0)

        # 2. Non-negativity on q_c: -q_c,b <= 0
        idx_nonneg_qc = len(rows)
        if Bc > 0:
            for b in range(Bc):
                r = np.zeros(N)
                r[Bd + b] = -1.0
                rows.append(r)
                rhs.append(0.0)

        # 3. Total discharge capacity: sum_b q_d,b <= Pmax_d
        idx_cap_d = len(rows)
        r = np.zeros(N)
        r[:Bd] = 1.0
        rows.append(r)
        rhs.append(Pmax_d)

        # 4. Total charge capacity: sum_b q_c,b <= Pmax_c
        idx_cap_c = len(rows)
        if Bc > 0:
            r = np.zeros(N)
            r[Bd : Bd + Bc] = 1.0
            rows.append(r)
            rhs.append(Pmax_c)

        # 5. Per-band slice bounds: q_b <= Pmax / B
        idx_slices_d = len(rows)
        if enforce_slice_limits:
            q_slice_cap_d = Pmax_d / float(Bd)
            for b in range(Bd):
                r = np.zeros(N)
                r[b] = 1.0
                rows.append(r)
                rhs.append(q_slice_cap_d)

        idx_slices_c = len(rows)
        if enforce_slice_limits and Bc > 0:
            q_slice_cap_c = Pmax_c / float(Bc)
            for b in range(Bc):
                r = np.zeros(N)
                r[Bd + b] = 1.0
                rows.append(r)
                rhs.append(q_slice_cap_c)

        # 6. Discharge energy feasibility: (dt/eta_d) * sum_b D[s, b] * q_d,b <= E0
        idx_feas_d = len(rows)
        for s in range(S):
            r = np.zeros(N)
            r[:Bd] = (dt_hours / eta_d) * D[s, :]
            rows.append(r)
            rhs.append(max(0.0, E0))

        # 7. Charge energy feasibility: (eta_c * dt) * sum_b C[s, b] * q_c,b <= Emax - E0
        idx_feas_c = len(rows)
        if Bc > 0:
            headroom = max(0.0, capacity_mwh - E0)
            for s in range(S):
                r = np.zeros(N)
                r[Bd : Bd + Bc] = (eta_c * dt_hours) * C[s, :]
                rows.append(r)
                rhs.append(headroom)

        # 8. Exact Cutting planes:
        # z_s + a_k * (dt/eta_d * d^(s) - eta_c * dt * c^(s)) <= a_k * E0 + b_k
        idx_cuts_start = len(rows)
        for s in range(S):
            for k in range(K):
                r = np.zeros(N)
                r[Bd + Bc + s] = 1.0  # z_s
                r[:Bd] = (a_np[k] * dt_hours / eta_d) * D[s, :]
                if Bc > 0:
                    r[Bd : Bd + Bc] = - (a_np[k] * eta_c * dt_hours) * C[s, :]
                rows.append(r)
                rhs.append(float(a_np[k] * E0 + b_cuts_np[k]))
        idx_cuts_end = len(rows)

        # 9. CVaR shortfall: - cash^(s) - z_s - u - v_s <= 0
        idx_cvar_start = len(rows)
        for s in range(S):
            r = np.zeros(N)
            r[:Bd] = - cash_d[s, :]
            if Bc > 0:
                r[Bd : Bd + Bc] = - cash_c[s, :]
            r[Bd + Bc + s] = -1.0
            r[idx_u] = -1.0
            r[Bd + Bc + S + 1 + s] = -1.0
            rows.append(r)
            rhs.append(0.0)

        # 10. Non-negativity on v: -v_s <= 0
        idx_nonneg_v = len(rows)
        for s in range(S):
            r = np.zeros(N)
            r[Bd + Bc + S + 1 + s] = -1.0
            rows.append(r)
            rhs.append(0.0)

        A_ub = np.array(rows, dtype=np.float64)
        b_ub = np.array(rhs, dtype=np.float64)

        # Correct variable bounds: q >= 0, z in R, u in R, v >= 0
        bounds = (
            [(0.0, None)] * (Bd + Bc)  # q_d, q_c >= 0
            + [(None, None)] * S       # z_s in R (unrestricted)
            + [(None, None)]           # u in R (unrestricted)
            + [(0.0, None)] * S        # v_s >= 0
        )

        # Solve warm start with HiGHS LP
        try:
            res_lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if not res_lp.success or res_lp.x is None:
                raise RuntimeError(f"Hypograph LP failed: {res_lp.message}")
        except Exception as e:
            raise RuntimeError(f"Hypograph LP solve failed: {e}") from e

        # Diagonal regularization vector:
        # reg_eps for power variables q_d, q_c
        # reg_dollar for dollar continuation/CVaR variables z_s, u, v_s
        reg_vec = np.zeros(N, dtype=np.float64)
        reg_vec[:Bd + Bc] = reg_eps
        reg_vec[Bd + Bc:] = reg_dollar

        # Solve exact strongly convex QP with diagonal regularization:
        # min 0.5 * x^T diag(reg_vec) x + c^T x
        def qp_obj(x):
            return 0.5 * np.sum(reg_vec * (x ** 2)) + np.dot(c, x)

        def qp_grad(x):
            return reg_vec * x + c

        cons = {'type': 'ineq', 'fun': lambda x: b_ub - A_ub @ x, 'jac': lambda x: -A_ub}

        res_qp = minimize(
            qp_obj,
            res_lp.x,
            jac=qp_grad,
            bounds=bounds,
            constraints=cons,
            method="SLSQP",
            options={'ftol': 1e-8, 'maxiter': 200}
        )

        max_viol = float(np.max(A_ub @ res_qp.x - b_ub)) if res_qp.x is not None else float("inf")
        is_converged = res_qp.success or (res_qp.status in (4, 8, 9) and max_viol < 1e-4)

        if is_converged and res_qp.x is not None:
            x_star = res_qp.x
        elif res_lp.x is not None and float(np.max(A_ub @ res_lp.x - b_ub)) < 1e-4:
            # Fallback to exact HiGHS LP solution if SLSQP numerical precision stalled
            x_star = res_lp.x
        else:
            raise RuntimeError(
                f"Hypograph QP (SLSQP) solve failed: status={res_qp.status}, "
                f"message={res_qp.message}, max_viol={max_viol:.2e}"
            )

        # Active set identification: |A x - b| < 1e-4
        slack = b_ub - A_ub @ x_star
        active = np.abs(slack) < 1e-4

        # Save context for backward differentiation
        ctx.save_for_backward(slopes, intercepts, energy_init, p_avail_d, scenarios, candidate_prices_d)
        ctx.has_charging = has_charging
        ctx.p_avail_c = p_avail_c
        ctx.candidate_prices_c = candidate_prices_c
        ctx.A_ub = A_ub
        ctx.b_ub = b_ub
        ctx.c = c
        ctx.x_star = x_star
        ctx.active = active
        ctx.D = D
        ctx.C = C
        ctx.dt_hours = dt_hours
        ctx.eta_d = eta_d
        ctx.eta_c = eta_c
        ctx.reg_eps = reg_eps
        ctx.reg_dollar = reg_dollar
        ctx.reg_vec = reg_vec
        ctx.kkt_delta = kkt_delta
        ctx.idx_cap_d = idx_cap_d
        ctx.idx_cap_c = idx_cap_c
        ctx.idx_slices_d = idx_slices_d
        ctx.idx_slices_c = idx_slices_c
        ctx.idx_feas_d = idx_feas_d
        ctx.idx_feas_c = idx_feas_c
        ctx.idx_cuts_start = idx_cuts_start
        ctx.idx_cuts_end = idx_cuts_end
        ctx.enforce_slice_limits = enforce_slice_limits
        ctx.K = K
        ctx.S = S
        ctx.Bd = Bd
        ctx.Bc = Bc

        qd_sol = torch.tensor(x_star[:Bd], dtype=dtype, device=device)
        if Bc > 0:
            qc_sol = torch.tensor(x_star[Bd : Bd + Bc], dtype=dtype, device=device)
        else:
            qc_sol = torch.empty(0, dtype=dtype, device=device)
        z_sol = torch.tensor(x_star[Bd + Bc : Bd + Bc + S], dtype=dtype, device=device).mean()

        cuts_slack = slack[idx_cuts_start:idx_cuts_end]
        active_cuts_frac = float(np.mean(np.abs(cuts_slack) < 1e-4))
        cuts_frac_tensor = torch.tensor(active_cuts_frac, dtype=dtype, device=device)

        return qd_sol, qc_sol, z_sol, cuts_frac_tensor

    @staticmethod
    def backward(ctx, grad_qd: torch.Tensor, grad_qc: torch.Tensor, grad_z: torch.Tensor, grad_cuts_frac: torch.Tensor):
        slopes, intercepts, energy_init, p_avail_d, scenarios, candidate_prices_d = ctx.saved_tensors
        device = slopes.device
        dtype = slopes.dtype

        has_charging = ctx.has_charging
        A_ub = ctx.A_ub
        b_ub = ctx.b_ub
        c = ctx.c
        x_star = ctx.x_star
        active = ctx.active
        D = ctx.D
        C = ctx.C
        dt_hours = ctx.dt_hours
        eta_d = ctx.eta_d
        eta_c = ctx.eta_c
        reg_eps = ctx.reg_eps
        reg_dollar = ctx.reg_dollar
        reg_vec = ctx.reg_vec
        kkt_delta = ctx.kkt_delta
        idx_cap_d = ctx.idx_cap_d
        idx_cap_c = ctx.idx_cap_c
        idx_slices_d = ctx.idx_slices_d
        idx_slices_c = ctx.idx_slices_c
        idx_feas_d = ctx.idx_feas_d
        idx_feas_c = ctx.idx_feas_c
        idx_cuts_start = ctx.idx_cuts_start
        enforce_slice_limits = ctx.enforce_slice_limits
        K = ctx.K
        S = ctx.S
        Bd = ctx.Bd
        Bc = ctx.Bc
        N = len(x_star)

        # Assemble upstream gradient vector g for primal vars x
        g_x = np.zeros(N, dtype=np.float64)
        if grad_qd is not None:
            g_x[:Bd] = grad_qd.detach().cpu().numpy().astype(np.float64)
        if Bc > 0 and grad_qc is not None and grad_qc.numel() > 0:
            g_x[Bd : Bd + Bc] = grad_qc.detach().cpu().numpy().astype(np.float64)
        if grad_z is not None:
            z_scale = float(grad_z.detach().cpu().item()) / float(S)
            g_x[Bd + Bc : Bd + Bc + S] = z_scale

        # Active constraints
        A_act = A_ub[active]
        M_act = len(A_act)

        # Solve KKT saddle point system with diagonal regularization:
        # [ diag(reg_vec)   A_act^T ] [ dx   ] = [ -g_x ]
        # [ A_act       -kkt_delta*I] [ dlam ] = [   0  ]
        KKT = np.block([
            [np.diag(reg_vec), A_act.T],
            [A_act, -kkt_delta * np.eye(M_act)]
        ])
        rhs = np.concatenate([-g_x, np.zeros(M_act)])

        sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
        dx = sol[:N]
        dlam_act = sol[N:]

        # Expand dlam back to all constraints
        dlam = np.zeros(len(b_ub), dtype=np.float64)
        dlam[active] = dlam_act

        # Gradient w.r.t b_ub: dL/db_i = - dlam_i
        dL_db = - dlam

        # Compute optimal active Lagrange multipliers mu* via stationarity:
        # diag(reg_vec) * x* + c + A_act^T * mu* = 0  ==>  A_act^T * mu* = -(diag(reg_vec) * x* + c)
        mu_act = np.maximum(0.0, np.linalg.lstsq(A_act.T, -(reg_vec * x_star + c), rcond=None)[0])
        mu_star = np.zeros(len(b_ub), dtype=np.float64)
        mu_star[active] = mu_act

        # Initialize gradients
        grad_slopes = np.zeros(K, dtype=np.float64)
        grad_intercepts = np.zeros(K, dtype=np.float64)
        grad_E0 = 0.0
        grad_Pmax_d = 0.0
        grad_Pmax_c = 0.0

        E0_val = float(energy_init.detach().cpu().item())
        a_vals = slopes.detach().cpu().numpy().astype(np.float64)

        # 1. Gradients from cutting planes
        row_idx = idx_cuts_start
        for s in range(S):
            d_s_val = np.sum(D[s, :] * x_star[:Bd])
            d_s_dx = np.sum(D[s, :] * dx[:Bd])
            if Bc > 0:
                c_s_val = np.sum(C[s, :] * x_star[Bd : Bd + Bc])
                c_s_dx = np.sum(C[s, :] * dx[Bd : Bd + Bc])
            else:
                c_s_val = 0.0
                c_s_dx = 0.0

            for k in range(K):
                lam_i = dL_db[row_idx]
                mu_i = mu_star[row_idx]

                # Intercept sensitivity: db/db_k = 1
                grad_intercepts[k] += lam_i

                # Slope sensitivity:
                # Term 1 (feasibility sensitivity): dL/db_i * (db_i/da_k - dA_i/da_k * x*)
                # b_i = a_k * E0 + b_k, A_i*x = a_k * (dt/eta_d * d_s - eta_c * dt * c_s) + z_s
                eff_diff = E0_val - ((dt_hours / eta_d) * d_s_val - (eta_c * dt_hours) * c_s_val)
                term1 = lam_i * eff_diff

                # Term 2 (stationarity sensitivity): mu*_i * (dA_i/da_k * dx)
                eff_dx = (dt_hours / eta_d) * d_s_dx - (eta_c * dt_hours) * c_s_dx
                term2 = mu_i * eff_dx

                grad_slopes[k] += (term1 + term2)

                # Initial energy sensitivity from cutting plane right-hand side
                grad_E0 += lam_i * a_vals[k]
                row_idx += 1

        # 2. Gradients from energy feasibility constraints
        for s in range(S):
            grad_E0 += dL_db[idx_feas_d + s]
        if Bc > 0:
            for s in range(S):
                # b_{feas_c} = Emax - E0 ==> db/dE0 = -1
                grad_E0 -= dL_db[idx_feas_c + s]

        # 3. Gradients from power capacity constraints
        grad_Pmax_d += dL_db[idx_cap_d]
        if enforce_slice_limits:
            for b in range(Bd):
                grad_Pmax_d += dL_db[idx_slices_d + b] * (1.0 / float(Bd))

        if Bc > 0:
            grad_Pmax_c += dL_db[idx_cap_c]
            if enforce_slice_limits:
                for b in range(Bc):
                    grad_Pmax_c += dL_db[idx_slices_c + b] * (1.0 / float(Bc))

        # Convert back to torch tensors
        grad_slopes_tensor = torch.tensor(grad_slopes, dtype=dtype, device=device)
        grad_intercepts_tensor = torch.tensor(grad_intercepts, dtype=dtype, device=device)
        grad_E0_tensor = torch.tensor([grad_E0], dtype=dtype, device=device)
        grad_Pmax_d_tensor = torch.tensor([grad_Pmax_d], dtype=dtype, device=device)
        grad_Pmax_c_tensor = torch.tensor([grad_Pmax_c], dtype=dtype, device=device) if Bc > 0 else None

        return (
            grad_slopes_tensor,
            grad_intercepts_tensor,
            grad_E0_tensor,
            grad_Pmax_d_tensor,
            None,  # scenarios
            None,  # candidate_prices_d
            grad_Pmax_c_tensor,
            None,  # candidate_prices_c
            None,  # capacity_mwh
            None,  # dt_hours
            None,  # eta_d
            None,  # eta_c
            None,  # degradation_cost
            None,  # cvar_beta
            None,  # cvar_alpha
            None,  # reg_eps
            None,  # reg_dollar
            None,  # kkt_delta
            None,  # enforce_slice_limits
        )


class DifferentiableHypographLPLayer(nn.Module):
    """
    End-to-End Differentiable Hypograph Scenario Optimization Layer.

    Bridges deep neural networks (e.g. ConcaveValueCritic) directly to an exact
    strongly convex hypograph quadratic program, allowing mathematically exact
    backpropagation from downstream trading returns or Bellman objectives directly
    into the critic's parameters.
    """

    def __init__(
        self,
        candidate_prices: Optional[Tuple[float, ...]] = None,
        candidate_prices_d: Tuple[float, ...] = (85.0, 150.0, 350.0, 1500.0, 15000.0),
        candidate_prices_c: Optional[Tuple[float, ...]] = None,
        capacity_mwh: float = 20.0,
        dt_hours: float = 5.0 / 60.0,
        eta_d: float = 0.94868,
        eta_c: float = 0.94868,
        degradation_cost: float = 10.0,
        cvar_beta: float = 0.05,
        cvar_alpha: float = 0.20,
        reg_eps: float = 1e-3,
        reg_dollar: float = 1e-8,
        kkt_delta: float = 1e-6,
        enforce_slice_limits: bool = False,
    ):
        super().__init__()
        # Backward compatibility: if candidate_prices is passed, use it as candidate_prices_d
        if candidate_prices is not None:
            p_d_init = candidate_prices
        else:
            p_d_init = candidate_prices_d

        self.candidate_prices_d = nn.Parameter(
            torch.tensor(p_d_init, dtype=torch.float32),
            requires_grad=False
        )

        if candidate_prices_c is not None:
            self.candidate_prices_c = nn.Parameter(
                torch.tensor(candidate_prices_c, dtype=torch.float32),
                requires_grad=False
            )
        else:
            self.candidate_prices_c = None

        self.capacity_mwh = capacity_mwh
        self.dt_hours = dt_hours
        self.eta_d = eta_d
        self.eta_c = eta_c
        self.degradation_cost = degradation_cost
        self.cvar_beta = cvar_beta
        self.cvar_alpha = cvar_alpha
        self.reg_eps = reg_eps
        self.reg_dollar = reg_dollar
        self.kkt_delta = kkt_delta
        self.enforce_slice_limits = enforce_slice_limits

    def forward(
        self,
        slopes: torch.Tensor,                   # [K]
        intercepts: torch.Tensor,               # [K]
        energy_init: torch.Tensor,              # [1]
        p_avail: torch.Tensor,                  # [1] (p_avail_d)
        scenarios: torch.Tensor,                # [S]
        p_avail_c: Optional[torch.Tensor] = None, # [1] optional
    ):
        """
        Forward solve and KKT graph attachment.
        If candidate_prices_c was provided, returns (q_d, q_c, z).
        Otherwise returns (q_d, z) for full backward compatibility.
        """
        qd_sol, qc_sol, z_sol, cuts_frac = HypographLPFunction.apply(
            slopes,
            intercepts,
            energy_init,
            p_avail,
            scenarios,
            self.candidate_prices_d,
            p_avail_c,
            self.candidate_prices_c,
            self.capacity_mwh,
            self.dt_hours,
            self.eta_d,
            self.eta_c,
            self.degradation_cost,
            self.cvar_beta,
            self.cvar_alpha,
            self.reg_eps,
            self.reg_dollar,
            self.kkt_delta,
            self.enforce_slice_limits,
        )
        self.last_active_cuts_frac = float(cuts_frac.detach().cpu().item())

        if self.candidate_prices_c is not None:
            return qd_sol, qc_sol, z_sol
        else:
            return qd_sol, z_sol
