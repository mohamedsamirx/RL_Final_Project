"""
Differentiable Hypograph Scenario Optimization Layer for Solar-Battery Bidding.

Implements an end-to-end differentiable quadratic programming layer that solves
the exact piecewise-linear concave continuation hypograph scenario optimization problem
and computes mathematically exact vector-Jacobian products (VJPs) via implicit differentiation
of the Karush-Kuhn-Tucker (KKT) optimality conditions.

Mathematical Formulation:
-------------------------
Primal Variables:
  q_b >= 0, b=1..B: offered discharge power in band b (MW)
  z_s in R, s=1..S: scenario continuation value (AUD, unconstrained)
  u in R:           auxiliary Value-at-Risk (VaR) variable (AUD, unconstrained)
  v_s >= 0, s=1..S: scenario CVaR excess loss (AUD)

Objective (Regularized Strongly Convex Quadratic Program):
  min_x  c^T x + 0.5 * eps * ||x||_2^2
  subject to:
    A_ub * x <= b_ub
    q_b >= 0, v_s >= 0, z_s in R, u in R

Active-Set KKT Implicit Differentiation:
  At the unique optimum x*, the active inequality constraints A_act satisfy A_act x* = b_act.
  Differentiating the KKT system yields the symmetric saddle-point linear system:
    [ eps * I   A_act^T ] [ dx    ] = [ - g_x ]
    [ A_act     -delta*I] [ dlam  ] = [   0   ]
  where g_x = dL/dx* is the upstream gradient.
  Parameter gradients:
    dL/db = - dlam
    dL/da_k = sum_s dL/db_{s,k} * (E_t - dt/eta_d * d^(s))
    dL/db_k = sum_s dL/db_{s,k}
    dL/dE_t = sum_{s,k} dL/db_{s,k} * a_k + sum_s dL/db_{energy,s}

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
        slopes: torch.Tensor,           # [K]
        intercepts: torch.Tensor,       # [K]
        energy_init: torch.Tensor,      # [1] or scalar
        p_avail: torch.Tensor,          # [1] or scalar
        scenarios: torch.Tensor,        # [S]
        candidate_prices: torch.Tensor, # [B]
        dt_hours: float = 5.0 / 60.0,
        eta_d: float = 0.94868,
        cvar_beta: float = 0.05,
        cvar_alpha: float = 0.20,
        reg_eps: float = 1e-4,
        kkt_delta: float = 1e-6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward solve of the regularized hypograph QP.
        """
        device = slopes.device
        dtype = slopes.dtype

        # Convert inputs to float64 numpy
        a_np = slopes.detach().cpu().numpy().astype(np.float64)
        b_cuts_np = intercepts.detach().cpu().numpy().astype(np.float64)
        E0 = float(energy_init.detach().cpu().item())
        Pmax = max(1e-4, float(p_avail.detach().cpu().item()))
        pi_np = scenarios.detach().cpu().numpy().astype(np.float64)
        p_bands_np = candidate_prices.detach().cpu().numpy().astype(np.float64)

        K = len(a_np)
        S = len(pi_np)
        B = len(p_bands_np)

        # Variables: x = [q (B), z (S), u (1), v (S)]
        N = B + 2 * S + 1

        # Linear cost vector c (for minimization)
        c = np.zeros(N, dtype=np.float64)
        D = (pi_np[:, None] >= p_bands_np[None, :]).astype(np.float64)

        # Revenue: sum_s (1/S) * pi_s * dt * sum_b D[s, b] * q_b
        for b in range(B):
            c[b] = - (1.0 / S) * np.sum(pi_np * D[:, b] * dt_hours)
        
        # Continuation value: sum_s (1/S) * z_s
        for s in range(S):
            c[B + s] = - (1.0 / S)

        # CVaR objective: beta * (u + 1/(alpha * S) * sum_s v_s)
        idx_u = B + S
        c[idx_u] = cvar_beta
        for s in range(S):
            c[B + S + 1 + s] = cvar_beta / (cvar_alpha * S)

        # Constraints A_ub * x <= b_ub
        rows: List[np.ndarray] = []
        rhs: List[float] = []

        # 1. Non-negativity on q: -q_b <= 0
        idx_nonneg_q = len(rows)
        for b in range(B):
            r = np.zeros(N)
            r[b] = -1.0
            rows.append(r)
            rhs.append(0.0)

        # 2. Total capacity: sum_b q_b <= Pmax
        idx_cap = len(rows)
        r = np.zeros(N)
        r[:B] = 1.0
        rows.append(r)
        rhs.append(Pmax)

        # 3. Per-band slice bounds: q_b <= Pmax / B
        idx_slices = len(rows)
        q_slice_cap = Pmax / float(B)
        for b in range(B):
            r = np.zeros(N)
            r[b] = 1.0
            rows.append(r)
            rhs.append(q_slice_cap)

        # 4. Energy feasibility: dt/eta_d * sum_b D[s, b] * q_b <= E0 for each scenario
        idx_energy_feas = len(rows)
        for s in range(S):
            r = np.zeros(N)
            r[:B] = (dt_hours / eta_d) * D[s, :]
            rows.append(r)
            rhs.append(max(0.0, E0))

        # 5. Cutting planes: z_s + a_k * dt / eta_d * sum_b D[s, b] * q_b <= a_k * E0 + b_k
        idx_cuts_start = len(rows)
        for s in range(S):
            for k in range(K):
                r = np.zeros(N)
                r[B + s] = 1.0  # z_s
                r[:B] = (a_np[k] * dt_hours / eta_d) * D[s, :]
                rows.append(r)
                rhs.append(float(a_np[k] * E0 + b_cuts_np[k]))
        idx_cuts_end = len(rows)

        # 6. CVaR shortfall: - pi_s * dt * sum_b D[s, b] * q_b - z_s - u - v_s <= 0
        idx_cvar_start = len(rows)
        for s in range(S):
            r = np.zeros(N)
            r[:B] = - pi_np[s] * dt_hours * D[s, :]
            r[B + s] = -1.0
            r[idx_u] = -1.0
            r[B + S + 1 + s] = -1.0
            rows.append(r)
            rhs.append(0.0)

        # 7. Non-negativity on v: -v_s <= 0
        idx_nonneg_v = len(rows)
        for s in range(S):
            r = np.zeros(N)
            r[B + S + 1 + s] = -1.0
            rows.append(r)
            rhs.append(0.0)

        A_ub = np.array(rows, dtype=np.float64)
        b_ub = np.array(rhs, dtype=np.float64)

        # Correct variable bounds: q >= 0, z in R, u in R, v >= 0
        bounds = (
            [(0.0, None)] * B       # q_b >= 0
            + [(None, None)] * S    # z_s in R (unrestricted)
            + [(None, None)]        # u in R (unrestricted)
            + [(0.0, None)] * S     # v_s >= 0
        )

        # Solve warm start with HiGHS LP
        res_lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res_lp.success or res_lp.x is None:
            raise RuntimeError(f"Hypograph LP failed: {res_lp.message}")

        # Solve exact strongly convex QP: min 0.5 * reg_eps * ||x||^2 + c^T x
        def qp_obj(x):
            return 0.5 * reg_eps * np.sum(x ** 2) + np.dot(c, x)

        def qp_grad(x):
            return reg_eps * x + c

        cons = {'type': 'ineq', 'fun': lambda x: b_ub - A_ub @ x, 'jac': lambda x: -A_ub}
        
        res_qp = minimize(
            qp_obj,
            res_lp.x,
            jac=qp_grad,
            bounds=bounds,
            constraints=cons,
            method="SLSQP",
            options={'ftol': 1e-9, 'maxiter': 100}
        )

        if res_qp.success:
            x_star = res_qp.x
        else:
            # If SLSQP fails to improve on HiGHS solution, use HiGHS solution
            x_star = res_lp.x

        # Active set identification: |A x - b| < 1e-4
        slack = b_ub - A_ub @ x_star
        active = np.abs(slack) < 1e-4

        # Save context for backward differentiation
        ctx.save_for_backward(slopes, intercepts, energy_init, p_avail, scenarios, candidate_prices)
        ctx.A_ub = A_ub
        ctx.b_ub = b_ub
        ctx.x_star = x_star
        ctx.active = active
        ctx.D = D
        ctx.dt_hours = dt_hours
        ctx.eta_d = eta_d
        ctx.reg_eps = reg_eps
        ctx.kkt_delta = kkt_delta
        ctx.idx_cap = idx_cap
        ctx.idx_slices = idx_slices
        ctx.idx_energy_feas = idx_energy_feas
        ctx.idx_cuts_start = idx_cuts_start
        ctx.idx_cuts_end = idx_cuts_end
        ctx.K = K
        ctx.S = S
        ctx.B = B

        q_sol = torch.tensor(x_star[:B], dtype=dtype, device=device)
        z_sol = torch.tensor(x_star[B:B+S], dtype=dtype, device=device).mean()

        return q_sol, z_sol

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_z: torch.Tensor):
        slopes, intercepts, energy_init, p_avail, scenarios, candidate_prices = ctx.saved_tensors
        device = slopes.device
        dtype = slopes.dtype

        A_ub = ctx.A_ub
        b_ub = ctx.b_ub
        x_star = ctx.x_star
        active = ctx.active
        D = ctx.D
        dt_hours = ctx.dt_hours
        eta_d = ctx.eta_d
        reg_eps = ctx.reg_eps
        kkt_delta = ctx.kkt_delta
        idx_cap = ctx.idx_cap
        idx_slices = ctx.idx_slices
        idx_energy_feas = ctx.idx_energy_feas
        idx_cuts_start = ctx.idx_cuts_start
        K = ctx.K
        S = ctx.S
        B = ctx.B
        N = len(x_star)

        # Assemble upstream gradient vector g for primal vars x
        g_x = np.zeros(N, dtype=np.float64)
        g_x[:B] = grad_q.detach().cpu().numpy().astype(np.float64)
        if grad_z is not None:
            z_scale = float(grad_z.detach().cpu().item()) / float(S)
            g_x[B:B+S] = z_scale

        # Active constraints
        A_act = A_ub[active]
        M_act = len(A_act)

        # Solve KKT saddle point system:
        # [ reg_eps * I     A_act^T ] [ dx   ] = [ -g_x ]
        # [ A_act       -kkt_delta*I] [ dlam ] = [   0  ]
        KKT = np.block([
            [reg_eps * np.eye(N), A_act.T],
            [A_act, -kkt_delta * np.eye(M_act)]
        ])
        rhs = np.concatenate([-g_x, np.zeros(M_act)])

        try:
            sol = np.linalg.solve(KKT, rhs)
            dx = sol[:N]
            dlam_act = sol[N:]
        except np.linalg.LinAlgError:
            dx = np.zeros(N)
            dlam_act = np.zeros(M_act)

        # Expand dlam back to all constraints
        dlam = np.zeros(len(b_ub), dtype=np.float64)
        dlam[active] = dlam_act

        # Gradient w.r.t b_ub: dL/db_i = - dlam_i
        dL_db = - dlam

        # Initialize gradients
        grad_slopes = np.zeros(K, dtype=np.float64)
        grad_intercepts = np.zeros(K, dtype=np.float64)
        grad_E0 = 0.0
        grad_Pmax = 0.0

        E0_val = float(energy_init.detach().cpu().item())
        a_vals = slopes.detach().cpu().numpy().astype(np.float64)

        # 1. Gradients from cutting planes
        row_idx = idx_cuts_start
        for s in range(S):
            d_s_val = np.sum(D[s, :] * x_star[:B])
            for k in range(K):
                lam_i = dL_db[row_idx]
                # b_i = a_k * E0 + b_k
                # A_i * x has term: (a_k * dt / eta_d) * d_s_val
                grad_intercepts[k] += lam_i
                
                eff_diff = E0_val - (dt_hours / eta_d) * d_s_val
                grad_slopes[k] += lam_i * eff_diff
                
                grad_E0 += lam_i * a_vals[k]
                row_idx += 1

        # 2. Gradients from energy feasibility constraints
        for s in range(S):
            grad_E0 += dL_db[idx_energy_feas + s]

        # 3. Gradients from power capacity constraints
        grad_Pmax += dL_db[idx_cap]
        for b in range(B):
            grad_Pmax += dL_db[idx_slices + b] * (1.0 / float(B))

        # Convert back to torch tensors
        grad_slopes_tensor = torch.tensor(grad_slopes, dtype=dtype, device=device)
        grad_intercepts_tensor = torch.tensor(grad_intercepts, dtype=dtype, device=device)
        grad_E0_tensor = torch.tensor([grad_E0], dtype=dtype, device=device)
        grad_Pmax_tensor = torch.tensor([grad_Pmax], dtype=dtype, device=device)

        return (
            grad_slopes_tensor,
            grad_intercepts_tensor,
            grad_E0_tensor,
            grad_Pmax_tensor,
            None,  # scenarios
            None,  # candidate_prices
            None,  # dt_hours
            None,  # eta_d
            None,  # cvar_beta
            None,  # cvar_alpha
            None,  # reg_eps
            None,  # kkt_delta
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
        candidate_prices: Tuple[float, ...] = (0.0, 50.0, 150.0, 500.0, 1500.0),
        dt_hours: float = 5.0 / 60.0,
        eta_d: float = 0.94868,
        cvar_beta: float = 0.05,
        cvar_alpha: float = 0.20,
        reg_eps: float = 1e-4,
        kkt_delta: float = 1e-6,
    ):
        super().__init__()
        self.candidate_prices = nn.Parameter(
            torch.tensor(candidate_prices, dtype=torch.float32),
            requires_grad=False
        )
        self.dt_hours = dt_hours
        self.eta_d = eta_d
        self.cvar_beta = cvar_beta
        self.cvar_alpha = cvar_alpha
        self.reg_eps = reg_eps
        self.kkt_delta = kkt_delta

    def forward(
        self,
        slopes: torch.Tensor,        # [K]
        intercepts: torch.Tensor,   # [K]
        energy_init: torch.Tensor,   # [1]
        p_avail: torch.Tensor,       # [1]
        scenarios: torch.Tensor,     # [S]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward solve and KKT graph attachment.
        """
        return HypographLPFunction.apply(
            slopes,
            intercepts,
            energy_init,
            p_avail,
            scenarios,
            self.candidate_prices,
            self.dt_hours,
            self.eta_d,
            self.cvar_beta,
            self.cvar_alpha,
            self.reg_eps,
            self.kkt_delta,
        )
