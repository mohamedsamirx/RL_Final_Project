"""
Differentiable Hypograph Scenario Optimization Layer for Solar-Battery Bidding.

Implements an end-to-end differentiable quadratic programming (QP) layer that
solves the regularized hypograph scenario optimization problem and computes
vector-Jacobian products (VJPs) by implicit differentiation of the
Karush-Kuhn-Tucker (KKT) optimality conditions.

V18 correctness contract
------------------------
1. The forward problem is always the regularized QP

       min_x  0.5 * x^T H x + c^T x
       s.t.   A x <= b

   with H = diag(reg_vec) positive definite.  The LP relaxation is used only as
   a numerical warm start for the SciPy path; an LP solution is never returned
   as the final primal point and is never paired with QP KKT gradients.
2. Every accepted forward solution is certified against the full KKT system:
   primal feasibility, dual feasibility, stationarity and complementarity.
   If certification fails the layer raises ``QPKKTCertificationError`` (default)
   or, when explicitly requested, records the sample and returns zero
   parameter gradients.  It never silently substitutes a different problem.
3. The backward pass differentiates the certified QP KKT system.  The active
   set and dual multipliers come from the same certified forward solution.

Mathematical formulation
------------------------
Primal variables:
  q_d,b >= 0, b=1..B_d: offered discharge power in band b (MW)
  q_c,b >= 0, b=1..B_c: offered charge power in band b (MW)
  z_s in R, s=1..S:     scenario continuation value (AUD, unconstrained)
  u in R:               auxiliary Value-at-Risk (VaR) variable (AUD, unconstrained)
  v_s >= 0, s=1..S:     scenario CVaR excess loss (AUD)

Active-set KKT implicit differentiation:
  At the unique optimum x*, the active inequality constraints A_act satisfy
  A_act x* = b_act.  Differentiating stationarity
  (H x* + c + A_act^T mu* = 0) and feasibility (A_act x* = b_act) yields

      [ H     A_act^T ] [ dx   ] = [ -g_x ]
      [ A_act -delta I ] [ dlam ] = [   0  ]

  where g_x is the upstream gradient and delta is a tiny numerical
  regularization (default 1e-10, not a modeling device).  Parameter gradients
  follow from the same adjoint solution.

References
----------
- Amos, B., & Kolter, J. Z. (2017). OptNet: Differentiable optimization as a
  layer in neural networks. ICML.
- Agrawal, A. et al. (2019). Differentiable convex optimization layers. NeurIPS.
- Clarabel: interior-point conic solver used as the independent forward solver.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse
from scipy.optimize import linprog, minimize, nnls

try:  # Clarabel is the default certified QP solver when available.
    import clarabel
except ImportError:  # pragma: no cover - exercised only in minimal installs
    clarabel = None


class QPKKTCertificationError(RuntimeError):
    """Raised when a forward QP solution does not satisfy the full KKT system."""

    def __init__(self, message: str, diagnostics: Dict[str, Any]):
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass
class HypographQP:
    """Dense matrices describing one regularized hypograph QP."""

    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    reg_vec: np.ndarray
    D: np.ndarray
    C: np.ndarray
    idx_cap_d: int
    idx_cap_c: int
    idx_slices_d: int
    idx_slices_c: int
    idx_feas_d: int
    idx_feas_c: int
    idx_reserve_d: int
    n_reserve_rows: int
    idx_cuts_start: int
    idx_cuts_end: int
    K: int
    S: int
    Bd: int
    Bc: int
    N: int
    has_charging: bool
    dt_hours: float
    eta_d: float
    eta_c: float


_LAST_DIAGNOSTICS: Dict[str, Any] = {}
_KKT_FAILURES = 0


def get_last_diagnostics() -> Dict[str, Any]:
    """Return a copy of the most recent forward-solve diagnostics."""
    return dict(_LAST_DIAGNOSTICS)


def get_kkt_failure_count() -> int:
    """Number of samples that failed certification and were zero-gradiented."""
    return int(_KKT_FAILURES)


def build_hypograph_qp(
    slopes: np.ndarray,
    intercepts: np.ndarray,
    energy_init: float,
    p_avail_d: float,
    scenarios: np.ndarray,
    candidate_prices_d: np.ndarray,
    p_avail_c: Optional[float] = None,
    candidate_prices_c: Optional[np.ndarray] = None,
    capacity_mwh: float = 20.0,
    dt_hours: float = 5.0 / 60.0,
    eta_d: float = 0.94868,
    eta_c: float = 0.94868,
    degradation_cost: float = 10.0,
    cvar_beta: float = 0.05,
    cvar_alpha: float = 0.20,
    reg_eps: float = 1e-3,
    reg_dollar: float = 1e-8,
    enforce_slice_limits: bool = False,
    reserve_mwh: float = 0.0,
    reserve_price_threshold: float = 5000.0,
) -> HypographQP:
    """Build the exact regularized hypograph QP used by the layer.

    The builder is public so that independent tests can reconstruct the exact
    same QP and compare against an external solver without duplicating code.
    """
    a_np = np.asarray(slopes, dtype=np.float64)
    b_cuts_np = np.asarray(intercepts, dtype=np.float64)
    E0 = float(energy_init)
    Pmax_d = max(1e-4, float(p_avail_d))
    pi_np = np.asarray(scenarios, dtype=np.float64)
    p_d_np = np.asarray(candidate_prices_d, dtype=np.float64)

    has_charging = (
        candidate_prices_c is not None and np.asarray(candidate_prices_c).size > 0
    )
    if has_charging:
        p_c_np = np.asarray(candidate_prices_c, dtype=np.float64)
        Pmax_c = (
            max(1e-4, float(p_avail_c))
            if p_avail_c is not None
            else Pmax_d
        )
        Bc = len(p_c_np)
    else:
        p_c_np = np.empty(0, dtype=np.float64)
        Pmax_c = 0.0
        Bc = 0

    K = len(a_np)
    S = len(pi_np)
    Bd = len(p_d_np)
    N = Bd + Bc + 2 * S + 1

    D = (pi_np[:, None] >= p_d_np[None, :]).astype(np.float64)
    if Bc > 0:
        C = (pi_np[:, None] <= p_c_np[None, :]).astype(np.float64)
    else:
        C = np.empty((S, 0), dtype=np.float64)

    cash_d = np.zeros((S, Bd), dtype=np.float64)
    for s in range(S):
        for b in range(Bd):
            if D[s, b]:
                cash_d[s, b] = (pi_np[s] - degradation_cost) * dt_hours

    cash_c = np.zeros((S, Bc), dtype=np.float64)
    for s in range(S):
        for b in range(Bc):
            if C[s, b]:
                cash_c[s, b] = (-pi_np[s] - degradation_cost) * dt_hours

    c = np.zeros(N, dtype=np.float64)
    c[:Bd] = -np.mean(cash_d, axis=0)
    if Bc > 0:
        c[Bd : Bd + Bc] = -np.mean(cash_c, axis=0)
    for s in range(S):
        c[Bd + Bc + s] = -1.0 / S

    idx_u = Bd + Bc + S
    c[idx_u] = cvar_beta
    for s in range(S):
        c[Bd + Bc + S + 1 + s] = cvar_beta / (cvar_alpha * S)

    rows: List[np.ndarray] = []
    rhs: List[float] = []

    for b in range(Bd):
        r = np.zeros(N)
        r[b] = -1.0
        rows.append(r)
        rhs.append(0.0)

    if Bc > 0:
        for b in range(Bc):
            r = np.zeros(N)
            r[Bd + b] = -1.0
            rows.append(r)
            rhs.append(0.0)

    idx_cap_d = len(rows)
    r = np.zeros(N)
    r[:Bd] = 1.0
    rows.append(r)
    rhs.append(Pmax_d)

    idx_cap_c = len(rows)
    if Bc > 0:
        r = np.zeros(N)
        r[Bd : Bd + Bc] = 1.0
        rows.append(r)
        rhs.append(Pmax_c)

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

    idx_feas_d = len(rows)
    for s in range(S):
        r = np.zeros(N)
        r[:Bd] = (dt_hours / eta_d) * D[s, :]
        rows.append(r)
        rhs.append(max(0.0, E0))

    idx_feas_c = len(rows)
    if Bc > 0:
        headroom = max(0.0, capacity_mwh - E0)
        for s in range(S):
            r = np.zeros(N)
            r[Bd : Bd + Bc] = (eta_c * dt_hours) * C[s, :]
            rows.append(r)
            rhs.append(headroom)

    idx_reserve_d = len(rows)
    if reserve_mwh > 0.0:
        # Deterministic over every possible clearing outcome: the sum of ALL
        # lower-price discharge bands cannot consume more than E0 - reserve.
        lower_mask = (p_d_np < reserve_price_threshold).astype(np.float64)
        r = np.zeros(N)
        r[:Bd] = (dt_hours / eta_d) * lower_mask
        rows.append(r)
        rhs.append(float(max(0.0, E0 - reserve_mwh)))
    n_reserve_rows = len(rows) - idx_reserve_d

    idx_cuts_start = len(rows)
    for s in range(S):
        for k in range(K):
            r = np.zeros(N)
            r[Bd + Bc + s] = 1.0
            r[:Bd] = (a_np[k] * dt_hours / eta_d) * D[s, :]
            if Bc > 0:
                r[Bd : Bd + Bc] = -(a_np[k] * eta_c * dt_hours) * C[s, :]
            rows.append(r)
            rhs.append(float(a_np[k] * E0 + b_cuts_np[k]))
    idx_cuts_end = len(rows)

    for s in range(S):
        r = np.zeros(N)
        r[:Bd] = -cash_d[s, :]
        if Bc > 0:
            r[Bd : Bd + Bc] = -cash_c[s, :]
        r[Bd + Bc + s] = -1.0
        r[idx_u] = -1.0
        r[Bd + Bc + S + 1 + s] = -1.0
        rows.append(r)
        rhs.append(0.0)

    for s in range(S):
        r = np.zeros(N)
        r[Bd + Bc + S + 1 + s] = -1.0
        rows.append(r)
        rhs.append(0.0)

    A = np.asarray(rows, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)

    reg_vec = np.zeros(N, dtype=np.float64)
    reg_vec[: Bd + Bc] = reg_eps
    reg_vec[Bd + Bc :] = reg_dollar

    return HypographQP(
        A=A,
        b=b,
        c=c,
        reg_vec=reg_vec,
        D=D,
        C=C,
        idx_cap_d=idx_cap_d,
        idx_cap_c=idx_cap_c,
        idx_slices_d=idx_slices_d,
        idx_slices_c=idx_slices_c,
        idx_feas_d=idx_feas_d,
        idx_feas_c=idx_feas_c,
        idx_reserve_d=idx_reserve_d,
        n_reserve_rows=n_reserve_rows,
        idx_cuts_start=idx_cuts_start,
        idx_cuts_end=idx_cuts_end,
        K=K,
        S=S,
        Bd=Bd,
        Bc=Bc,
        N=N,
        has_charging=has_charging,
        dt_hours=dt_hours,
        eta_d=eta_d,
        eta_c=eta_c,
    )


def _kkt_residuals(
    reg_vec: np.ndarray,
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
) -> Dict[str, float]:
    """Scale-aware full KKT residuals for the convex QP."""
    slack = b - A @ x
    grad = reg_vec * x + c + A.T @ z
    b_scale = max(1.0, float(np.linalg.norm(b, np.inf)))
    c_scale = max(1.0, float(np.linalg.norm(c, np.inf)))
    z_scale = max(1.0, float(np.linalg.norm(z, np.inf)) if len(z) else 1.0)
    return dict(
        primal=float(max(0.0, -float(slack.min())) / b_scale),
        dual=float(max(0.0, -float(z.min())) if len(z) else 0.0),
        stationarity=float(np.linalg.norm(grad, np.inf) / c_scale),
        complementarity=float(
            np.max(np.abs(z * slack)) / (b_scale * z_scale)
        )
        if len(z)
        else 0.0,
    )


def _scipy_solve(
    reg_vec: np.ndarray,
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    active_tol: float,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray, str, int, float]:
    """Solve with SLSQP, using an LP only as a warm start.

    Returns x, duals, status text, iterations, seconds.  The duals are obtained
    from a non-negative least-squares fit on the active set.  The caller must
    certify the result; an SLSQP success flag alone is not accepted.
    """
    def objective(x: np.ndarray) -> float:
        return 0.5 * float(np.dot(reg_vec * x, x)) + float(np.dot(c, x))

    def gradient(x: np.ndarray) -> np.ndarray:
        return reg_vec * x + c

    bounds = [(None, None)] * len(c)
    t0 = time.perf_counter()
    warm = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    x0 = warm.x if warm.success and warm.x is not None else np.zeros_like(c)
    result = minimize(
        objective,
        x0,
        jac=gradient,
        constraints={"type": "ineq", "fun": lambda x: b - A @ x, "jac": lambda x: -A},
        bounds=bounds,
        method="SLSQP",
        options={"ftol": 1e-10, "maxiter": max_iter},
    )
    if result.x is None:
        raise RuntimeError(f"SLSQP returned no primal point: {result.message}")
    x = np.asarray(result.x, dtype=np.float64)
    slack = b - A @ x
    active = slack <= active_tol
    z = np.zeros(len(b), dtype=np.float64)
    if np.any(active):
        z_active, _ = nnls(A[active].T, -(reg_vec * x + c))
        z[active] = z_active
    elapsed = time.perf_counter() - t0
    return x, z, f"SLSQP status={result.status} ({result.message})", int(result.nit), elapsed


def _clarabel_solve(
    reg_vec: np.ndarray,
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray, str, int, float]:
    """Solve the QP with Clarabel and return primal, dual, status, iterations."""
    if clarabel is None:
        raise RuntimeError("Clarabel is not installed")
    P = sparse.csc_matrix(np.diag(reg_vec))
    q = np.asarray(c, dtype=np.float64)
    A_sp = sparse.csc_matrix(A)
    cones = [clarabel.NonnegativeConeT(len(b))]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = max_iter
    settings.tol_feas = 1e-9
    settings.tol_gap_abs = 1e-9
    settings.tol_gap_rel = 1e-9
    settings.tol_ktratio = 1e-9
    t0 = time.perf_counter()
    solution = clarabel.DefaultSolver(P, q, A_sp, b, cones, settings).solve()
    elapsed = time.perf_counter() - t0
    if solution.x is None or solution.z is None:
        raise RuntimeError(f"Clarabel returned no solution: {solution.status}")
    return (
        np.asarray(solution.x, dtype=np.float64),
        np.asarray(solution.z, dtype=np.float64),
        f"Clarabel status={solution.status}",
        int(solution.iterations),
        elapsed,
    )


def solve_qp_certified(
    reg_vec: np.ndarray,
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    *,
    qp_solver: str = "auto",
    kkt_tol: float = 1e-6,
    active_tol: float = 1e-6,
    max_iter: int = 300,
    on_kkt_failure: str = "error",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Solve and fully certify the regularized QP.

    Returns ``(x, z, active, diagnostics)``.  The active mask is based on the
    certified primal slack.  The dual vector is the solver dual (Clarabel) or a
    non-negative active-set fit (SciPy).  No LP solution can be returned.
    """
    if qp_solver not in {"auto", "clarabel", "scipy"}:
        raise ValueError(f"Unknown qp_solver: {qp_solver}")
    if on_kkt_failure not in {"error", "zero"}:
        raise ValueError(f"Unknown on_kkt_failure: {on_kkt_failure}")

    if qp_solver == "auto":
        order = ["clarabel", "scipy"] if clarabel is not None else ["scipy"]
    else:
        order = [qp_solver]

    attempts: List[Dict[str, Any]] = []
    best: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]] = None
    for solver_name in order:
        try:
            if solver_name == "clarabel":
                x, z, status, iterations, seconds = _clarabel_solve(
                    reg_vec, c, A, b, max_iter
                )
            else:
                x, z, status, iterations, seconds = _scipy_solve(
                    reg_vec, c, A, b, active_tol, max_iter
                )
            slack = b - A @ x
            active = slack <= active_tol
            residuals = _kkt_residuals(reg_vec, c, A, b, x, z)
            certified = all(value <= kkt_tol for value in residuals.values())
            A_act = A[active]
            rank_active = (
                int(np.linalg.matrix_rank(A_act, tol=1e-8)) if len(A_act) else 0
            )
            diagnostics = dict(
                solver=solver_name,
                status=status,
                iterations=iterations,
                solve_time_s=float(seconds),
                objective=float(0.5 * np.dot(reg_vec * x, x) + np.dot(c, x)),
                n_constraints=int(len(b)),
                n_active=int(active.sum()),
                rank_active=rank_active,
                rank_deficiency=int(len(A_act) - rank_active),
                max_slack_violation=float(max(0.0, -float(slack.min()))),
                residuals=residuals,
                certified=bool(certified),
                kkt_tol=float(kkt_tol),
            )
            attempts.append(dict(diagnostics))
            if certified:
                diagnostics["attempts"] = [dict(attempt) for attempt in attempts]
                return x, z, active, diagnostics
            if best is None:
                best = (x, z, active, diagnostics)
        except Exception as exc:  # solver exception is diagnostic, not fatal yet
            attempts.append(dict(solver=solver_name, error=repr(exc), certified=False))

    failure = dict(
        certified=False,
        qp_solver=qp_solver,
        attempts=attempts,
        message="No forward QP solution satisfied the full KKT tolerance",
    )
    if on_kkt_failure == "error":
        raise QPKKTCertificationError(failure["message"], failure)
    if best is None:
        raise QPKKTCertificationError(
            "All QP solvers failed before producing a primal point", failure
        )
    global _KKT_FAILURES
    _KKT_FAILURES += 1
    x, _z, active, diagnostics = best
    diagnostics = dict(diagnostics)
    diagnostics["certified"] = False
    diagnostics["kkt_failure_policy"] = "zero_gradient"
    diagnostics["attempts"] = attempts
    return x, np.zeros_like(b), active, diagnostics


def _active_cut_fraction(
    slack: np.ndarray, idx_cuts_start: int, idx_cuts_end: int
) -> float:
    cuts_slack = slack[idx_cuts_start:idx_cuts_end]
    return float(np.mean(np.abs(cuts_slack) < 1e-6)) if len(cuts_slack) else 0.0


class HypographLPFunction(torch.autograd.Function):
    """Solve the certified hypograph QP and differentiate its KKT system."""

    @staticmethod
    def forward(
        ctx,
        slopes: torch.Tensor,
        intercepts: torch.Tensor,
        energy_init: torch.Tensor,
        p_avail_d: torch.Tensor,
        scenarios: torch.Tensor,
        candidate_prices_d: torch.Tensor,
        p_avail_c: Optional[torch.Tensor],
        candidate_prices_c: Optional[torch.Tensor],
        capacity_mwh: float = 20.0,
        dt_hours: float = 5.0 / 60.0,
        eta_d: float = 0.94868,
        eta_c: float = 0.94868,
        degradation_cost: float = 10.0,
        cvar_beta: float = 0.05,
        cvar_alpha: float = 0.20,
        reg_eps: float = 1e-3,
        reg_dollar: float = 1e-8,
        kkt_delta: float = 1e-10,
        enforce_slice_limits: bool = False,
        qp_solver: str = "auto",
        kkt_tol: float = 1e-6,
        active_tol: float = 1e-6,
        on_kkt_failure: str = "error",
        reserve_mwh: float = 0.0,
        reserve_price_threshold: float = 5000.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = slopes.device
        dtype = slopes.dtype

        problem = build_hypograph_qp(
            slopes=slopes.detach().cpu().numpy(),
            intercepts=intercepts.detach().cpu().numpy(),
            energy_init=float(energy_init.detach().cpu().item()),
            p_avail_d=float(p_avail_d.detach().cpu().item()),
            scenarios=scenarios.detach().cpu().numpy(),
            candidate_prices_d=candidate_prices_d.detach().cpu().numpy(),
            p_avail_c=(
                float(p_avail_c.detach().cpu().item())
                if p_avail_c is not None
                else None
            ),
            candidate_prices_c=(
                candidate_prices_c.detach().cpu().numpy()
                if candidate_prices_c is not None
                else None
            ),
            capacity_mwh=capacity_mwh,
            dt_hours=dt_hours,
            eta_d=eta_d,
            eta_c=eta_c,
            degradation_cost=degradation_cost,
            cvar_beta=cvar_beta,
            cvar_alpha=cvar_alpha,
            reg_eps=reg_eps,
            reg_dollar=reg_dollar,
            enforce_slice_limits=enforce_slice_limits,
            reserve_mwh=reserve_mwh,
            reserve_price_threshold=reserve_price_threshold,
        )

        x_star, mu_star, active, diagnostics = solve_qp_certified(
            problem.reg_vec,
            problem.c,
            problem.A,
            problem.b,
            qp_solver=qp_solver,
            kkt_tol=kkt_tol,
            active_tol=active_tol,
            on_kkt_failure=on_kkt_failure,
        )
        slack = problem.b - problem.A @ x_star
        diagnostics["active_cuts_frac_legacy"] = _active_cut_fraction(
            slack, problem.idx_cuts_start, problem.idx_cuts_end
        )
        _LAST_DIAGNOSTICS.clear()
        _LAST_DIAGNOSTICS.update(diagnostics)

        ctx.save_for_backward(
            slopes,
            intercepts,
            energy_init,
            p_avail_d,
            scenarios,
            candidate_prices_d,
        )
        ctx.problem = problem
        ctx.x_star = x_star
        ctx.mu_star = mu_star
        ctx.active = active
        ctx.kkt_certified = bool(diagnostics.get("certified", False))
        ctx.kkt_delta = kkt_delta
        ctx.p_avail_c = p_avail_c
        ctx.candidate_prices_c = candidate_prices_c
        ctx.enforce_slice_limits = enforce_slice_limits

        qd_sol = torch.tensor(x_star[: problem.Bd], dtype=dtype, device=device)
        if problem.Bc > 0:
            qc_sol = torch.tensor(
                x_star[problem.Bd : problem.Bd + problem.Bc],
                dtype=dtype,
                device=device,
            )
        else:
            qc_sol = torch.empty(0, dtype=dtype, device=device)
        z_sol = torch.tensor(
            x_star[problem.Bd + problem.Bc : problem.Bd + problem.Bc + problem.S],
            dtype=dtype,
            device=device,
        ).mean()
        cuts_frac = torch.tensor(
            diagnostics["active_cuts_frac_legacy"], dtype=dtype, device=device
        )
        return qd_sol, qc_sol, z_sol, cuts_frac

    @staticmethod
    def backward(
        ctx,
        grad_qd: torch.Tensor,
        grad_qc: torch.Tensor,
        grad_z: torch.Tensor,
        grad_cuts_frac: torch.Tensor,
    ):
        slopes, intercepts, energy_init, p_avail_d, scenarios, candidate_prices_d = (
            ctx.saved_tensors
        )
        device = slopes.device
        dtype = slopes.dtype
        problem: HypographQP = ctx.problem
        N = problem.N
        Bd, Bc, S, K = problem.Bd, problem.Bc, problem.S, problem.K
        dt_hours = problem.dt_hours
        eta_d = problem.eta_d
        eta_c = problem.eta_c
        A = problem.A
        b = problem.b
        x_star = ctx.x_star
        mu_star = ctx.mu_star
        active = ctx.active

        # A failed certificate is an explicit, recorded sample with zero
        # parameter gradients.  This is never the default training policy.
        if not ctx.kkt_certified:
            zeros_k = torch.zeros(K, dtype=dtype, device=device)
            zeros_1 = torch.zeros(1, dtype=dtype, device=device)
            return (
                zeros_k,
                zeros_k,
                zeros_1,
                zeros_1,
                None,
                None,
                zeros_1 if (problem.Bc > 0 and ctx.p_avail_c is not None) else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        g_x = np.zeros(N, dtype=np.float64)
        if grad_qd is not None:
            g_x[:Bd] = grad_qd.detach().cpu().numpy().astype(np.float64)
        if Bc > 0 and grad_qc is not None and grad_qc.numel() > 0:
            g_x[Bd : Bd + Bc] = grad_qc.detach().cpu().numpy().astype(np.float64)
        if grad_z is not None:
            g_x[Bd + Bc : Bd + Bc + S] = (
                float(grad_z.detach().cpu().item()) / float(S)
            )

        A_act = A[active]
        M_act = len(A_act)
        KKT = np.block(
            [
                [np.diag(problem.reg_vec), A_act.T],
                [A_act, -ctx.kkt_delta * np.eye(M_act)],
            ]
        )
        rhs = np.concatenate([-g_x, np.zeros(M_act)])
        sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
        dx = sol[:N]
        dlam_act = sol[N:]
        dlam = np.zeros(len(b), dtype=np.float64)
        dlam[active] = dlam_act

        dL_db = -dlam

        grad_slopes = np.zeros(K, dtype=np.float64)
        grad_intercepts = np.zeros(K, dtype=np.float64)
        grad_E0 = 0.0
        grad_Pmax_d = 0.0
        grad_Pmax_c = 0.0

        E0_val = float(energy_init.detach().cpu().item())
        a_vals = slopes.detach().cpu().numpy().astype(np.float64)

        # Cutting-plane parameter sensitivities.
        dt_eta_d = dt_hours / eta_d
        eta_c_dt = eta_c * dt_hours
        row_idx = problem.idx_cuts_start
        for s in range(S):
            d_s_val = np.sum(problem.D[s, :] * x_star[:Bd])
            d_s_dx = np.sum(problem.D[s, :] * dx[:Bd])
            if Bc > 0:
                c_s_val = np.sum(problem.C[s, :] * x_star[Bd : Bd + Bc])
                c_s_dx = np.sum(problem.C[s, :] * dx[Bd : Bd + Bc])
            else:
                c_s_val = 0.0
                c_s_dx = 0.0
            for k in range(K):
                lam_i = dL_db[row_idx]
                mu_i = mu_star[row_idx]
                eff_diff = E0_val - (dt_eta_d * d_s_val - eta_c_dt * c_s_val)
                grad_intercepts[k] += lam_i
                eff_dx = dt_eta_d * d_s_dx - eta_c_dt * c_s_dx
                grad_slopes[k] += lam_i * eff_diff + mu_i * eff_dx
                grad_E0 += lam_i * a_vals[k]
                row_idx += 1

        for s in range(S):
            grad_E0 += dL_db[problem.idx_feas_d + s]
        if Bc > 0:
            for s in range(S):
                grad_E0 -= dL_db[problem.idx_feas_c + s]
        for s in range(problem.n_reserve_rows):
            grad_E0 += dL_db[problem.idx_reserve_d + s]

        grad_Pmax_d += dL_db[problem.idx_cap_d]
        if ctx.enforce_slice_limits:
            for b in range(Bd):
                grad_Pmax_d += dL_db[problem.idx_slices_d + b] / float(Bd)

        if Bc > 0:
            grad_Pmax_c += dL_db[problem.idx_cap_c]
            if ctx.enforce_slice_limits:
                for b in range(Bc):
                    grad_Pmax_c += dL_db[problem.idx_slices_c + b] / float(Bc)

        grad_slopes_tensor = torch.tensor(grad_slopes, dtype=dtype, device=device)
        grad_intercepts_tensor = torch.tensor(
            grad_intercepts, dtype=dtype, device=device
        )
        grad_E0_tensor = torch.tensor([grad_E0], dtype=dtype, device=device)
        grad_Pmax_d_tensor = torch.tensor([grad_Pmax_d], dtype=dtype, device=device)
        grad_Pmax_c_tensor = (
            torch.tensor([grad_Pmax_c], dtype=dtype, device=device)
            if (Bc > 0 and ctx.p_avail_c is not None)
            else None
        )
        return (
            grad_slopes_tensor,
            grad_intercepts_tensor,
            grad_E0_tensor,
            grad_Pmax_d_tensor,
            None,
            None,
            grad_Pmax_c_tensor,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class DifferentiableHypographLPLayer(nn.Module):
    """End-to-end differentiable hypograph scenario QP layer."""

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
        kkt_delta: float = 1e-10,
        enforce_slice_limits: bool = False,
        qp_solver: str = "auto",
        kkt_tol: float = 1e-6,
        active_tol: float = 1e-6,
        on_kkt_failure: str = "error",
        reserve_mwh: float = 0.0,
        reserve_price_threshold: float = 5000.0,
    ):
        super().__init__()
        p_d_init = candidate_prices if candidate_prices is not None else candidate_prices_d
        self.candidate_prices_d = nn.Parameter(
            torch.tensor(p_d_init, dtype=torch.float32), requires_grad=False
        )
        if candidate_prices_c is not None:
            self.candidate_prices_c = nn.Parameter(
                torch.tensor(candidate_prices_c, dtype=torch.float32),
                requires_grad=False,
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
        self.qp_solver = qp_solver
        self.kkt_tol = kkt_tol
        self.active_tol = active_tol
        self.on_kkt_failure = on_kkt_failure
        self.reserve_mwh = reserve_mwh
        self.reserve_price_threshold = reserve_price_threshold
        self.last_diagnostics: Dict[str, Any] = {}
        self.last_active_cuts_frac = 0.0

    def forward(
        self,
        slopes: torch.Tensor,
        intercepts: torch.Tensor,
        energy_init: torch.Tensor,
        p_avail: torch.Tensor,
        scenarios: torch.Tensor,
        p_avail_c: Optional[torch.Tensor] = None,
    ):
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
            self.qp_solver,
            self.kkt_tol,
            self.active_tol,
            self.on_kkt_failure,
            self.reserve_mwh,
            self.reserve_price_threshold,
        )
        self.last_diagnostics = get_last_diagnostics()
        self.last_active_cuts_frac = float(cuts_frac.detach().cpu().item())
        if self.candidate_prices_c is not None:
            return qd_sol, qc_sol, z_sol
        return qd_sol, z_sol
