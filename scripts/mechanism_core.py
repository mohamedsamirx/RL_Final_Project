"""Risk-neutral sufficient-statistic planner for a controlled mechanism study.

This separate implementation leaves every frozen scientific source untouched.
The full-statistic problem is algebraically equivalent to fcas.solve_joint at
risk_weight=0, including the same binary modes and one shared open-loop plan.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

DT = 1 / 12


@dataclass
class MomentPlan:
    controls: np.ndarray
    returns: np.ndarray
    seconds: float
    mip_gap: float
    certificate: dict


def statistics(paths):
    paths = np.asarray(paths, dtype=float)
    if (paths.ndim != 3 or paths.shape[2] != 3 or min(paths.shape[:2]) < 1
            or not np.isfinite(paths).all() or (paths[:, :, 2] < 0).any()):
        raise ValueError("Invalid scenario paths")
    p, q, z = paths.transpose(2, 0, 1)
    return dict(p=p.mean(axis=0), q=q.mean(axis=0), z=z.mean(axis=0),
                pz=(p * z).mean(axis=0), low=z.min(axis=0), high=z.max(axis=0))


def solve_components(b, initial, paths, terminal, reserve_limit=4.0,
                     covariance=True, envelope=True, time_limit=15.0):
    started = perf_counter()
    stats = statistics(paths)
    if (not np.isfinite([initial, terminal, reserve_limit]).all()
            or not 0 <= initial <= b.capacity_mwh
            or not 0 <= reserve_limit <= b.power_mw):
        raise ValueError("Invalid battery state or reserve limit")
    n = len(stats["p"])
    size = 6 * n
    lower = np.zeros(size)
    upper = np.tile([b.power_mw, b.power_mw, 1, b.capacity_mwh, 1, reserve_limit], n)
    integer = np.zeros(size)
    integer[4::6] = 1
    matrix = lil_matrix((8 * n, size))
    lo, hi = np.full(8 * n, -np.inf), np.full(8 * n, np.inf)
    low = stats["low"] if envelope else stats["z"]
    high = stats["high"] if envelope else stats["z"]
    for t in range(n):
        k, j = 8 * t, 6 * t
        matrix[k, j] = -b.eta_charge * DT
        matrix[k, j + 1] = DT / b.eta_discharge
        matrix[k, j + 3] = 1
        if t:
            matrix[k, j - 3] = -1
        lo[k] = hi[k] = initial if t == 0 else 0
        matrix[k + 1, j], matrix[k + 1, j + 4] = 1, -b.power_mw
        hi[k + 1] = 0
        matrix[k + 2, j + 1], matrix[k + 2, j + 5] = 1, 1
        matrix[k + 2, j + 4] = b.power_mw
        hi[k + 2] = b.power_mw
        matrix[k + 3, j + 5], matrix[k + 3, j + 4] = 1, reserve_limit
        hi[k + 3] = reserve_limit
        matrix[k + 4, j], matrix[k + 4, j + 1] = -1, 1
        matrix[k + 4, j + 2], matrix[k + 4, j + 5] = -high[t], 1
        hi[k + 4] = b.connection_mw - high[t]
        matrix[k + 5, j], matrix[k + 5, j + 1] = -1, 1
        matrix[k + 5, j + 2] = -low[t]
        lo[k + 5] = -b.connection_mw - low[t]
        matrix[k + 6, j + 3] = 1
        matrix[k + 6, j + 5] = -DT / b.eta_discharge
        lo[k + 6] = 0
        matrix[k + 7, j + 1] = 1
        hi[k + 7] = b.power_mw
    coef = np.zeros(size)
    coef[0::6] = (-stats["p"] - b.degradation_aud_mwh) * DT
    coef[1::6] = (stats["p"] - b.degradation_aud_mwh) * DT
    coef[2::6] = -(stats["pz"] if covariance else stats["p"] * stats["z"]) * DT
    coef[5::6] = stats["q"] * DT
    coef[-3] = terminal
    result = milp(-coef, integrality=integer, bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(matrix.tocsr(), lo, hi),
                  options={"time_limit": time_limit, "mip_rel_gap": 1e-6})
    if not result.success:
        raise RuntimeError(f"Mechanism MILP failed: {result.message}")
    # This action-independent constant matches the full ensemble's incremental
    # objective. The interventions target decision coefficients and constraints.
    p, _, z = np.asarray(paths).transpose(2, 0, 1)
    constant = np.mean(np.sum(p * (z - np.minimum(z, b.connection_mw)), axis=1)) * DT - terminal * initial
    certificate = dict(primal_objective_aud=float(result.fun),
                       dual_bound_aud=float(result.mip_dual_bound),
                       absolute_gap_aud=abs(float(result.fun - result.mip_dual_bound)),
                       relative_gap=float(result.mip_gap), success=bool(result.success),
                       status=int(result.status))
    return MomentPlan(result.x.reshape(n, 6), np.array([coef @ result.x + constant]),
                      perf_counter() - started, float(result.mip_gap), certificate)
