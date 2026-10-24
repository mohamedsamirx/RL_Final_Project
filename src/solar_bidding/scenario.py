"""Non-anticipative open-loop scenario MILP with incremental-value CVaR.

There is ONE charge/discharge/curtailment-fraction sequence shared by all paths.
This is intentionally not a two-stage perfect-information recourse approximation.
"""

from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix, vstack, csr_matrix
from solar_bidding.model import DT


@dataclass
class ScenarioPlan:
    controls: np.ndarray
    returns: np.ndarray
    expected_return: float
    cvar_loss: float
    objective: float
    solve_seconds: float
    mip_gap: float


def empirical_cvar(losses, alpha=0.75):
    values = np.sort(np.asarray(losses, dtype=float).ravel())[::-1]
    if not len(values) or not np.isfinite(values).all() or not 0 <= alpha < 1:
        raise ValueError("Invalid empirical CVaR inputs")
    mass = (1 - alpha) * len(values)
    whole = int(np.floor(mass))
    fraction = mass - whole
    result = values[:whole].sum()
    if fraction > 1e-12:
        result += fraction * values[whole]
    return float(result / mass)


def solve_scenarios(
    b, initial, paths, terminal_value, risk_weight=0.0, alpha=0.75, time_limit=10.0
):
    """paths: (scenario, interval, [price, solar MW]); equal path weights.

    Controls per step: charge, discharge, fractional solar curtailment, energy,
    binary charge mode. Grid constraints hold for all supplied solar scenarios.
    Only the first control is executed before observing the next realization.
    """
    started = time.perf_counter()
    paths = np.asarray(paths, dtype=float)
    if (
        paths.ndim != 3
        or paths.shape[2] != 2
        or min(paths.shape[:2]) < 1
        or not np.isfinite(paths).all()
        or (paths[:, :, 1] < 0).any()
        or not 0 <= initial <= b.capacity_mwh
        or risk_weight < 0
        or not 0 <= alpha < 1
    ):
        raise ValueError("Invalid scenario optimization inputs")
    s, n, _ = paths.shape
    physical = 5 * n
    extra = (1 + s) if risk_weight > 0 else 0
    size = physical + extra
    lower = np.zeros(size)
    upper = np.full(size, np.inf)
    upper[:physical] = np.tile([b.power_mw, b.power_mw, 1.0, b.capacity_mwh, 1.0], n)
    integer = np.zeros(size)
    integer[4:physical:5] = 1
    a = lil_matrix((5 * n, size))
    lo = np.full(5 * n, -np.inf)
    hi = np.zeros(5 * n)
    solar_min = paths[:, :, 1].min(axis=0)
    solar_max = paths[:, :, 1].max(axis=0)
    for t in range(n):
        k = j = 5 * t
        a[k, j] = -b.eta_charge * DT
        a[k, j + 1] = DT / b.eta_discharge
        a[k, j + 3] = 1
        if t:
            a[k, j - 2] = -1
        lo[k] = hi[k] = initial if t == 0 else 0
        a[k + 1, j] = 1
        a[k + 1, j + 4] = -b.power_mw
        a[k + 2, j + 1] = 1
        a[k + 2, j + 4] = b.power_mw
        hi[k + 2] = b.power_mw
        a[k + 3, j] = -1
        a[k + 3, j + 1] = 1
        a[k + 3, j + 2] = -solar_max[t]
        hi[k + 3] = b.connection_mw - solar_max[t]
        a[k + 4, j] = -1
        a[k + 4, j + 1] = 1
        a[k + 4, j + 2] = -solar_min[t]
        lo[k + 4] = -b.connection_mw - solar_min[t]
        hi[k + 4] = np.inf
    prices = paths[:, :, 0]
    solar = paths[:, :, 1]
    coeff = np.zeros((s, physical))
    coeff[:, 0::5] = (-prices - b.degradation_aud_mwh) * DT
    coeff[:, 1::5] = (prices - b.degradation_aud_mwh) * DT
    coeff[:, 2::5] = -prices * solar * DT
    coeff[:, physical - 2] = terminal_value
    constant = (prices * (solar - np.minimum(solar, b.connection_mw))).sum(
        axis=1
    ) * DT - terminal_value * initial
    objective = np.zeros(size)
    objective[:physical] = -coeff.mean(axis=0)
    if risk_weight > 0:
        zeta = physical
        lower[zeta] = -np.inf
        objective[zeta] = risk_weight
        objective[zeta + 1 :] = risk_weight / (s * (1 - alpha))
        risk_rows = np.zeros((s, size))
        risk_rows[:, :physical] = -coeff
        risk_rows[:, zeta] = -1
        risk_rows[np.arange(s), zeta + 1 + np.arange(s)] = -1
        a = vstack([a.tocsr(), csr_matrix(risk_rows)], format="csr")
        lo = np.r_[lo, np.full(s, -np.inf)]
        hi = np.r_[hi, constant]
    result = milp(
        objective,
        integrality=integer,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(a.tocsr(), lo, hi),
        options={"time_limit": time_limit, "mip_rel_gap": 1e-6},
    )
    if not result.success:
        raise RuntimeError(f"Scenario MILP failed: {result.message}")
    returns = coeff @ result.x[:physical] + constant
    cvar = empirical_cvar(-returns, alpha)
    return ScenarioPlan(
        result.x[:physical].reshape(n, 5),
        returns,
        float(returns.mean()),
        cvar,
        float(returns.mean() - risk_weight * cvar),
        time.perf_counter() - started,
        float(result.mip_gap),
    )
