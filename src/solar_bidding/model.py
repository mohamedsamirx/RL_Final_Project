"""Battery physics and simplified energy/one-reserve capacity allocation."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

DT = 1 / 12


@dataclass(frozen=True)
class Battery:
    power_mw: float = 10
    capacity_mwh: float = 20
    initial_mwh: float = 10
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    degradation_aud_mwh: float = 1
    connection_mw: float = 15
    reserve_duration_h: float = DT

    def __post_init__(self):
        if not (
            self.power_mw > 0
            and self.capacity_mwh > 0
            and self.connection_mw > 0
            and 0 <= self.initial_mwh <= self.capacity_mwh
            and 0 < self.eta_charge <= 1
            and 0 < self.eta_discharge <= 1
            and self.degradation_aud_mwh >= 0
            and self.reserve_duration_h > 0
        ):
            raise ValueError("Invalid battery configuration")


def transition(b, energy, action, price, reserve_price=0.0, solar=0.0):
    """Project actions safely. Reserve capacity is assumed enabled, never bid clearing.

    solar is an exogenous realized profile. No reserve activation in this pilot.
    Return projection magnitude as evidence, not as an undetected violation.
    """
    values = np.asarray([energy, *action, price, reserve_price, solar], dtype=float)
    if not np.isfinite(values).all() or not 0 <= energy <= b.capacity_mwh or solar < 0:
        raise ValueError("Invalid transition input")
    charge, discharge, reserve = map(float, action[:3])
    requested_curtail = float(action[3]) if len(action) == 4 else 0.0
    if requested_curtail < -1e-6:
        raise ValueError("Negative curtailment")
    if min(charge, discharge, reserve) < -1e-6 or min(charge, discharge) > 1e-6:
        raise ValueError("Negative capacity or simultaneous charge/discharge")
    c = min(
        max(0.0, charge), b.power_mw, (b.capacity_mwh - energy) / (b.eta_charge * DT)
    )
    d = min(max(0.0, discharge), b.power_mw, energy * b.eta_discharge / DT)
    c = min(c, solar - min(max(0.0, requested_curtail), solar) + b.connection_mw)
    d = min(d, b.connection_mw)
    nxt = energy + b.eta_charge * c * DT - d * DT / b.eta_discharge
    r = min(
        max(0.0, reserve),
        b.power_mw - d,
        nxt * b.eta_discharge / b.reserve_duration_h,
        b.connection_mw - d,
    )
    # Curtail solar when necessary to reserve export headroom.
    curtailed = min(max(0.0, requested_curtail), solar)
    export = solar - curtailed + d - c
    curtailed += max(0.0, export + r - b.connection_mw)
    if curtailed > solar + 1e-6:
        # Battery alone cannot violate the shared connection limit.
        d -= curtailed - solar
        nxt = energy + b.eta_charge * c * DT - d * DT / b.eta_discharge
        curtailed = solar
    export = solar - curtailed + d - c
    energy_revenue = price * export * DT
    reserve_revenue = reserve_price * r * DT
    degradation = b.degradation_aud_mwh * (c + d) * DT
    return {
        "energy_mwh": float(np.clip(nxt, 0.0, b.capacity_mwh)),
        "charge_mw": c,
        "discharge_mw": d,
        "reserve_mw": r,
        "export_mw": export,
        "curtailed_mw": curtailed,
        "energy_revenue_aud": energy_revenue,
        "reserve_revenue_aud": reserve_revenue,
        "degradation_aud": degradation,
        "reward_aud": energy_revenue + reserve_revenue - degradation,
        "projection_mw": abs(charge - c) + abs(discharge - d) + abs(reserve - r),
    }


def optimize(
    b,
    initial,
    prices,
    reserves,
    solar,
    terminal_value,
    reserve_enabled=True,
    *,
    first_discharge_mw=None,
    tie_break=False,
):
    """MILP with exclusive charge/discharge, shared export and reserve headroom.

    Variables per interval: charge, discharge, curtailment, export, reserve,
    post-interval energy, binary charge mode. Terminal energy has a fixed value.
    """
    prices, reserves, solar = map(
        lambda x: np.asarray(x, dtype=float), (prices, reserves, solar)
    )
    n = len(prices)
    if (
        n == 0
        or len(reserves) != n
        or len(solar) != n
        or not np.isfinite(np.r_[prices, reserves, solar]).all()
        or (solar < 0).any()
    ):
        raise ValueError("Invalid forecast arrays")
    objective = np.zeros((n, 7))
    objective[:, 0:2] = b.degradation_aud_mwh * DT
    objective[:, 3] = -prices * DT
    objective[:, 4] = -reserves * DT
    objective[-1, 5] = -terminal_value
    lower = np.zeros((n, 7))
    upper = np.zeros((n, 7))
    lower[:, 3] = -b.connection_mw
    upper[:] = [
        b.power_mw,
        b.power_mw,
        0,
        b.connection_mw,
        b.power_mw if reserve_enabled else 0,
        b.capacity_mwh,
        1,
    ]
    upper[:, 2] = solar
    a, template_lo, template_hi, integer = _milp_template(b, n)
    lo, hi = template_lo.copy(), template_hi.copy()
    lo[0] = hi[0] = initial
    lo[1::7] = hi[1::7] = solar
    if first_discharge_mw is not None:
        lower[0, 1] = upper[0, 1] = first_discharge_mw
    constraints = LinearConstraint(a, lo, hi)
    result = milp(
        objective.ravel(),
        integrality=integer,
        bounds=Bounds(lower.ravel(), upper.ravel()),
        constraints=constraints,
        options={"time_limit": 10.0, "mip_rel_gap": 1e-6},
    )
    if not result.success:
        raise RuntimeError(f"MILP failed: {result.message}")
    if tie_break:
        # Choose earlier export ONLY among economically optimal plans. This prevents
        # repeated postponement under flat forecasts without changing the primary
        # economic objective by more than AUD 1e-6 per planning solve.
        economic_face = LinearConstraint(
            objective.ravel()[None, :], -np.inf, result.fun + 1e-6
        )
        secondary = np.zeros((n, 7))
        secondary[:, 3] = -np.linspace(1.0, 0.0, n)
        result = milp(
            secondary.ravel(),
            integrality=integer,
            bounds=Bounds(lower.ravel(), upper.ravel()),
            constraints=[constraints, economic_face],
            options={"time_limit": 10.0, "mip_rel_gap": 1e-6},
        )
        if not result.success:
            raise RuntimeError(f"Tie-break MILP failed: {result.message}")
    return result.x.reshape(n, 7)


@lru_cache(maxsize=16)
def _milp_template(b, n):
    """Cache only fixed physical matrices; forecasts and initial state remain inputs."""
    a = lil_matrix((7 * n, 7 * n))
    lo = np.full(7 * n, -np.inf)
    hi = np.zeros(7 * n)
    for t in range(n):
        j = 7 * t
        k = 7 * t
        # E_after - E_before - eta*c*dt + d*dt/eta = 0
        a[k, j + 5] = 1
        a[k, j] = -b.eta_charge * DT
        a[k, j + 1] = DT / b.eta_discharge
        if t:
            a[k, j - 2] = -1
        lo[k] = hi[k] = 0
        # export = solar - curtail + discharge - charge
        a[k + 1, j + 3] = 1
        a[k + 1, j + 2] = 1
        a[k + 1, j + 1] = -1
        a[k + 1, j] = 1
        lo[k + 1] = hi[k + 1] = 0
        a[k + 2, j] = 1
        a[k + 2, j + 6] = -b.power_mw
        a[k + 3, j + 1] = 1
        a[k + 3, j + 6] = b.power_mw
        hi[k + 3] = b.power_mw
        a[k + 4, j + 1] = 1
        a[k + 4, j + 4] = 1
        hi[k + 4] = b.power_mw
        a[k + 5, j + 3] = 1
        a[k + 5, j + 4] = 1
        hi[k + 5] = b.connection_mw
        a[k + 6, j + 4] = b.reserve_duration_h / b.eta_discharge
        a[k + 6, j + 5] = -1
    integer = np.zeros((n, 7))
    integer[:, 6] = 1
    return a.tocsr(), lo, hi, integer.ravel()
