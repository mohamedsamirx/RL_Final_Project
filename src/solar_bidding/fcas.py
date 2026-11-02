"""Conditional energy + one raise-service allocation, with explicit delivery.

Enabled MW are assumed accepted: this is not a NEMDE clearing model. Reserve is
restricted to idle/discharging operation. The robust energy guard covers an entire
five-minute interval of full activation; it is not an asserted MASS sustain rule.
"""

from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix, vstack, csr_matrix
from solar_bidding.model import DT


@dataclass
class JointPlan:
    controls: (
        np.ndarray
    )  # charge, discharge, curtail fraction, post-energy, mode, reserve
    returns: np.ndarray
    seconds: float
    mip_gap: float


def solve_joint(
    b,
    initial,
    paths,
    terminal,
    reserve_limit=4.0,
    risk_weight=0.0,
    alpha=0.75,
    time_limit=15.0,
):
    """One common open-loop plan for paths[S,H,(energy price, R6 price, solar)].

    Nominal planning assumes zero activation; physical headroom covers any
    activation fraction in [0,1] during the first committed interval. Feedback
    replans from realized SOC. Future nominal states are not a multi-event
    feasibility guarantee without replanning. Auxiliary SPO+ costs may be negative.
    """
    started = time.perf_counter()
    paths = np.asarray(paths, dtype=float)
    if (
        paths.ndim != 3
        or paths.shape[2] != 3
        or min(paths.shape[:2]) < 1
        or not np.isfinite(paths).all()
        or (paths[:, :, 2] < 0).any()
        or not np.isfinite([initial, terminal, reserve_limit, risk_weight, alpha]).all()
        or not 0 <= initial <= b.capacity_mwh
        or not 0 <= reserve_limit <= b.power_mw
        or risk_weight < 0
        or not 0 <= alpha < 1
    ):
        raise ValueError("Invalid joint-market problem")
    scenarios, n, _ = paths.shape
    physical = 6 * n
    size = physical + (scenarios + 1 if risk_weight > 0 else 0)
    lower = np.zeros(size)
    upper = np.full(size, np.inf)
    upper[:physical] = np.tile(
        [b.power_mw, b.power_mw, 1, b.capacity_mwh, 1, reserve_limit], n
    )
    integer = np.zeros(size)
    integer[4:physical:6] = 1
    matrix = lil_matrix((8 * n, size))
    lo = np.full(8 * n, -np.inf)
    hi = np.full(8 * n, np.inf)
    low_solar, high_solar = paths[:, :, 2].min(axis=0), paths[:, :, 2].max(axis=0)
    for t in range(n):
        k, j = 8 * t, 6 * t
        matrix[k, j] = -b.eta_charge * DT
        matrix[k, j + 1] = DT / b.eta_discharge
        matrix[k, j + 3] = 1
        if t:
            matrix[k, j - 3] = -1
        lo[k] = hi[k] = initial if t == 0 else 0
        # Binary mode: charging excludes both discharging and reserve.
        matrix[k + 1, j] = 1
        matrix[k + 1, j + 4] = -b.power_mw
        hi[k + 1] = 0
        matrix[k + 2, j + 1] = 1
        matrix[k + 2, j + 5] = 1
        matrix[k + 2, j + 4] = b.power_mw
        hi[k + 2] = b.power_mw
        matrix[k + 3, j + 5] = 1
        matrix[k + 3, j + 4] = reserve_limit
        hi[k + 3] = reserve_limit
        # Peak export includes full reserve activation under every solar path.
        matrix[k + 4, j] = -1
        matrix[k + 4, j + 1] = 1
        matrix[k + 4, j + 2] = -high_solar[t]
        matrix[k + 4, j + 5] = 1
        hi[k + 4] = b.connection_mw - high_solar[t]
        matrix[k + 5, j] = -1
        matrix[k + 5, j + 1] = 1
        matrix[k + 5, j + 2] = -low_solar[t]
        lo[k + 5] = -b.connection_mw - low_solar[t]
        # Nominal post-interval energy must retain one full interval of delivery.
        matrix[k + 6, j + 3] = 1
        matrix[k + 6, j + 5] = -DT / b.eta_discharge
        lo[k + 6] = 0
        # Explicit nominal discharge power bound (also implied by combined bound).
        matrix[k + 7, j + 1] = 1
        hi[k + 7] = b.power_mw
    p, q, solar = paths[:, :, 0], paths[:, :, 1], paths[:, :, 2]
    coeff = np.zeros((scenarios, physical))
    coeff[:, 0::6] = (-p - b.degradation_aud_mwh) * DT
    coeff[:, 1::6] = (p - b.degradation_aud_mwh) * DT
    coeff[:, 2::6] = -p * solar * DT
    coeff[:, 5::6] = q * DT
    coeff[:, physical - 3] = terminal
    constant = (p * (solar - np.minimum(solar, b.connection_mw))).sum(
        axis=1
    ) * DT - terminal * initial
    objective = np.zeros(size)
    objective[:physical] = -coeff.mean(axis=0)
    if risk_weight:
        lower[physical] = -np.inf
        objective[physical] = risk_weight
        objective[physical + 1 :] = risk_weight / (scenarios * (1 - alpha))
        risk = np.zeros((scenarios, size))
        risk[:, :physical] = -coeff
        risk[:, physical] = -1
        risk[np.arange(scenarios), physical + 1 + np.arange(scenarios)] = -1
        matrix = vstack([matrix.tocsr(), csr_matrix(risk)], format="csr")
        lo = np.r_[lo, np.full(scenarios, -np.inf)]
        hi = np.r_[hi, constant]
    result = milp(
        objective,
        integrality=integer,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix.tocsr(), lo, hi),
        options={"time_limit": time_limit, "mip_rel_gap": 1e-6},
    )
    if not result.success:
        raise RuntimeError(f"Joint MILP failed: {result.message}")
    return JointPlan(
        result.x[:physical].reshape(n, 6),
        coeff @ result.x[:physical] + constant,
        time.perf_counter() - started,
        float(result.mip_gap),
    )


def execute_joint(
    b, initial, control, price, reserve_price, solar, activation, recourse_curtailment=False
):
    """Execute locked enabled capacity; never clip an undeliverable commitment.

    activation is the within-interval time-average of a bounded [0,1] request.
    Idle/discharging-only reserve means its discharge efficiency is unambiguous.
    Solar curtailment may increase to protect peak reserve headroom. The base
    schedule is otherwise unchanged. Any infeasibility raises, rather than paying
    for clipped reserve. Energy is settled once at interval price; capacity MW are
    not multiplied by an efficiency or activation fraction.
    
    If recourse_curtailment is True, voluntary curtailment is restricted to negative
    prices while strictly maintaining connection headroom on non-negative prices.
    """
    c, d, f, _, _, r = np.asarray(control, dtype=float)
    values = np.r_[initial, control, price, reserve_price, solar, activation]
    if not np.isfinite(values).all() or not 0 <= activation <= 1 or solar < 0:
        raise ValueError("Invalid delivery inputs")
    c, d, r = [0.0 if abs(v) < 1e-7 else float(v) for v in (c, d, r)]
    f = float(np.clip(f, 0, 1))
    if min(c, d, r) < -1e-6 or (c > 1e-6 and d + r > 1e-6):
        raise ValueError(f"Invalid operating mode: simultaneous charge/discharge (c={c}, d={d}, r={r})")
    if max(c, d + r) > b.power_mw + 1e-6:
        raise ValueError(f"Insufficient power headroom: c={c}, d={d}, r={r}, d+r={d+r:.4f} > {b.power_mw}")
    
    nominal = initial + b.eta_charge * c * DT - d * DT / b.eta_discharge
    if nominal < -1e-6 or nominal > b.capacity_mwh + 1e-6:
        raise ValueError(f"Energy limits violated: nominal={nominal:.4f} MWh not in [0, {b.capacity_mwh}]")
    if nominal - r * DT / b.eta_discharge < -1e-6:
        raise ValueError(f"Insufficient energy for enabled reserve: nominal={nominal:.4f}, reserve_energy={r*DT/b.eta_discharge:.4f}")

    if recourse_curtailment:
        headroom_curtail = max(0.0, solar + d - c + r - b.connection_mw)
        if price >= 0:
            curtailed = min(solar, headroom_curtail)
            f_effective = curtailed / solar if solar > 1e-6 else 0.0
        else:
            curtailed = max(solar * f, headroom_curtail)
            f_effective = curtailed / solar if solar > 1e-6 else 0.0
        curtailed = float(np.clip(curtailed, 0.0, solar))
    else:
        curtailed = max(solar * f, solar + d - c + r - b.connection_mw, 0.0)
        if curtailed > solar + 1e-6:
            raise ValueError(f"Insufficient connection headroom: curtailed={curtailed} > solar={solar}")
        f_effective = f

    base_export = solar - curtailed + d - c
    if base_export < -b.connection_mw - 1e-6:
        raise ValueError(f"Import limit exceeded: base_export={base_export} < {-b.connection_mw}")
    if base_export + r > b.connection_mw + 1e-6:
        raise ValueError(f"Connection export ceiling exceeded: export={base_export} + r={r} > {b.connection_mw}")

    activation_mwh = r * activation * DT
    energy = nominal - activation_mwh / b.eta_discharge
    if energy < -1e-6:
        raise ValueError(f"Battery energy depleted during activation: energy={energy:.4f}")
    energy = float(np.clip(energy, 0, b.capacity_mwh))

    base_cash = price * base_export * DT
    activation_cash = price * activation_mwh
    capacity_cash = reserve_price * r * DT
    wear = b.degradation_aud_mwh * ((c + d) * DT + activation_mwh)
    return dict(
        energy_before_mwh=initial,
        energy_mwh=energy,
        charge_mw=c,
        discharge_mw=d,
        enabled_reserve_mw=r,
        curtail_fraction=f_effective,
        curtailed_mw=curtailed,
        base_export_mw=base_export,
        mean_export_mw=base_export + r * activation,
        peak_export_mw=base_export + r,
        price=price,
        reserve_price=reserve_price,
        solar_mw=solar,
        activation_fraction=activation,
        activation_energy_mwh=activation_mwh,
        base_energy_cash_aud=base_cash,
        activation_energy_cash_aud=activation_cash,
        capacity_cash_aud=capacity_cash,
        degradation_aud=wear,
        reward_aud=base_cash + activation_cash + capacity_cash - wear,
        no_activation_ledger_aud=base_cash
        + capacity_cash
        - b.degradation_aud_mwh * (c + d) * DT,
    )


def joint_cost(prices, solar, controls, b, terminal):
    p, q = np.asarray(prices).T
    c, d, f, energy, _, r = np.asarray(controls).T
    return float(
        DT
        * np.sum(
            (p + b.degradation_aud_mwh) * c
            + (b.degradation_aud_mwh - p) * d
            + p * solar * f
            - q * r
        )
        - terminal * energy[-1]
    )


def joint_spo_gradient(
    predicted, truth, solar, b, energy, terminal, reserve_limit=4.0, teacher=None
):
    def oracle(prices):
        return solve_joint(
            b, energy, np.column_stack([prices, solar])[None], terminal, reserve_limit
        ).controls

    teacher = oracle(truth) if teacher is None else teacher
    reflected = 2 * predicted - truth
    adversary = oracle(reflected)
    loss = (
        -joint_cost(reflected, solar, adversary, b, terminal)
        + 2 * joint_cost(predicted, solar, teacher, b, terminal)
        - joint_cost(truth, solar, teacher, b, terminal)
    )

    def cost_features(w):
        return np.column_stack([w[:, 0] - w[:, 1] + solar * w[:, 2], -w[:, 5]]) * DT

    return loss, 2 * (cost_features(teacher) - cost_features(adversary)), teacher
