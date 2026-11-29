"""Joint Solar + Battery Energy & 4-FCAS Co-Optimization Simulator and Solvers (V50).

Implements the discrete-time stochastic optimal control formulation:
    x_{t+1} = f(x_t, u_t, w_t)
for a co-located 20 MW solar PV plant + 20 MWh / 10 MW battery storage system
behind a 15 MW shared grid connection, bidding jointly into AEMO NEM Energy
and 4 Frequency Control Ancillary Services (FCAS: R6, L6, RReg, LReg).

Key physical and informational guarantees:
1. Strict causal separation: bid/dispatch decisions u_t depend only on causal
   observations F_{t-1} and never inspect realized prices/solar/activations w_t.
2. Mutually exclusive energy bid bands (max charge band 55 < min discharge band 75),
   so simultaneous charging and discharging c_t * d_t = 0 holds for every price.
3. Exact inverter trapezium and full-interval worst-case FCAS sustainment bounds,
   combined with optimal online solar curtailment recourse under negative prices
   and shared connection headroom, guaranteeing zero physical or reserve violations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

DISCHARGE_BANDS: tuple[float, ...] = (75.0, 140.0, 300.0, 800.0, 2000.0, 5000.0)
CHARGE_BANDS: tuple[float, ...] = (-1000.0, -20.0, 20.0, 55.0)
FCAS_KEYS: tuple[str, ...] = ("r6", "l6", "rreg", "lreg")
FCAS_COLS: tuple[str, ...] = (
    "RAISE6SECRRP",
    "LOWER6SECRRP",
    "RAISEREGRRP",
    "LOWERREGRRP",
)


@dataclass(frozen=True)
class CoOptPlant:
    """Physical parameters of the co-located solar + battery system."""

    e_max: float = 20.0
    e_min: float = 0.0
    e_init: float = 10.0
    p_max: float = 10.0
    p_solar_max: float = 20.0
    p_conn: float = 15.0
    r_max_each: float = 4.0
    eta_c: float = 0.95
    eta_d: float = 0.95
    dt_hours: float = 5.0 / 60.0
    wear_aud_per_mwh: float = 10.0
    fcas_reg_duty: float = 0.12
    fcas_cont_prob: float = 0.005
    fcas_cont_duty: float = 0.25

    @property
    def exp_cont_duty(self) -> float:
        """Expected per-interval energy activation factor for contingency FCAS."""
        return self.fcas_cont_prob * self.fcas_cont_duty

    @property
    def delta_chg_mwh(self) -> float:
        """Maximum stored energy added in one interval at full charge power."""
        return self.eta_c * self.dt_hours * self.p_max

    @property
    def delta_dis_mwh(self) -> float:
        """Maximum stored energy depleted in one interval at full discharge power."""
        return self.dt_hours * self.p_max / self.eta_d


@dataclass(frozen=True)
class CoOptAction:
    """Control action submitted before interval t clearing."""

    mode: str = "bid"  # "bid" (price-contingent stack) or "direct" (d_mw, c_mw)
    q_dis: tuple[float, ...] = (0.0,) * 6
    q_chg: tuple[float, ...] = (0.0,) * 4
    d_mw: float = 0.0
    c_mw: float = 0.0
    r_r6: float = 0.0
    r_l6: float = 0.0
    r_rreg: float = 0.0
    r_lreg: float = 0.0
    curtail_neg_solar: bool = True


def pava_nonincreasing(values: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators projection onto non-increasing sequences."""
    arr = np.asarray(values, dtype=float)
    if arr.size <= 1:
        return arr.copy()
    # Project -arr onto non-decreasing, then negate back.
    y = -arr.copy()
    blocks: list[list[float]] = []
    for val in y:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (
            blocks[-1][0] / blocks[-1][1]
        ):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1]])
    out = np.empty_like(y)
    idx = 0
    for total, count in blocks:
        cnt = int(round(count))
        out[idx : idx + cnt] = -(total / count)
        idx += cnt
    return out


def generate_activations(
    n_steps: int, seed: int, plant: CoOptPlant | None = None
) -> dict[str, np.ndarray]:
    """Generate deterministic reproducible exogenous FCAS activations w_t^act.

    Every policy evaluated on an event receives the identical activation trace.
    """
    plant = plant or CoOptPlant()
    rng = np.random.default_rng(int(seed))
    # Mean of Beta(1.2, 8.8) is 1.2 / 10.0 = 0.12 = fcas_reg_duty.
    mean_reg = np.clip(plant.fcas_reg_duty, 1e-4, 0.99)
    alpha = 1.2
    beta = alpha * (1.0 - mean_reg) / mean_reg
    a_rreg = np.clip(rng.beta(alpha, beta, size=n_steps), 0.0, 1.0)
    a_lreg = np.clip(rng.beta(alpha, beta, size=n_steps), 0.0, 1.0)

    p_c = np.clip(plant.fcas_cont_prob, 0.0, 1.0)
    d_c = np.clip(plant.fcas_cont_duty, 0.0, 1.0)
    lo_c = max(0.0, 0.4 * d_c)
    hi_c = min(1.0, 1.6 * d_c)
    trig_r = rng.random(n_steps) < p_c
    trig_l = rng.random(n_steps) < p_c
    a_r6 = np.where(trig_r, rng.uniform(lo_c, hi_c, size=n_steps), 0.0)
    a_l6 = np.where(trig_l, rng.uniform(lo_c, hi_c, size=n_steps), 0.0)
    return {
        "a_r6": a_r6,
        "a_l6": a_l6,
        "a_rreg": a_rreg,
        "a_lreg": a_lreg,
    }


def clear_energy_bid(
    q_dis: Sequence[float], q_chg: Sequence[float], rrp: float
) -> tuple[float, float]:
    """Clear AEMO step-function energy bid at realized spot price RRP."""
    d_mw = float(sum(q for q, b in zip(q_dis, DISCHARGE_BANDS) if rrp >= b))
    c_mw = float(sum(q for q, b in zip(q_chg, CHARGE_BANDS) if rrp <= b))
    return d_mw, c_mw


def execute_coopt_step(
    e_t: float,
    action: CoOptAction,
    rrp: float,
    p_r6: float,
    p_l6: float,
    p_rreg: float,
    p_lreg: float,
    solar_mw: float,
    a_r6: float,
    a_l6: float,
    a_rreg: float,
    a_lreg: float,
    plant: CoOptPlant | None = None,
) -> dict[str, float]:
    """Clear one 5-minute interval and audit every physical and reserve constraint.

    Zero silent clipping is performed: constraints are audited explicitly and
    reported in `max_violation`. Under inverter trapezium and worst-case FCAS
    sustainment bounds, `max_violation == 0.0` holds identically.
    """
    plant = plant or CoOptPlant()
    dt = plant.dt_hours

    if action.mode == "bid":
        d_mw, c_mw = clear_energy_bid(action.q_dis, action.q_chg, rrp)
    elif action.mode == "direct":
        d_mw, c_mw = float(action.d_mw), float(action.c_mw)
    else:
        raise ValueError(f"Unknown CoOptAction mode: {action.mode}")

    r_r6 = float(action.r_r6)
    r_l6 = float(action.r_l6)
    r_rreg = float(action.r_rreg)
    r_lreg = float(action.r_lreg)
    r_r = r_r6 + r_rreg
    r_l = r_l6 + r_lreg

    v_simul = min(max(d_mw, 0.0), max(c_mw, 0.0))
    v_neg = max(0.0, -d_mw, -c_mw, -r_r6, -r_l6, -r_rreg, -r_lreg)
    v_fcas_cap = max(
        0.0,
        r_r6 - plant.r_max_each,
        r_l6 - plant.r_max_each,
        r_rreg - plant.r_max_each,
        r_lreg - plant.r_max_each,
    )
    v_inv_r = max(0.0, d_mw + r_r - plant.p_max)
    v_inv_l = max(0.0, c_mw + r_l - plant.p_max)

    e_nom = e_t + plant.eta_c * dt * c_mw - (dt / plant.eta_d) * d_mw
    v_soc_lo = max(0.0, plant.e_min - (e_nom - (dt / plant.eta_d) * r_r))
    v_soc_hi = max(0.0, (e_nom + plant.eta_c * dt * r_l) - plant.e_max)

    # Optimal online solar curtailment recourse after RRP and dispatch clear.
    solar_avail = max(0.0, min(float(solar_mw), plant.p_solar_max))
    if action.curtail_neg_solar and rrp <= 0.0:
        solar_used = 0.0
    else:
        max_solar_grid = max(0.0, plant.p_conn - d_mw + c_mw - r_r)
        solar_used = min(solar_avail, max_solar_grid)

    solar_curtailed = max(0.0, solar_avail - solar_used)
    solar_without_chg = min(solar_avail, max(0.0, plant.p_conn - d_mw - r_r))
    solar_clipped_recovered = max(0.0, solar_used - solar_without_chg)

    d_fcas = float(a_r6) * r_r6 + float(a_rreg) * r_rreg
    c_fcas = float(a_l6) * r_l6 + float(a_lreg) * r_lreg
    e_next = e_t + plant.eta_c * dt * (c_mw + c_fcas) - (dt / plant.eta_d) * (d_mw + d_fcas)

    # Connection check: since solar_used <= p_conn - d_mw + c_mw - r_r (when >0)
    # and d_fcas <= r_r, net export under raise activation never exceeds p_conn.
    net_grid_export = solar_used + d_mw - c_mw + d_fcas - c_fcas
    v_conn = max(0.0, net_grid_export - plant.p_conn, -net_grid_export - plant.p_conn)
    v_soc_real = max(0.0, plant.e_min - e_next, e_next - plant.e_max)
    max_violation = max(
        v_simul, v_neg, v_fcas_cap, v_inv_r, v_inv_l, v_soc_lo, v_soc_hi, v_conn, v_soc_real
    )

    energy_rev = dt * rrp * net_grid_export
    p_r6_pos = max(0.0, float(p_r6))
    p_l6_pos = max(0.0, float(p_l6))
    p_rreg_pos = max(0.0, float(p_rreg))
    p_lreg_pos = max(0.0, float(p_lreg))

    rev_r6 = dt * p_r6_pos * r_r6
    rev_l6 = dt * p_l6_pos * r_l6
    rev_rreg = dt * p_rreg_pos * r_rreg
    rev_lreg = dt * p_lreg_pos * r_lreg
    fcas_rev = rev_r6 + rev_l6 + rev_rreg + rev_lreg

    throughput_mwh = dt * (c_mw + d_mw + c_fcas + d_fcas)
    wear_cost = plant.wear_aud_per_mwh * throughput_mwh
    net_cash = energy_rev + fcas_rev - wear_cost

    # Reference passive solar export without battery/curtailment control.
    passive_solar_export = min(solar_avail, plant.p_conn)
    passive_solar_rev = dt * rrp * passive_solar_export
    neg_curtail_gain = (
        dt * (-rrp) * passive_solar_export if (action.curtail_neg_solar and rrp <= 0.0) else 0.0
    )

    return {
        "e_next": float(e_next),
        "d_mw": float(d_mw),
        "c_mw": float(c_mw),
        "d_fcas_mw": float(d_fcas),
        "c_fcas_mw": float(c_fcas),
        "r_r6": float(r_r6),
        "r_l6": float(r_l6),
        "r_rreg": float(r_rreg),
        "r_lreg": float(r_lreg),
        "solar_avail_mw": float(solar_avail),
        "solar_used_mw": float(solar_used),
        "solar_curtailed_mw": float(solar_curtailed),
        "solar_clipped_recovered_mwh": float(solar_clipped_recovered * dt),
        "net_grid_export_mw": float(net_grid_export),
        "energy_rev_aud": float(energy_rev),
        "fcas_rev_aud": float(fcas_rev),
        "rev_r6_aud": float(rev_r6),
        "rev_l6_aud": float(rev_l6),
        "rev_rreg_aud": float(rev_rreg),
        "rev_lreg_aud": float(rev_lreg),
        "wear_cost_aud": float(wear_cost),
        "net_cash_aud": float(net_cash),
        "passive_solar_rev_aud": float(passive_solar_rev),
        "neg_curtail_gain_aud": float(neg_curtail_gain),
        "throughput_mwh": float(throughput_mwh),
        "max_violation": float(max_violation),
        "rrp": float(rrp),
    }


def extract_causal_energy_scenarios(
    rrp_history: np.ndarray,
    t: int,
    window: int = 48,
    p_spike_hat: float | None = None,
    p_neg_hat: float | None = None,
    n_hist_quantiles: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal energy price scenarios and probability weights at step t.

    Compresses the trailing `window` causal observations (`rrp_history[t-window:t]`,
    strictly `< t`) into `n_hist_quantiles` order-statistic scenarios plus tail anchors
    so stochastic LP sizes remain compact (~23 scenarios) without losing distribution shape.
    """
    start = max(0, t - window)
    hist_raw = np.asarray(rrp_history[start:t], dtype=float)
    if hist_raw.size == 0:
        hist = np.array([75.0], dtype=float)
    elif hist_raw.size > n_hist_quantiles:
        s_hist = np.sort(hist_raw)
        q_idx = np.linspace(0, s_hist.size - 1, n_hist_quantiles).round().astype(int)
        hist = s_hist[q_idx]
    else:
        hist = hist_raw

    anchors = np.array([-100.0, 0.0, 65.0, 300.0, 1000.0, 5000.0, 15000.0], dtype=float)
    n_h = hist.size

    if p_spike_hat is None and p_neg_hat is None:
        anchor_mass = 0.05
        w_hist = np.full(n_h, (1.0 - anchor_mass) / n_h, dtype=float)
        w_anch = np.array([0.007, 0.010, 0.018, 0.008, 0.004, 0.002, 0.001], dtype=float)
    else:
        # Calibrated conservative regime adjustment around empirical base weights
        p_sp = float(np.clip(p_spike_hat or 0.0, 0.0, 0.20))
        p_ng = float(np.clip(p_neg_hat or 0.0, 0.0, 0.40))
        tail_sp = np.array([0.0, 0.0, 0.0, 0.55, 0.25, 0.12, 0.08], dtype=float) * (0.012 + 0.15 * p_sp)
        tail_ng = np.array([0.45, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float) * (0.015 + 0.15 * p_ng)
        base_mass = max(0.50, 1.0 - tail_sp.sum() - tail_ng.sum())
        w_hist = np.full(n_h, base_mass / n_h, dtype=float)
        w_anch = tail_sp + tail_ng
        w_anch[2] += max(0.0, 1.0 - w_hist.sum() - w_anch.sum())

    prices = np.concatenate([hist, anchors])
    weights = np.concatenate([w_hist, w_anch])
    weights = np.maximum(weights, 1e-8)
    weights /= weights.sum()
    return prices, weights


def solve_joint_bdu_fcas_lp(
    e_t: float,
    scenarios_rrp: np.ndarray,
    scenario_weights: np.ndarray,
    fcas_exp_prices: Sequence[float],
    solar_exp_mw: float,
    value_knots_e: np.ndarray,
    value_slopes: np.ndarray,
    plant: CoOptPlant | None = None,
    beta_cvar: float = 0.0,
    alpha_cvar: float = 0.10,
    enable_fcas: bool = True,
) -> CoOptAction:
    """Solve the single-interval stochastic Joint Solar+Battery+FCAS Mean-CVaR LP.

    Matches Yinjun-Wang & Udell (2026) scenario BDU bidding extended to behind-the-meter
    solar curtailment/clipping recovery, 4-market FCAS co-optimization, concave
    continuation value hypograph cuts V(E'), and optional downside CVaR risk.
    """
    plant = plant or CoOptPlant()
    dt = plant.dt_hours
    prices = np.asarray(scenarios_rrp, dtype=float)
    weights = np.asarray(scenario_weights, dtype=float)
    weights = weights / np.sum(weights)
    S = prices.size
    n_dis = len(DISCHARGE_BANDS)
    n_chg = len(CHARGE_BANDS)

    slopes = pava_nonincreasing(np.asarray(value_slopes, dtype=float))
    knots = np.asarray(value_knots_e, dtype=float)
    assert knots.size == slopes.size + 1, "knots must have length len(slopes) + 1"
    K = slopes.size

    # Cumulative piecewise-linear concave knot values V(E_k), V(E_0) = 0.
    knot_vals = np.zeros(knots.size, dtype=float)
    knot_vals[1:] = np.cumsum(slopes * np.diff(knots))

    # Variable layout:
    # 0..5: q_dis (6)
    # 6..9: q_chg (4)
    # 10..13: r_r6, r_l6, r_rreg, r_lreg (4)
    # 14..14+S-1: s_used_s (S)
    # 14+S..14+2S-1: v_s (S) (continuation value hypograph per scenario)
    # Optional if beta_cvar > 0:
    #   14+2S: eta_cvar (1)
    #   14+2S+1..14+3S: u_s (S)
    use_cvar = beta_cvar > 1e-9 and 0.0 < alpha_cvar < 1.0
    off_q_dis = 0
    off_q_chg = n_dis
    off_fcas = off_q_chg + n_chg
    off_sol = off_fcas + 4
    off_v = off_sol + S
    if use_cvar:
        off_eta = off_v + S
        off_u = off_eta + 1
        n_vars = off_u + S
    else:
        off_eta = -1
        off_u = -1
        n_vars = off_v + S

    # Variable bounds
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[off_q_dis:off_q_chg] = plant.p_max
    ub[off_q_chg:off_fcas] = plant.p_max
    fcas_ub = plant.r_max_each if enable_fcas else 0.0
    ub[off_fcas : off_fcas + 4] = fcas_ub
    solar_cap = float(np.clip(solar_exp_mw, 0.0, plant.p_solar_max))
    ub[off_sol:off_v] = solar_cap
    lb[off_v : off_v + S] = -np.inf
    if use_cvar:
        lb[off_eta] = -np.inf

    # Clearing indicator matrices for each scenario s
    dis_clear = (prices[:, None] >= np.asarray(DISCHARGE_BANDS)[None, :]).astype(float)
    chg_clear = (prices[:, None] <= np.asarray(CHARGE_BANDS)[None, :]).astype(float)

    a_cont = plant.exp_cont_duty
    a_reg = plant.fcas_reg_duty
    p_fcas = np.maximum(np.asarray(fcas_exp_prices, dtype=float), 0.0)

    # Expected FCAS activation contributions to SOC and net cash
    # d_fcas_bar = a_cont * r_r6 + a_reg * r_rreg
    # c_fcas_bar = a_cont * r_l6 + a_reg * r_lreg
    # Wear per unit power: wear * dt * (c_s + d_s + d_fcas_bar + c_fcas_bar)
    w_unit = plant.wear_aud_per_mwh * dt

    # Build objective (linprog minimizes c^T x -> negate maximization objective)
    c_obj = np.zeros(n_vars, dtype=float)
    # Per-scenario cash coefficients weighted by w_s:
    # + dt * p_s * (s_used_s + d_s - c_s + d_fcas_bar - c_fcas_bar) - w_unit*(d_s + c_s + ...) + v_s
    for s in range(S):
        ws = weights[s]
        ps = prices[s]
        c_obj[off_sol + s] -= ws * dt * ps
        c_obj[off_v + s] -= ws
        # q_dis cleared in scenario s
        c_obj[off_q_dis:off_q_chg] -= ws * dis_clear[s] * (dt * ps - w_unit)
        # q_chg cleared in scenario s
        c_obj[off_q_chg:off_fcas] -= ws * chg_clear[s] * (-dt * ps - w_unit)
        # Expected FCAS activation cash + wear
        c_obj[off_fcas + 0] -= ws * (dt * p_fcas[0] + a_cont * (dt * ps - w_unit))
        c_obj[off_fcas + 1] -= ws * (dt * p_fcas[1] + a_cont * (-dt * ps - w_unit))
        c_obj[off_fcas + 2] -= ws * (dt * p_fcas[2] + a_reg * (dt * ps - w_unit))
        c_obj[off_fcas + 3] -= ws * (dt * p_fcas[3] + a_reg * (-dt * ps - w_unit))

    if use_cvar:
        c_obj[off_eta] += beta_cvar
        c_obj[off_u : off_u + S] += beta_cvar * weights / alpha_cvar

    # Build sparse inequality constraints A_ub x <= b_ub
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_ub: list[float] = []
    r_idx = 0

    def add_row(col_vals: Sequence[tuple[int, float]], rhs: float) -> None:
        nonlocal r_idx
        for col, val in col_vals:
            if val != 0.0:
                rows.append(r_idx)
                cols.append(col)
                vals.append(val)
        b_ub.append(rhs)
        r_idx += 1

    eps = 1e-8  # Numerical safety margin against solver tolerances
    # 1. Inverter raise capacity: sum(q_dis) + r_r6 + r_rreg <= p_max
    add_row(
        [(off_q_dis + j, 1.0) for j in range(n_dis)]
        + [(off_fcas + 0, 1.0), (off_fcas + 2, 1.0)],
        plant.p_max - eps,
    )
    # 2. Inverter lower capacity: sum(q_chg) + r_l6 + r_lreg <= p_max
    add_row(
        [(off_q_chg + j, 1.0) for j in range(n_chg)]
        + [(off_fcas + 1, 1.0), (off_fcas + 3, 1.0)],
        plant.p_max - eps,
    )
    # 3. Worst-case raise energy sustainment: (dt/eta_d)*(sum(q_dis)+r_r6+r_rreg) <= e_t - e_min
    coef_d = dt / plant.eta_d
    add_row(
        [(off_q_dis + j, coef_d) for j in range(n_dis)]
        + [(off_fcas + 0, coef_d), (off_fcas + 2, coef_d)],
        max(0.0, e_t - plant.e_min - eps),
    )
    # 4. Worst-case lower energy sustainment: eta_c*dt*(sum(q_chg)+r_l6+r_lreg) <= e_max - e_t
    coef_c = plant.eta_c * dt
    add_row(
        [(off_q_chg + j, coef_c) for j in range(n_chg)]
        + [(off_fcas + 1, coef_c), (off_fcas + 3, coef_c)],
        max(0.0, plant.e_max - e_t - eps),
    )

    # 5. Shared grid connection headroom per scenario:
    # s_used_s + d_s - c_s + r_r6 + r_rreg <= p_conn
    for s in range(S):
        terms = (
            [(off_sol + s, 1.0)]
            + [(off_q_dis + j, dis_clear[s, j]) for j in range(n_dis) if dis_clear[s, j] != 0.0]
            + [(off_q_chg + j, -chg_clear[s, j]) for j in range(n_chg) if chg_clear[s, j] != 0.0]
            + [(off_fcas + 0, 1.0), (off_fcas + 2, 1.0)]
        )
        add_row(terms, plant.p_conn - eps)

    # 6. Concave continuation value hypograph cuts per scenario:
    # v_s - slope_k * (e_t + coef_c*(c_s + c_fcas_bar) - coef_d*(d_s + d_fcas_bar)) <= V(E_k) - slope_k * E_k
    for s in range(S):
        d_s_idx = [j for j in range(n_dis) if dis_clear[s, j] != 0.0]
        c_s_idx = [j for j in range(n_chg) if chg_clear[s, j] != 0.0]
        for k in range(K):
            lam = float(slopes[k])
            rhs = float(knot_vals[k] - lam * (knots[k] - e_t))
            terms = [(off_v + s, 1.0)]
            if lam != 0.0:
                for j in d_s_idx:
                    terms.append((off_q_dis + j, lam * coef_d))
                for j in c_s_idx:
                    terms.append((off_q_chg + j, -lam * coef_c))
                terms.append((off_fcas + 0, lam * coef_d * a_cont))
                terms.append((off_fcas + 1, -lam * coef_c * a_cont))
                terms.append((off_fcas + 2, lam * coef_d * a_reg))
                terms.append((off_fcas + 3, -lam * coef_c * a_reg))
            add_row(terms, rhs)

    # 7. CVaR epigraph constraints: u_s + eta_cvar + G_s >= 0  <=>  -G_s - eta_cvar - u_s <= 0
    if use_cvar:
        for s in range(S):
            ps = prices[s]
            terms = [
                (off_u + s, -1.0),
                (off_eta, -1.0),
                (off_v + s, -1.0),
                (off_sol + s, -dt * ps),
            ]
            for j in range(n_dis):
                if dis_clear[s, j] != 0.0:
                    terms.append((off_q_dis + j, -(dt * ps - w_unit)))
            for j in range(n_chg):
                if chg_clear[s, j] != 0.0:
                    terms.append((off_q_chg + j, -(-dt * ps - w_unit)))
            terms.append((off_fcas + 0, -(dt * p_fcas[0] + a_cont * (dt * ps - w_unit))))
            terms.append((off_fcas + 1, -(dt * p_fcas[1] + a_cont * (-dt * ps - w_unit))))
            terms.append((off_fcas + 2, -(dt * p_fcas[2] + a_reg * (dt * ps - w_unit))))
            terms.append((off_fcas + 3, -(dt * p_fcas[3] + a_reg * (-dt * ps - w_unit))))
            add_row(terms, 0.0)

    a_ub = sparse.csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    res = linprog(
        c_obj,
        A_ub=a_ub,
        b_ub=np.asarray(b_ub, dtype=float),
        bounds=list(zip(lb, ub)),
        method="highs",
    )
    if not res.success:
        # Safe idle fallback (guaranteed feasible for every state)
        return CoOptAction(mode="bid")

    x = np.maximum(res.x, 0.0)
    q_dis = tuple(float(x[off_q_dis + j]) for j in range(n_dis))
    q_chg = tuple(float(x[off_q_chg + j]) for j in range(n_chg))
    r_vals = tuple(float(x[off_fcas + j]) if enable_fcas else 0.0 for j in range(4))
    return CoOptAction(
        mode="bid",
        q_dis=q_dis,
        q_chg=q_chg,
        r_r6=r_vals[0],
        r_l6=r_vals[1],
        r_rreg=r_vals[2],
        r_lreg=r_vals[3],
        curtail_neg_solar=True,
    )


def solve_horizon_joint_milp(
    e_t: float,
    rrp_traj: np.ndarray,
    fcas_traj: np.ndarray,
    solar_traj: np.ndarray,
    plant: CoOptPlant | None = None,
    activations: dict[str, np.ndarray] | None = None,
    terminal_price_aud_mwh: float = 75.0,
    terminal_knots_e: np.ndarray | None = None,
    terminal_slopes: np.ndarray | None = None,
    enable_fcas: bool = True,
    time_limit_s: float = 15.0,
    mip_rel_gap: float = 1e-4,
    first_step_only: bool = True,
) -> dict[str, Any]:
    """Solve deterministic finite-horizon Joint Solar + Battery + FCAS MILP.

    Used for:
    - Rolling-Horizon MILP MPC (H=36, causal forecast, linear terminal mark)
    - Learned-MPC + V_phi (H=12, GBDT forecast, concave critic terminal value)
    - Perfect-Foresight Joint MILP Oracle (H=T, realized trajectories & activations)
    """
    plant = plant or CoOptPlant()
    dt = plant.dt_hours
    rrp = np.asarray(rrp_traj, dtype=float)
    fcas = np.maximum(np.asarray(fcas_traj, dtype=float), 0.0)  # shape (H, 4)
    solar = np.clip(np.asarray(solar_traj, dtype=float), 0.0, plant.p_solar_max)
    H = rrp.size
    assert fcas.shape == (H, 4) and solar.size == H

    if activations is None:
        a_r6 = np.full(H, plant.exp_cont_duty, dtype=float)
        a_l6 = np.full(H, plant.exp_cont_duty, dtype=float)
        a_rreg = np.full(H, plant.fcas_reg_duty, dtype=float)
        a_lreg = np.full(H, plant.fcas_reg_duty, dtype=float)
    else:
        a_r6 = np.asarray(activations["a_r6"][:H], dtype=float)
        a_l6 = np.asarray(activations["a_l6"][:H], dtype=float)
        a_rreg = np.asarray(activations["a_rreg"][:H], dtype=float)
        a_lreg = np.asarray(activations["a_lreg"][:H], dtype=float)

    use_concave_term = terminal_knots_e is not None and terminal_slopes is not None
    if use_concave_term:
        knots = np.asarray(terminal_knots_e, dtype=float)
        slopes = pava_nonincreasing(np.asarray(terminal_slopes, dtype=float))
        knot_vals = np.zeros(knots.size, dtype=float)
        knot_vals[1:] = np.cumsum(slopes * np.diff(knots))
        K = slopes.size
    else:
        knots = np.array([], dtype=float)
        slopes = np.array([], dtype=float)
        knot_vals = np.array([], dtype=float)
        K = 0

    # Binary mutual-exclusivity variables initially added on steps where
    # negative/low prices or high solar make simultaneous charge/discharge possible.
    need_bin = (rrp < 30.0) | (solar > plant.p_conn - 2.0 * plant.r_max_each)

    def _build_and_solve(bin_mask: np.ndarray):
        # Per step h (8 continuous): d, c, r_r6, r_l6, r_rreg, r_lreg, s_used, e_next
        n_cont_step = 8
        off_cont = 0
        off_vterm = H * n_cont_step
        off_bin = off_vterm + (1 if use_concave_term else 0)
        bin_indices = np.flatnonzero(bin_mask)
        n_vars = off_bin + bin_indices.size

        integrality = np.zeros(n_vars, dtype=int)
        integrality[off_bin:] = 1

        lb = np.zeros(n_vars, dtype=float)
        ub = np.full(n_vars, np.inf, dtype=float)
        fcas_ub = plant.r_max_each if enable_fcas else 0.0
        for h in range(H):
            b = h * n_cont_step
            ub[b + 0] = plant.p_max  # d_h
            ub[b + 1] = plant.p_max  # c_h
            ub[b + 2 : b + 6] = fcas_ub
            ub[b + 6] = solar[h]  # s_used_h
            lb[b + 7] = plant.e_min
            ub[b + 7] = plant.e_max
        if use_concave_term:
            lb[off_vterm] = -np.inf
        ub[off_bin:] = 1.0

        w_unit = plant.wear_aud_per_mwh * dt
        c_obj = np.zeros(n_vars, dtype=float)
        for h in range(H):
            b = h * n_cont_step
            p = rrp[h]
            c_obj[b + 0] = -(dt * p - w_unit)
            c_obj[b + 1] = -(-dt * p - w_unit)
            c_obj[b + 2] = -(dt * fcas[h, 0] + a_r6[h] * (dt * p - w_unit))
            c_obj[b + 3] = -(dt * fcas[h, 1] + a_l6[h] * (-dt * p - w_unit))
            c_obj[b + 4] = -(dt * fcas[h, 2] + a_rreg[h] * (dt * p - w_unit))
            c_obj[b + 5] = -(dt * fcas[h, 3] + a_lreg[h] * (-dt * p - w_unit))
            c_obj[b + 6] = -dt * p
        if use_concave_term:
            c_obj[off_vterm] = -1.0
        else:
            c_obj[(H - 1) * n_cont_step + 7] = -float(terminal_price_aud_mwh)

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        lbs: list[float] = []
        ubs: list[float] = []
        r_idx = 0
        eps = 1e-8

        def add_con(terms: Sequence[tuple[int, float]], lo: float, hi: float) -> None:
            nonlocal r_idx
            for col, val in terms:
                if val != 0.0:
                    rows.append(r_idx)
                    cols.append(col)
                    vals.append(val)
            lbs.append(lo)
            ubs.append(hi)
            r_idx += 1

        coef_c = plant.eta_c * dt
        coef_d = dt / plant.eta_d
        bin_lookup = {int(h): off_bin + k for k, h in enumerate(bin_indices)}

        for h in range(H):
            b = h * n_cont_step
            e_prev_terms = [] if h == 0 else [((h - 1) * n_cont_step + 7, 1.0)]
            e_prev_const = e_t if h == 0 else 0.0

            # 1. Exact energy dynamics equality:
            # e_{h+1} - e_h - coef_c*c_h + coef_d*d_h - coef_c*(a_l6*r_l6+a_lreg*r_lreg)
            #   + coef_d*(a_r6*r_r6+a_rreg*r_rreg) = 0
            dyn_terms = list(e_prev_terms) + [
                (b + 7, -1.0),
                (b + 1, coef_c),
                (b + 0, -coef_d),
                (b + 2, -coef_d * a_r6[h]),
                (b + 3, coef_c * a_l6[h]),
                (b + 4, -coef_d * a_rreg[h]),
                (b + 5, coef_c * a_lreg[h]),
            ]
            add_con(dyn_terms, -e_prev_const, -e_prev_const)

            # 2. Inverter limits
            add_con([(b + 0, 1.0), (b + 2, 1.0), (b + 4, 1.0)], -np.inf, plant.p_max - eps)
            add_con([(b + 1, 1.0), (b + 3, 1.0), (b + 5, 1.0)], -np.inf, plant.p_max - eps)

            # 3. Worst-case FCAS sustainment:
            # e_prev - coef_d*(d_h + r_r6 + r_rreg) >= e_min
            add_con(
                list(e_prev_terms) + [(b + 0, -coef_d), (b + 2, -coef_d), (b + 4, -coef_d)],
                plant.e_min - e_prev_const + eps,
                np.inf,
            )
            # e_prev + coef_c*(c_h + r_l6 + r_lreg) <= e_max
            add_con(
                list(e_prev_terms) + [(b + 1, coef_c), (b + 3, coef_c), (b + 5, coef_c)],
                -np.inf,
                plant.e_max - e_prev_const - eps,
            )

            # 4. Shared grid connection under raise reserve activation:
            # s_used_h + d_h - c_h + r_r6 + r_rreg <= p_conn
            add_con(
                [(b + 6, 1.0), (b + 0, 1.0), (b + 1, -1.0), (b + 2, 1.0), (b + 4, 1.0)],
                -np.inf,
                plant.p_conn - eps,
            )

            # 5. Binary mutual exclusivity if flagged
            if h in bin_lookup:
                zb = bin_lookup[h]
                add_con([(b + 0, 1.0), (zb, -plant.p_max)], -np.inf, 0.0)
                add_con([(b + 1, 1.0), (zb, plant.p_max)], -np.inf, plant.p_max)

        if use_concave_term:
            e_last = (H - 1) * n_cont_step + 7
            for k in range(K):
                lam = float(slopes[k])
                rhs = float(knot_vals[k] - lam * knots[k])
                add_con([(off_vterm, 1.0), (e_last, -lam)], -np.inf, rhs)

        a_mat = sparse.csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, lbs, ubs),
            options={"time_limit": time_limit_s, "mip_rel_gap": mip_rel_gap},
        )
        return res, n_cont_step

    res, n_cont_step = _build_and_solve(need_bin)
    if res.success and res.x is not None:
        d_vec = np.maximum(res.x[0 : H * n_cont_step : n_cont_step], 0.0)
        c_vec = np.maximum(res.x[1 : H * n_cont_step : n_cont_step], 0.0)
        bad_excl = np.minimum(d_vec, c_vec) > 1e-6
        if np.any(bad_excl):
            need_bin = need_bin | bad_excl
            res, n_cont_step = _build_and_solve(need_bin)

    if not res.success or res.x is None:
        fallback = CoOptAction(mode="direct", d_mw=0.0, c_mw=0.0)
        return {
            "success": False,
            "action": fallback,
            "status": int(getattr(res, "status", -1)),
            "mip_gap": None,
            "mip_dual_bound": None,
            "obj_val": None,
        }

    x = np.maximum(res.x[: H * n_cont_step], 0.0).reshape(H, n_cont_step)
    act0 = CoOptAction(
        mode="direct",
        d_mw=float(x[0, 0]),
        c_mw=float(x[0, 1]),
        r_r6=float(x[0, 2]) if enable_fcas else 0.0,
        r_l6=float(x[0, 3]) if enable_fcas else 0.0,
        r_rreg=float(x[0, 4]) if enable_fcas else 0.0,
        r_lreg=float(x[0, 5]) if enable_fcas else 0.0,
        curtail_neg_solar=True,
    )
    mip_gap_raw = getattr(res, "mip_gap", None)
    mip_dual_raw = getattr(res, "mip_dual_bound", None)
    fun_raw = getattr(res, "fun", None)
    out: dict[str, Any] = {
        "success": True,
        "action": act0,
        "status": int(getattr(res, "status", 0)),
        "mip_gap": float(mip_gap_raw) if mip_gap_raw is not None else 0.0,
        "mip_dual_bound": float(-mip_dual_raw) if mip_dual_raw is not None else (float(-fun_raw) if fun_raw is not None else None),
        "obj_val": float(-fun_raw) if fun_raw is not None else None,
    }
    if not first_step_only:
        out["schedule"] = {
            "d_mw": x[:, 0],
            "c_mw": x[:, 1],
            "r_r6": x[:, 2] if enable_fcas else np.zeros(H),
            "r_l6": x[:, 3] if enable_fcas else np.zeros(H),
            "r_rreg": x[:, 4] if enable_fcas else np.zeros(H),
            "r_lreg": x[:, 5] if enable_fcas else np.zeros(H),
        }
    return out


def load_market_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Extract aligned float/time arrays from an AEMO market CSV DataFrame."""
    ts = pd.to_datetime(df["timestamp"])
    tod = ((ts.dt.hour * 60 + ts.dt.minute) // 5).to_numpy(dtype=np.int32) % 288
    dow = ts.dt.dayofweek.to_numpy(dtype=np.int32)
    return {
        "rrp": df["RRP"].to_numpy(dtype=float),
        "p_r6": df["RAISE6SECRRP"].to_numpy(dtype=float),
        "p_l6": df["LOWER6SECRRP"].to_numpy(dtype=float),
        "p_rreg": df["RAISEREGRRP"].to_numpy(dtype=float),
        "p_lreg": df["LOWERREGRRP"].to_numpy(dtype=float),
        "solar_mw": df["solar_mw"].to_numpy(dtype=float),
        "tod": tod,
        "dow": dow,
        "timestamps": ts.astype(str).to_numpy(),
    }


def run_coopt_episode(
    arrays: dict[str, np.ndarray],
    policy_fn: Callable[[int, float], CoOptAction],
    activations: dict[str, np.ndarray],
    plant: CoOptPlant | None = None,
    start_idx: int = 288,
    end_idx: int | None = None,
    terminal_mark_aud_mwh: float = 75.0,
    record_trajectory: bool = False,
) -> dict[str, Any]:
    """Simulate a closed-loop control policy over an AEMO episode carrying SOC forward."""
    plant = plant or CoOptPlant()
    rrp = arrays["rrp"]
    end_i = len(rrp) if end_idx is None else min(end_idx, len(rrp))
    e_t = float(plant.e_init)

    cum_cash = 0.0
    passive_solar_aud = 0.0
    neg_curtail_aud = 0.0
    energy_rev_aud = 0.0
    fcas_rev_aud = 0.0
    rev_by_fcas = {k: 0.0 for k in FCAS_KEYS}
    wear_aud = 0.0
    clipped_recovered_mwh = 0.0
    curtailed_mwh = 0.0
    throughput_mwh = 0.0
    max_viol = 0.0
    n_viol = 0
    soc_sum = 0.0
    n_steps = max(0, end_i - start_idx)

    traj: dict[str, list[float]] | None = None
    if record_trajectory:
        traj = {
            "e_mwh": [],
            "d_mw": [],
            "c_mw": [],
            "r_r6": [],
            "r_l6": [],
            "r_rreg": [],
            "r_lreg": [],
            "solar_avail_mw": [],
            "solar_used_mw": [],
            "cum_net_aud": [],
            "rrp": [],
        }

    for t in range(start_idx, end_i):
        act = policy_fn(t, e_t)
        step = execute_coopt_step(
            e_t=e_t,
            action=act,
            rrp=rrp[t],
            p_r6=arrays["p_r6"][t],
            p_l6=arrays["p_l6"][t],
            p_rreg=arrays["p_rreg"][t],
            p_lreg=arrays["p_lreg"][t],
            solar_mw=arrays["solar_mw"][t],
            a_r6=activations["a_r6"][t],
            a_l6=activations["a_l6"][t],
            a_rreg=activations["a_rreg"][t],
            a_lreg=activations["a_lreg"][t],
            plant=plant,
        )
        e_t = step["e_next"]
        cum_cash += step["net_cash_aud"]
        passive_solar_aud += step["passive_solar_rev_aud"]
        neg_curtail_aud += step["neg_curtail_gain_aud"]
        energy_rev_aud += step["energy_rev_aud"]
        fcas_rev_aud += step["fcas_rev_aud"]
        for k in FCAS_KEYS:
            rev_by_fcas[k] += step[f"rev_{k}_aud"]
        wear_aud += step["wear_cost_aud"]
        clipped_recovered_mwh += step["solar_clipped_recovered_mwh"]
        curtailed_mwh += step["solar_curtailed_mw"] * plant.dt_hours
        throughput_mwh += step["throughput_mwh"]
        max_viol = max(max_viol, step["max_violation"])
        if step["max_violation"] > 1e-6:
            n_viol += 1
        soc_sum += e_t

        if traj is not None:
            traj["e_mwh"].append(round(e_t, 4))
            traj["d_mw"].append(round(step["d_mw"], 3))
            traj["c_mw"].append(round(step["c_mw"], 3))
            traj["r_r6"].append(round(step["r_r6"], 3))
            traj["r_l6"].append(round(step["r_l6"], 3))
            traj["r_rreg"].append(round(step["r_rreg"], 3))
            traj["r_lreg"].append(round(step["r_lreg"], 3))
            traj["solar_avail_mw"].append(round(step["solar_avail_mw"], 3))
            traj["solar_used_mw"].append(round(step["solar_used_mw"], 3))
            traj["cum_net_aud"].append(
                round(cum_cash + terminal_mark_aud_mwh * (e_t - plant.e_init), 2)
            )
            traj["rrp"].append(round(float(rrp[t]), 2))

    terminal_adj = terminal_mark_aud_mwh * (e_t - plant.e_init)
    net_total = cum_cash + terminal_adj
    battery_arb_and_curtail = (energy_rev_aud - passive_solar_aud) + terminal_adj

    return {
        "n_steps": int(n_steps),
        "e_init_mwh": float(plant.e_init),
        "e_final_mwh": float(e_t),
        "terminal_mark_aud_mwh": float(terminal_mark_aud_mwh),
        "net_total_aud": float(net_total),
        "operating_cash_aud": float(cum_cash),
        "terminal_adj_aud": float(terminal_adj),
        "passive_solar_aud": float(passive_solar_aud),
        "incremental_over_passive_aud": float(net_total - passive_solar_aud),
        "neg_curtail_gain_aud": float(neg_curtail_aud),
        "energy_arb_and_curtail_aud": float(battery_arb_and_curtail),
        "fcas_rev_aud": float(fcas_rev_aud),
        "rev_r6_aud": float(rev_by_fcas["r6"]),
        "rev_l6_aud": float(rev_by_fcas["l6"]),
        "rev_rreg_aud": float(rev_by_fcas["rreg"]),
        "rev_lreg_aud": float(rev_by_fcas["lreg"]),
        "wear_cost_aud": float(wear_aud),
        "solar_clipped_recovered_mwh": float(clipped_recovered_mwh),
        "solar_curtailed_mwh": float(curtailed_mwh),
        "cycles_efc": float(throughput_mwh / (2.0 * plant.e_max)),
        "mean_soc_mwh": float(soc_sum / max(1, n_steps)),
        "max_constraint_violation": float(max_viol),
        "n_violations": int(n_viol),
        "trajectory": traj,
    }
