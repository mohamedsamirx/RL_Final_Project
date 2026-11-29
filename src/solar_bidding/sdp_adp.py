"""Dynamic Programming, Stationary Diurnal SDP, Neural-ADP Critic, and
Learned Dynamics Forecaster for Joint Solar + Battery + FCAS Co-Optimization.

Implements three core textbook paradigms from IFT6162:
1. Stationary Diurnal Stochastic Dynamic Programming (Zheng et al. 2023 baseline):
   Periodic Bellman value iteration over (time-of-day, SOC) using historical
   training disturbance buckets.
2. Context-Conditioned Input-Concave Neural-ADP Critic V_phi(x_t, E):
   Trained on exact hindsight backward-DP marginal value slopes lambda_t*(E)
   with concavity-by-construction (monotonically non-increasing slopes) so V_phi
   embeds cleanly as exact hypograph linear cuts in the BDU+FCAS LP and MPC.
3. Learned Multi-Horizon Dynamics Forecaster (HistGradientBoosting):
   Strictly causal models predicting 1-step and 12-step FCAS prices, solar PV,
   and conditional spike / negative-price regime probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .joint_coopt import CoOptPlant, pava_nonincreasing


def _rolling_past_stats(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling mean and std of `arr[max(0, t-window):t]`."""
    n = arr.size
    cs = np.concatenate(([0.0], np.cumsum(arr, dtype=float)))
    cs2 = np.concatenate(([0.0], np.cumsum(arr * arr, dtype=float)))
    t_idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(0, t_idx - window)
    cnt = np.maximum(1, t_idx - lo).astype(float)
    s1 = cs[t_idx] - cs[lo]
    s2 = cs2[t_idx] - cs2[lo]
    mean = np.where(t_idx > 0, s1 / cnt, arr[0])
    var = np.maximum(0.0, np.where(t_idx > 0, s2 / cnt - mean * mean, 0.0))
    return mean, np.sqrt(var)


def _rolling_past_extrema(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling min and max of `arr[max(0, t-window):t]` via monotonic deque."""
    from collections import deque

    n = arr.size
    out_min = np.empty(n, dtype=float)
    out_max = np.empty(n, dtype=float)
    dq_min: deque[int] = deque()
    dq_max: deque[int] = deque()
    for t in range(n):
        if t == 0:
            out_min[t] = arr[0]
            out_max[t] = arr[0]
            continue
        prev = t - 1
        while dq_min and arr[dq_min[-1]] >= arr[prev]:
            dq_min.pop()
        dq_min.append(prev)
        while dq_max and arr[dq_max[-1]] <= arr[prev]:
            dq_max.pop()
        dq_max.append(prev)
        cutoff = t - window
        while dq_min and dq_min[0] < cutoff:
            dq_min.popleft()
        while dq_max and dq_max[0] < cutoff:
            dq_max.popleft()
        out_min[t] = arr[dq_min[0]]
        out_max[t] = arr[dq_max[0]]
    return out_min, out_max


def _strict_lag(arr: np.ndarray, k: int) -> np.ndarray:
    """Return `arr[max(0, t - k)]` for each t, with k >= 1."""
    assert k >= 1
    n = arr.size
    idx = np.maximum(0, np.arange(n, dtype=np.int64) - k)
    return arr[idx]


def extract_coopt_features(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Build strictly causal 33-dimensional observation vector x_t at every step t.

    Row t inspects ONLY indices `< t` of all market/solar series plus calendar
    time-of-day and day-of-week of interval t.
    """
    rrp = np.asarray(arrays["rrp"], dtype=float)
    p_r6 = np.asarray(arrays["p_r6"], dtype=float)
    p_l6 = np.asarray(arrays["p_l6"], dtype=float)
    p_rreg = np.asarray(arrays["p_rreg"], dtype=float)
    p_lreg = np.asarray(arrays["p_lreg"], dtype=float)
    solar = np.asarray(arrays["solar_mw"], dtype=float)
    tod = np.asarray(arrays["tod"], dtype=float)
    dow = np.asarray(arrays["dow"], dtype=float)

    n = rrp.size
    ang1 = 2.0 * np.pi * tod / 288.0
    ang2 = 4.0 * np.pi * tod / 288.0
    ang3 = 6.0 * np.pi * tod / 288.0
    is_wknd = (dow >= 5).astype(float)

    def sc_rrp(x: np.ndarray) -> np.ndarray:
        return np.arcsinh(x / 50.0)

    def sc_fcas(x: np.ndarray) -> np.ndarray:
        return np.arcsinh(np.maximum(x, 0.0) / 10.0)

    rrp_m12, _ = _rolling_past_stats(rrp, 12)
    rrp_m72, rrp_s72 = _rolling_past_stats(rrp, 72)
    rrp_m288, _ = _rolling_past_stats(rrp, 288)
    rrp_min72, _ = _rolling_past_extrema(rrp, 72)
    _, rrp_max288 = _rolling_past_extrema(rrp, 288)
    frac_neg72, _ = _rolling_past_stats((rrp < 0.0).astype(float), 72)
    frac_sp288, _ = _rolling_past_stats((rrp >= 300.0).astype(float), 288)

    r6_m12, _ = _rolling_past_stats(p_r6, 12)
    l6_m12, _ = _rolling_past_stats(p_l6, 12)
    rreg_m12, _ = _rolling_past_stats(p_rreg, 12)
    lreg_m12, _ = _rolling_past_stats(p_lreg, 12)

    sol_l1 = _strict_lag(solar, 1)
    sol_l2 = _strict_lag(solar, 2)
    sol_l288 = _strict_lag(solar, 288)
    sol_m12, _ = _rolling_past_stats(solar, 12)

    cols = [
        np.sin(ang1),
        np.cos(ang1),
        np.sin(ang2),
        np.cos(ang2),
        np.sin(ang3),
        np.cos(ang3),
        is_wknd,
        sc_rrp(_strict_lag(rrp, 1)),
        sc_rrp(_strict_lag(rrp, 2)),
        sc_rrp(_strict_lag(rrp, 6)),
        sc_rrp(_strict_lag(rrp, 12)),
        sc_rrp(_strict_lag(rrp, 288)),
        sc_rrp(rrp_m12),
        sc_rrp(rrp_m72),
        np.arcsinh(rrp_s72 / 50.0),
        sc_rrp(rrp_m288),
        sc_rrp(rrp_min72),
        sc_rrp(rrp_max288),
        frac_neg72,
        frac_sp288,
        sc_fcas(_strict_lag(p_r6, 1)),
        sc_fcas(_strict_lag(p_l6, 1)),
        sc_fcas(_strict_lag(p_rreg, 1)),
        sc_fcas(_strict_lag(p_lreg, 1)),
        sc_fcas(r6_m12),
        sc_fcas(l6_m12),
        sc_fcas(rreg_m12),
        sc_fcas(lreg_m12),
        sol_l1 / 20.0,
        sol_l2 / 20.0,
        (sol_l1 - sol_l2) / 20.0,
        sol_l288 / 20.0,
        sol_m12 / 20.0,
    ]
    X = np.column_stack(cols).astype(np.float32)
    assert X.shape == (n, 33)
    return X


def _interp_1d_batch(e_query: np.ndarray, e_grid: np.ndarray, v_next: np.ndarray) -> np.ndarray:
    """Fast uniform-grid linear interpolation of V(E) on e_grid in [0, e_max]."""
    step = e_grid[1] - e_grid[0]
    pos = np.clip(e_query / step, 0.0, e_grid.size - 1.0 - 1e-9)
    idx = np.floor(pos).astype(np.int64)
    frac = pos - idx
    return v_next[idx] * (1.0 - frac) + v_next[idx + 1] * frac


def _bellman_backup_single(
    v_next: np.ndarray,
    e_grid: np.ndarray,
    u_grid: np.ndarray,
    rrp: float,
    p_r6: float,
    p_l6: float,
    p_rreg: float,
    p_lreg: float,
    solar_mw: float,
    plant: CoOptPlant,
    gamma: float,
) -> np.ndarray:
    """Exact vectorized 1-step Bellman backup across SOC grid for one realization."""
    dt = plant.dt_hours
    coef_c = plant.eta_c * dt
    coef_d = dt / plant.eta_d
    w_unit = plant.wear_aud_per_mwh * dt
    a_c = plant.exp_cont_duty
    a_r = plant.fcas_reg_duty

    # u_grid > 0 means discharge d_mw, u_grid < 0 means charge c_mw
    d_vec = np.maximum(u_grid, 0.0)[None, :]  # (1, M)
    c_vec = np.maximum(-u_grid, 0.0)[None, :]  # (1, M)
    e_col = e_grid[:, None]  # (G, 1)

    e_nom = e_col + coef_c * c_vec - coef_d * d_vec
    feasible = (e_nom >= plant.e_min - 1e-9) & (e_nom <= plant.e_max + 1e-9)

    # Analytical FCAS headroom & footroom capacities (G, M)
    cap_r = np.maximum(0.0, np.minimum(plant.p_max - d_vec, (e_nom - plant.e_min) / coef_d))
    cap_l = np.maximum(0.0, np.minimum(plant.p_max - c_vec, (plant.e_max - e_nom) / coef_c))

    # Local marginal energy value slope at e_nom
    step = e_grid[1] - e_grid[0]
    slopes_next = np.diff(v_next) / step
    s_idx = np.clip(np.floor(np.clip(e_nom, 0.0, plant.e_max - 1e-9) / step).astype(np.int64), 0, slopes_next.size - 1)
    lam_loc = gamma * slopes_next[s_idx]

    # Net value per MW of each FCAS service (including activation & continuation impact)
    v_r6 = dt * max(p_r6, 0.0) + a_c * (dt * rrp - w_unit - coef_d * lam_loc)
    v_rreg = dt * max(p_rreg, 0.0) + a_r * (dt * rrp - w_unit - coef_d * lam_loc)
    v_l6 = dt * max(p_l6, 0.0) + a_c * (-dt * rrp - w_unit + coef_c * lam_loc)
    v_lreg = dt * max(p_lreg, 0.0) + a_r * (-dt * rrp - w_unit + coef_c * lam_loc)

    # Check if raise FCAS displaces positive-price solar behind the 15 MW connection:
    # Free headroom for solar before raise FCAS is (p_conn - d_mw + c_mw).
    # Displacing solar costs dt * rrp per MW when rrp > 0 and solar_avail > headroom_after_r.
    solar_avail = float(np.clip(solar_mw, 0.0, plant.p_solar_max))
    if rrp > 0.0 and solar_avail > 0.0:
        free_room = plant.p_conn - d_vec + c_vec
        # First fill up to non-curtailing raise room free of solar opportunity cost,
        # OR simply solve the 2-piece exact optimum over r_r <= cap_r:
        no_clip_room = np.maximum(0.0, free_room - solar_avail)
        # Candidate 1: keep r_r <= no_clip_room (zero solar displacement)
        # Candidate 2: use full beneficial r_r (paying solar opportunity cost dt * rrp per MW beyond no_clip_room)
        cands_r = []
        for use_disp in (False, True):
            lim_r = cap_r if use_disp else np.minimum(cap_r, no_clip_room)
            pen = dt * rrp if use_disp else 0.0
            vr6_eff = v_r6 - pen
            vrreg_eff = v_rreg - pen
            if use_disp:
                # Re-evaluate net gain relative to no_clip_room:
                pass
            r6_first = vr6_eff >= vrreg_eff
            r_r6_c = np.where(r6_first & (vr6_eff > 0.0), np.minimum(lim_r, plant.r_max_each), 0.0)
            r_rreg_c = np.where((~r6_first) & (vrreg_eff > 0.0), np.minimum(lim_r, plant.r_max_each), 0.0)
            rem = np.maximum(0.0, lim_r - r_r6_c - r_rreg_c)
            r_r6_c = np.where((~r6_first) & (vr6_eff > 0.0), np.minimum(rem, plant.r_max_each), r_r6_c)
            r_rreg_c = np.where(r6_first & (vrreg_eff > 0.0), np.minimum(rem, plant.r_max_each), r_rreg_c)
            # Also handle when v_r > 0 up to no_clip_room and v_r - dt*rrp <= 0 beyond:
            cands_r.append((r_r6_c, r_rreg_c))

        # Third exact candidate: allocate greedily ignoring penalty first inside no_clip_room,
        # then continue beyond no_clip_room only if v > dt * rrp.
        r6_gt = v_r6 >= v_rreg
        r_r6_3 = np.where(r6_gt & (v_r6 > 0.0), np.minimum(cap_r, plant.r_max_each), 0.0)
        r_rreg_3 = np.where((~r6_gt) & (v_rreg > 0.0), np.minimum(cap_r, plant.r_max_each), 0.0)
        # Cap if marginal value <= dt * rrp beyond no_clip_room: handled by comparing cands 1, 2 & full!
        # Since objective in r_r is concave piecewise linear with breakpoint at no_clip_room,
        # the global maximum on [0, cap_r] MUST occur at one of {cands[0], full greedily at (v > 0), full greedily at (v > dt*rrp)}.
        cands_r.append((
            np.where(v_r6 > dt * rrp, r_r6_3, np.minimum(r_r6_3, no_clip_room)),
            np.where(v_rreg > dt * rrp, r_rreg_3, np.minimum(r_rreg_3, np.maximum(0.0, no_clip_room - np.where(v_r6 > dt * rrp, r_r6_3, np.minimum(r_r6_3, no_clip_room))))),
        ))
    else:
        r6_gt = v_r6 >= v_rreg
        r_r6_a = np.where(r6_gt & (v_r6 > 0.0), np.minimum(cap_r, plant.r_max_each), 0.0)
        r_rreg_a = np.where((~r6_gt) & (v_rreg > 0.0), np.minimum(cap_r, plant.r_max_each), 0.0)
        rem = np.maximum(0.0, cap_r - r_r6_a - r_rreg_a)
        r_r6_a = np.where((~r6_gt) & (v_r6 > 0.0), np.minimum(rem, plant.r_max_each), r_r6_a)
        r_rreg_a = np.where(r6_gt & (v_rreg > 0.0), np.minimum(rem, plant.r_max_each), r_rreg_a)
        cands_r = [(r_r6_a, r_rreg_a)]

    # Lower FCAS optimal allocation (never hurts solar export headroom!)
    l6_gt = v_l6 >= v_lreg
    r_l6 = np.where(l6_gt & (v_l6 > 0.0), np.minimum(cap_l, plant.r_max_each), 0.0)
    r_lreg = np.where((~l6_gt) & (v_lreg > 0.0), np.minimum(cap_l, plant.r_max_each), 0.0)
    rem_l = np.maximum(0.0, cap_l - r_l6 - r_lreg)
    r_l6 = np.where((~l6_gt) & (v_l6 > 0.0), np.minimum(rem_l, plant.r_max_each), r_l6)
    r_lreg = np.where(l6_gt & (v_lreg > 0.0), np.minimum(rem_l, plant.r_max_each), r_lreg)

    best_q = np.full(e_grid.size, -1e18, dtype=float)
    for r_r6, r_rreg in cands_r:
        r_r = r_r6 + r_rreg
        if rrp <= 0.0:
            s_used = np.zeros_like(d_vec)
        else:
            s_used = np.minimum(solar_avail, np.maximum(0.0, plant.p_conn - d_vec + c_vec - r_r))

        d_tot = d_vec + a_c * r_r6 + a_r * r_rreg
        c_tot = c_vec + a_c * r_l6 + a_r * r_lreg
        e_next = np.clip(e_col + coef_c * c_tot - coef_d * d_tot, plant.e_min, plant.e_max)

        net_exp = s_used + d_tot - c_tot
        rev_e = dt * rrp * net_exp
        rev_f = dt * (
            max(p_r6, 0.0) * r_r6
            + max(p_l6, 0.0) * r_l6
            + max(p_rreg, 0.0) * r_rreg
            + max(p_lreg, 0.0) * r_lreg
        )
        wear = w_unit * (d_tot + c_tot)
        val = rev_e + rev_f - wear + gamma * _interp_1d_batch(e_next, e_grid, v_next)
        val = np.where(feasible, val, -1e18)
        best_q = np.maximum(best_q, np.max(val, axis=1))
    return best_q


def solve_hindsight_dp_targets(
    arrays: dict[str, np.ndarray],
    plant: CoOptPlant | None = None,
    n_grid: int = 41,
    n_actions: int = 21,
    gamma: float = 0.9965,
    slope_clip: tuple[float, float] = (-200.0, 2500.0),
    terminal_mark_aud_mwh: float = 75.0,
) -> dict[str, np.ndarray]:
    """Compute exact backward-DP marginal continuation value slopes lambda_t*(E).

    Returns e_grid (shape (n_grid,)) and slopes (shape (T, n_grid - 1)) guaranteed
    non-increasing in E via PAVA. Note lambda_t* gives the marginal value at time t
    of having 1 extra MWh in post-decision SOC E_{t+1}, aligned with solver targets V(E').
    """
    plant = plant or CoOptPlant()
    rrp = arrays["rrp"]
    p_r6 = arrays["p_r6"]
    p_l6 = arrays["p_l6"]
    p_rreg = arrays["p_rreg"]
    p_lreg = arrays["p_lreg"]
    solar = arrays["solar_mw"]
    T = rrp.size

    e_grid = np.linspace(plant.e_min, plant.e_max, n_grid, dtype=float)
    step = e_grid[1] - e_grid[0]
    u_grid = np.linspace(-plant.p_max, plant.p_max, n_actions, dtype=float)

    v_next = terminal_mark_aud_mwh * e_grid
    # Shift invariant relative value so slopes stay well-conditioned
    v_next = v_next - v_next[0]
    slopes_out = np.zeros((T, n_grid - 1), dtype=np.float32)

    for t in range(T - 1, -1, -1):
        # Record continuation slopes seen FROM step t (i.e. slopes of V_{t+1})!
        raw_slopes = np.diff(v_next) / step
        clipped = np.clip(raw_slopes, slope_clip[0], slope_clip[1])
        slopes_out[t] = pava_nonincreasing(clipped).astype(np.float32)

        v_curr = _bellman_backup_single(
            v_next=v_next,
            e_grid=e_grid,
            u_grid=u_grid,
            rrp=float(rrp[t]),
            p_r6=float(p_r6[t]),
            p_l6=float(p_l6[t]),
            p_rreg=float(p_rreg[t]),
            p_lreg=float(p_lreg[t]),
            solar_mw=float(solar[t]),
            plant=plant,
            gamma=gamma,
        )
        v_next = v_curr - v_curr[0]

    return {"e_grid": e_grid, "slopes": slopes_out}


@dataclass
class StationaryDiurnalSDP:
    """Published baseline: Periodic Diurnal Stochastic Dynamic Programming policy."""

    e_grid: np.ndarray
    slopes_by_tod: np.ndarray  # shape (288, n_grid - 1)

    def slopes_for_tod(self, tod: int) -> np.ndarray:
        return self.slopes_by_tod[int(tod) % 288]


def solve_stationary_diurnal_sdp(
    arrays: dict[str, np.ndarray],
    plant: CoOptPlant | None = None,
    n_grid: int = 41,
    n_actions: int = 21,
    n_scen_per_tod: int = 24,
    gamma: float = 0.9965,
    n_iters: int = 100,
    tol: float = 1e-2,
) -> StationaryDiurnalSDP:
    """Solve periodic Bellman value iteration over 288 time-of-day buckets (Zheng et al. 2023)."""
    plant = plant or CoOptPlant()
    e_grid = np.linspace(plant.e_min, plant.e_max, n_grid, dtype=float)
    step = e_grid[1] - e_grid[0]
    u_grid = np.linspace(-plant.p_max, plant.p_max, n_actions, dtype=float)

    tod_arr = arrays["tod"]
    rrp = arrays["rrp"]
    p_r6 = arrays["p_r6"]
    p_l6 = arrays["p_l6"]
    p_rreg = arrays["p_rreg"]
    p_lreg = arrays["p_lreg"]
    solar = arrays["solar_mw"]

    # Build representative quantile-stratified scenarios per TOD bucket
    # preserving exact upper tail spikes & negative prices.
    buckets: list[list[tuple[float, float, float, float, float, float, float]]] = []
    q_probs = (np.arange(n_scen_per_tod, dtype=float) + 0.5) / n_scen_per_tod
    for tau in range(288):
        idx = np.flatnonzero(tod_arr == tau)
        if idx.size == 0:
            buckets.append([(75.0, 0.5, 0.5, 5.0, 3.0, 0.0, 1.0)])
            continue
        order = idx[np.argsort(rrp[idx])]
        sel_pos = np.clip(np.round(q_probs * (order.size - 1)).astype(int), 0, order.size - 1)
        picked = order[sel_pos]
        w = 1.0 / picked.size
        buckets.append(
            [
                (
                    w,
                    float(rrp[i]),
                    float(p_r6[i]),
                    float(p_l6[i]),
                    float(p_rreg[i]),
                    float(p_lreg[i]),
                    float(solar[i]),
                )
                for i in picked
            ]
        )

    v_table = np.zeros((288, n_grid), dtype=float)
    median_rrp = float(np.median(rrp))
    v_table[:] = median_rrp * e_grid[None, :]
    v_table -= v_table[:, :1]

    for _ in range(n_iters):
        v_old = v_table.copy()
        max_slope_delta = 0.0
        for tau in range(287, -1, -1):
            v_next = v_table[(tau + 1) % 288]
            v_acc = np.zeros(n_grid, dtype=float)
            for w, pr, pr6, pl6, prr, plr, sol in buckets[tau]:
                v_acc += w * _bellman_backup_single(
                    v_next=v_next,
                    e_grid=e_grid,
                    u_grid=u_grid,
                    rrp=pr,
                    p_r6=pr6,
                    p_l6=pl6,
                    p_rreg=prr,
                    p_lreg=plr,
                    solar_mw=sol,
                    plant=plant,
                    gamma=gamma,
                )
            v_new = v_acc - v_acc[0]
            slope_diff = float(np.max(np.abs(np.diff(v_new) - np.diff(v_old[tau])) / step))
            if slope_diff > max_slope_delta:
                max_slope_delta = slope_diff
            v_table[tau] = v_new
        if max_slope_delta < tol:
            break

    slopes_by_tod = np.zeros((288, n_grid - 1), dtype=float)
    for tau in range(288):
        raw_s = np.diff(v_table[(tau + 1) % 288]) / step
        slopes_by_tod[tau] = pava_nonincreasing(raw_s)
    return StationaryDiurnalSDP(e_grid=e_grid, slopes_by_tod=slopes_by_tod)


class CoOptConcaveCritic(nn.Module):
    """Context-conditioned input-concave continuation value critic V_phi(x_t, E).

    Outputs K = n_grid - 1 marginal slopes guaranteed monotonically non-increasing
    by construction: lambda_0 >= lambda_1 >= ... >= lambda_{K-1}.
    """

    def __init__(self, in_dim: int, n_slopes: int = 40, hidden_dim: int = 128) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n_slopes = n_slopes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_slopes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        last = raw[:, -1:]
        if self.n_slopes == 1:
            return last
        inc = F.softplus(raw[:, :-1])
        # Reverse cumulative sum of non-negative increments -> exact non-increasing slopes
        tail_cum = torch.flip(torch.cumsum(torch.flip(inc, dims=[1]), dim=1), dims=[1])
        return torch.cat([last + tail_cum, last], dim=1)


class CoOptResidualCritic(nn.Module):
    """Context-conditioned residual adjustment over Stationary Diurnal SDP slopes.

    Predicts signed adjustment delta_phi(x_t); at inference, `base_sdp(tod) + delta_phi(x_t)`
    is PAVA-projected onto non-increasing slopes so global concavity in E is exact.
    """

    def __init__(self, in_dim: int, n_slopes: int = 20, hidden_dim: int = 128) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n_slopes = n_slopes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, n_slopes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TrainedNeuralCritic:
    """CPU/inference wrapper supporting direct concave OR residual-over-SDP critics."""

    model: nn.Module
    feat_mean: np.ndarray
    feat_std: np.ndarray
    e_grid: np.ndarray
    base_slopes_by_tod: np.ndarray | None = None

    def predict_slopes(self, feat_row: np.ndarray, tod: int | None = None) -> np.ndarray:
        z = (feat_row - self.feat_mean) / self.feat_std
        with torch.no_grad():
            t = torch.from_numpy(z[None, :].astype(np.float32))
            out = self.model(t).cpu().numpy()[0].astype(float)
        if self.base_slopes_by_tod is not None and tod is not None:
            out = self.base_slopes_by_tod[int(tod) % 288] + out
        return pava_nonincreasing(out)

    def predict_batch(
        self, feat_mat: np.ndarray, tod_arr: np.ndarray | None = None
    ) -> np.ndarray:
        z = (feat_mat - self.feat_mean) / self.feat_std
        with torch.no_grad():
            t = torch.from_numpy(z.astype(np.float32))
            out = self.model(t).cpu().numpy().astype(float)
        if self.base_slopes_by_tod is not None and tod_arr is not None:
            base = self.base_slopes_by_tod[np.asarray(tod_arr, dtype=int) % 288]
            out = base + out
        for i in range(out.shape[0]):
            out[i] = pava_nonincreasing(out[i])
        return out

    def predict_batch_at_tod(
        self, feat_mat: np.ndarray, target_tod: np.ndarray
    ) -> np.ndarray:
        """Strictly causal terminal critic: residual uses causal features F_{t-1},
        combined with deterministic future calendar clock target_tod."""
        return self.predict_batch(feat_mat, tod_arr=target_tod)


def train_neural_adp_critic(
    X_train: np.ndarray,
    y_slopes_train: np.ndarray,
    X_val: np.ndarray,
    y_slopes_val: np.ndarray,
    e_grid: np.ndarray,
    base_slopes_by_tod: np.ndarray | None = None,
    tod_train: np.ndarray | None = None,
    tod_val: np.ndarray | None = None,
    seed: int = 42,
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> tuple[TrainedNeuralCritic, dict[str, list[float]]]:
    """Train concave Neural-ADP critic (direct or residual over Stationary SDP)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feat_mean = X_train.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_train.std(axis=0), 1e-4).astype(np.float32)

    residual_mode = (
        base_slopes_by_tod is not None and tod_train is not None and tod_val is not None
    )
    if residual_mode:
        b_tr = base_slopes_by_tod[np.asarray(tod_train, dtype=int) % 288]
        b_va = base_slopes_by_tod[np.asarray(tod_val, dtype=int) % 288]
        target_tr = (y_slopes_train - b_tr).astype(np.float32)
        target_va = (y_slopes_val - b_va).astype(np.float32)
    else:
        target_tr = y_slopes_train.astype(np.float32)
        target_va = y_slopes_val.astype(np.float32)

    X_tr_z = torch.from_numpy(((X_train - feat_mean) / feat_std).astype(np.float32))
    Y_tr = torch.from_numpy(target_tr)
    X_va_z = torch.from_numpy(((X_val - feat_mean) / feat_std).astype(np.float32)).to(device)
    Y_va = torch.from_numpy(target_va).to(device)

    n_slopes = y_slopes_train.shape[1]
    if residual_mode:
        model: nn.Module = CoOptResidualCritic(in_dim=X_train.shape[1], n_slopes=n_slopes).to(device)
    else:
        model = CoOptConcaveCritic(in_dim=X_train.shape[1], n_slopes=n_slopes).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.HuberLoss(delta=30.0)

    n_tr = X_tr_z.shape[0]
    best_val = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss = 0.0
        n_batches = 0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_z[idx].to(device)
            yb = Y_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            if residual_mode:
                loss = loss + 0.005 * torch.mean(pred * pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss += float(loss.item())
            n_batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_va_z), Y_va).item())
        history["train_loss"].append(tr_loss / max(1, n_batches))
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if residual_mode:
        model_cpu: nn.Module = CoOptResidualCritic(in_dim=X_train.shape[1], n_slopes=n_slopes)
    else:
        model_cpu = CoOptConcaveCritic(in_dim=X_train.shape[1], n_slopes=n_slopes)
    model_cpu.load_state_dict(best_state)
    model_cpu.eval()
    return (
        TrainedNeuralCritic(
            model=model_cpu,
            feat_mean=feat_mean,
            feat_std=feat_std,
            e_grid=e_grid,
            base_slopes_by_tod=base_slopes_by_tod if residual_mode else None,
        ),
        history,
    )


class CoOptDynamicsForecaster:
    """Strictly causal GBDT dynamics forecaster for FCAS, solar, and RRP regimes.

    Provides:
    - 1-step predictions (fcas_4, solar_mw, p_spike, p_neg) for single-interval LP.
    - Multi-step horizon trajectory forecasts (H=12) for Learned-MPC + V_phi.
    """

    HORIZON_ANCHORS: tuple[int, ...] = (0, 1, 3, 6, 11)

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.fcas_models: dict[str, list[HistGradientBoostingRegressor]] = {
            k: [] for k in ("p_r6", "p_l6", "p_rreg", "p_lreg")
        }
        self.solar_models: list[HistGradientBoostingRegressor] = []
        self.rrp_models: list[HistGradientBoostingRegressor] = []
        self.spike_clf = HistGradientBoostingClassifier(
            max_depth=4, max_iter=120, learning_rate=0.06, random_state=random_state
        )
        self.neg_clf = HistGradientBoostingClassifier(
            max_depth=4, max_iter=120, learning_rate=0.06, random_state=random_state
        )

    def fit(self, X: np.ndarray, arrays: dict[str, np.ndarray], start: int, end: int) -> None:
        X_sl = X[start:end]
        rrp = arrays["rrp"]
        self.spike_clf.fit(X_sl, (rrp[start:end] >= 300.0).astype(int))
        self.neg_clf.fit(X_sl, (rrp[start:end] < 0.0).astype(int))

        for k in self.fcas_models:
            self.fcas_models[k].clear()
        self.solar_models.clear()
        self.rrp_models.clear()

        for h in self.HORIZON_ANCHORS:
            hi = end - h
            X_h = X[start:hi]
            # RRP multi-step prediction in asinh space (stabilizes extreme spikes)
            y_rrp = np.arcsinh(rrp[start + h : end] / 50.0)
            m_rrp = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_depth=4,
                max_iter=120,
                learning_rate=0.06,
                random_state=self.random_state + h,
            )
            m_rrp.fit(X_h, y_rrp)
            self.rrp_models.append(m_rrp)

            # Solar multi-step prediction
            y_sol = np.clip(arrays["solar_mw"][start + h : end], 0.0, 20.0)
            m_sol = HistGradientBoostingRegressor(
                max_depth=4,
                max_iter=100,
                learning_rate=0.06,
                random_state=self.random_state + 20 + h,
            )
            m_sol.fit(X_h, y_sol)
            self.solar_models.append(m_sol)

            # 4 FCAS prices in log1p space
            for k_idx, k in enumerate(("p_r6", "p_l6", "p_rreg", "p_lreg")):
                y_f = np.log1p(np.clip(arrays[k][start + h : end], 0.0, 5000.0))
                m_f = HistGradientBoostingRegressor(
                    max_depth=4,
                    max_iter=100,
                    learning_rate=0.06,
                    random_state=self.random_state + 40 + 10 * k_idx + h,
                )
                m_f.fit(X_h, y_f)
                self.fcas_models[k].append(m_f)

    def predict_episode_arrays(self, X: np.ndarray, horizon: int = 12) -> dict[str, np.ndarray]:
        """Batch-predict 1-step and horizon-step trajectories for an episode X (shape (T, d))."""
        T = X.shape[0]
        p_spike = self.spike_clf.predict_proba(X)[:, 1]
        p_neg = self.neg_clf.predict_proba(X)[:, 1]

        n_a = len(self.HORIZON_ANCHORS)
        rrp_a = np.column_stack(
            [50.0 * np.sinh(m.predict(X)) for m in self.rrp_models]
        )  # (T, n_a)
        sol_a = np.column_stack(
            [np.clip(m.predict(X), 0.0, 20.0) for m in self.solar_models]
        )
        fcas_a = np.stack(
            [
                np.column_stack([np.expm1(np.clip(m.predict(X), 0.0, 8.6)) for m in self.fcas_models[k]])
                for k in ("p_r6", "p_l6", "p_rreg", "p_lreg")
            ],
            axis=-1,
        )  # (T, n_a, 4)

        # Piecewise-linear interpolation along step anchors [0..horizon-1]
        anchors = np.asarray(self.HORIZON_ANCHORS, dtype=float)
        h_grid = np.arange(horizon, dtype=float)
        rrp_h = np.empty((T, horizon), dtype=float)
        sol_h = np.empty((T, horizon), dtype=float)
        fcas_h = np.empty((T, horizon, 4), dtype=float)

        for h_idx, hv in enumerate(h_grid):
            pos = int(np.searchsorted(anchors, hv, side="right")) - 1
            pos = max(0, min(pos, n_a - 2))
            if hv >= anchors[-1]:
                w = 1.0
            else:
                w = float((hv - anchors[pos]) / (anchors[pos + 1] - anchors[pos]))
            rrp_h[:, h_idx] = (1.0 - w) * rrp_a[:, pos] + w * rrp_a[:, pos + 1]
            sol_h[:, h_idx] = (1.0 - w) * sol_a[:, pos] + w * sol_a[:, pos + 1]
            fcas_h[:, h_idx, :] = (1.0 - w) * fcas_a[:, pos, :] + w * fcas_a[:, pos + 1, :]

        return {
            "p_spike": p_spike,
            "p_neg": p_neg,
            "fcas_1": fcas_h[:, 0, :],
            "solar_1": sol_h[:, 0],
            "rrp_h": rrp_h,
            "solar_h": sol_h,
            "fcas_h": fcas_h,
        }


def build_diurnal_mpc_forecast(
    arrays: dict[str, np.ndarray],
    train_arrays: dict[str, np.ndarray],
    t: int,
    horizon: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal baseline forecast for Rolling-Horizon MILP MPC (H=36 = 3 hours).

    Blends persisted causal values at (t-1) with training-set diurnal medians
    (smoothly decaying from persistence to diurnal over 6 steps) — strictly causal!
    """
    rrp_lag1 = float(arrays["rrp"][max(0, t - 1)])
    sol_lag1 = float(arrays["solar_mw"][max(0, t - 1)])
    f_lag1 = np.array(
        [
            float(arrays["p_r6"][max(0, t - 1)]),
            float(arrays["p_l6"][max(0, t - 1)]),
            float(arrays["p_rreg"][max(0, t - 1)]),
            float(arrays["p_lreg"][max(0, t - 1)]),
        ],
        dtype=float,
    )

    tod_t = int(arrays["tod"][t])
    rrp_out = np.empty(horizon, dtype=float)
    sol_out = np.empty(horizon, dtype=float)
    fcas_out = np.empty((horizon, 4), dtype=float)

    for h in range(horizon):
        tau = (tod_t + h) % 288
        w_pers = float(np.exp(-h / 4.0))
        rrp_out[h] = w_pers * np.clip(rrp_lag1, -200.0, 500.0) + (1.0 - w_pers) * float(
            train_arrays["diurnal_rrp_med"][tau]
        )
        sol_out[h] = w_pers * sol_lag1 + (1.0 - w_pers) * float(
            train_arrays["diurnal_solar_mean"][tau]
        )
        fcas_out[h] = w_pers * np.clip(f_lag1, 0.0, 100.0) + (1.0 - w_pers) * train_arrays[
            "diurnal_fcas_med"
        ][tau]
    return rrp_out, fcas_out, sol_out


def compute_diurnal_stats(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Precompute training-set diurnal baseline statistics (no future leakage)."""
    tod = arrays["tod"]
    diurnal_rrp_med = np.zeros(288, dtype=float)
    diurnal_solar_mean = np.zeros(288, dtype=float)
    diurnal_fcas_med = np.zeros((288, 4), dtype=float)
    for tau in range(288):
        m = tod == tau
        if np.any(m):
            diurnal_rrp_med[tau] = float(np.median(arrays["rrp"][m]))
            diurnal_solar_mean[tau] = float(np.mean(arrays["solar_mw"][m]))
            diurnal_fcas_med[tau] = [
                float(np.median(arrays["p_r6"][m])),
                float(np.median(arrays["p_l6"][m])),
                float(np.median(arrays["p_rreg"][m])),
                float(np.median(arrays["p_lreg"][m])),
            ]
    return {
        "diurnal_rrp_med": diurnal_rrp_med,
        "diurnal_solar_mean": diurnal_solar_mean,
        "diurnal_fcas_med": diurnal_fcas_med,
        "global_rrp_med": float(np.median(arrays["rrp"])),
    }
