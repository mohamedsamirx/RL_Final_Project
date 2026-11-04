"""Scenario-Based Mean-CVaR Linear Program for Battery Bidding.

Implementation of the exact linear programming reformulation for price-taker
energy storage bidding under price uncertainty from:
Vincent Yinjun-Wang and Madeleine Udell (2026),
"Battery Bidding under Price Uncertainty in Wholesale Electricity Markets",
arXiv:2606.14050.

Methodology:
- Given candidate generation price bands {p_{d,b}} and consumption price bands {p_{c,b}}.
- Scenarios {pi^{(s)}} drawn from trailing historical price distribution.
- Decision variables: incremental offered capacities q_{d,b} >= 0 and q_{c,b} >= 0.
- Cleared volumes per scenario are linear in q:
    x^{(s)} = sum_{b: p_{d,b} <= pi^{(s)}} q_{d,b}
    y^{(s)} = sum_{b: p_{c,b} >= pi^{(s)}} q_{c,b}
- Scenario net revenue:
    Rev^{(s)} = (pi^{(s)} - c_wear) * x^{(s)} * DT - (pi^{(s)} + c_wear) * y^{(s)} * DT
                + lambda_term * (E - x^{(s)}*DT/eta_d + y^{(s)}*DT*eta_c)
- Objective: Maximize Mean - beta_cvar * CVaR_{alpha}(Loss)
  Reformulated via Rockafellar-Uryasev (2000) into an exact linear program (LP)
  solved via HiGHS.
"""
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from solar_bidding.model import Battery, DT
from solar_bidding.bdu_bidding import BDUBid, BDUBand, MARKET_FLOOR_AUD, MARKET_CAP_2025_AUD


def build_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
    terminal_val_aud_mwh: float = 60.0,
) -> BDUBid:
    """Construct an optimal BDUBid by solving the Yinjun-Wang & Udell (2026) Scenario Mean-CVaR LP.
    
    Parameters:
    - frame: Market historical frame containing 'RRP'
    - t: Current interval index (causally trailing data only)
    - energy: Current state of charge in MWh
    - battery: Battery specification dataclass
    - market_cap_aud: Upper market price cap for interval timestamp
    - beta_cvar: Weight on CVaR risk penalty
    - alpha_quantile: Risk tail percentile (e.g. 0.20 for worst quintile)
    - num_scenarios: Number of trailing scenario draws
    - terminal_val_aud_mwh: Valuation of residual stored energy
    """
    # 1. Physical headroom limits for this interval
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)

    # Fast exit if no headroom
    if avail_c <= 1e-4 and avail_d <= 1e-4:
        return BDUBid(consumption_bands=[], generation_bands=[])

    # 2. Extract trailing price scenarios (strict causality: up to t - 1)
    hist_len = min(t, 288)  # trailing 24 hours
    if hist_len >= 12:
        trailing = frame.RRP.iloc[max(0, t - hist_len) : t].to_numpy(dtype=np.float64)
        if len(trailing) > num_scenarios:
            # Deterministic strided subsample covering the full trailing distribution
            indices = np.linspace(0, len(trailing) - 1, num_scenarios, dtype=int)
            scenarios = trailing[indices]
        else:
            scenarios = trailing
    else:
        # Default scenario distribution if history is too short
        scenarios = np.array([-50.0, 0.0, 30.0, 50.0, 100.0, 300.0, 1000.0, 5000.0], dtype=np.float64)

    S = len(scenarios)

    # 3. Fixed candidate price grids ensuring cross-direction convexity (max P_c < min P_d)
    # Consumption bands: negative absorption up to low grid charging
    p_c_grid = np.array([-100.0, 0.0, 25.0, 45.0], dtype=np.float64)
    # Generation bands: peak commercial up to market cap
    p_d_grid = np.array([85.0, 150.0, 350.0, 1500.0, market_cap_aud], dtype=np.float64)

    B_c = len(p_c_grid)
    B_d = len(p_d_grid)

    # 4. Scenario revenue matrix coefficients
    # Rev^(s) = sum_b C_d[s, b] * q_d[b] + sum_b C_c[s, b] * q_c[b]
    C_d = np.zeros((S, B_d), dtype=np.float64)
    C_c = np.zeros((S, B_c), dtype=np.float64)

    c_wear = battery.degradation_aud_mwh
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge

    for s in range(S):
        pi = scenarios[s]
        for b in range(B_d):
            if pi >= p_d_grid[b]:
                # Net arbitrage cash minus wear minus lost terminal inventory
                C_d[s, b] = (pi - c_wear - terminal_val_aud_mwh / eta_d) * DT
        for b in range(B_c):
            if pi <= p_c_grid[b]:
                # Absorption payment/cost minus wear plus gained terminal inventory
                C_c[s, b] = (-pi - c_wear + terminal_val_aud_mwh * eta_c) * DT

    # 5. Formulate standard LP: min c_obj^T z
    # Variables z: [q_d (B_d), q_c (B_c), zeta (1), u_1 ... u_S (S)]
    n_vars = B_d + B_c + 1 + S
    c_obj = np.zeros(n_vars, dtype=np.float64)

    # Expected revenue contribution: -1/S sum_s Rev^(s)
    c_obj[:B_d] = -np.mean(C_d, axis=0)
    c_obj[B_d : B_d + B_c] = -np.mean(C_c, axis=0)

    # Rockafellar-Uryasev (2000) CVaR tail loss contribution:
    # min zeta + 1/(alpha_tail * S) sum_s u_s
    # where alpha_quantile = 0.20 is the tail probability mass (worst 20% loss tail).
    # Confidence level gamma = 1 - alpha_quantile = 0.80.
    c_obj[B_d + B_c] = beta_cvar
    c_obj[B_d + B_c + 1 :] = beta_cvar / (alpha_quantile * S)

    # Constraints:
    # A_ub * z <= b_ub
    A_ub = []
    b_ub = []

    # Constraint 1: Tail loss slack u_s >= -Rev^(s) - zeta  ==>  -Rev^(s) - zeta - u_s <= 0
    for s in range(S):
        row = np.zeros(n_vars, dtype=np.float64)
        row[:B_d] = -C_d[s]
        row[B_d : B_d + B_c] = -C_c[s]
        row[B_d + B_c] = -1.0       # -zeta
        row[B_d + B_c + 1 + s] = -1.0 # -u_s
        A_ub.append(row)
        b_ub.append(0.0)

    # Constraint 2: Total discharge <= avail_d
    row_d = np.zeros(n_vars, dtype=np.float64)
    row_d[:B_d] = 1.0
    A_ub.append(row_d)
    b_ub.append(avail_d)

    # Constraint 3: Total charge <= avail_c
    row_c = np.zeros(n_vars, dtype=np.float64)
    row_c[B_d : B_d + B_c] = 1.0
    A_ub.append(row_c)
    b_ub.append(avail_c)

    bounds = (
        [(0.0, avail_d)] * B_d +
        [(0.0, avail_c)] * B_c +
        [(None, None)] +          # zeta (unbounded real)
        [(0.0, None)] * S         # u_s >= 0
    )

    res = linprog(
        c_obj,
        A_ub=np.array(A_ub, dtype=np.float64),
        b_ub=np.array(b_ub, dtype=np.float64),
        bounds=bounds,
        method="highs",
    )

    c_bands = []
    d_bands = []

    if res.success:
        q_d_opt = np.maximum(0.0, res.x[:B_d])
        q_c_opt = np.maximum(0.0, res.x[B_d : B_d + B_c])

        # Formulate BDUBand objects for non-zero allocations
        band_id = 1
        for b in range(B_c):
            if q_c_opt[b] > 1e-4:
                c_bands.append(BDUBand(band_id, float(q_c_opt[b]), float(p_c_grid[b])))
                band_id += 1

        band_id = 1
        for b in range(B_d):
            if q_d_opt[b] > 1e-4:
                d_bands.append(BDUBand(band_id, float(q_d_opt[b]), float(p_d_grid[b])))
                band_id += 1
    else:
        # Fallback to conservative threshold if solver encounters issues
        if avail_d > 1e-4:
            d_bands.append(BDUBand(1, avail_d, 300.0))
        if avail_c > 1e-4:
            c_bands.append(BDUBand(1, avail_c, 30.0))

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid



def build_critic_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float,
    critic,
    device,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
) -> BDUBid:
    """Concave-Critic-Grounded Scenario Mean-CVaR LP (Hybrid OR + RL).

    Breaks the linear-terminal column dominance degeneracy of standard single-period
    scenario LPs by evaluating the learned Input-Concave Bellman Critic lambda_phi(x, E_b)
    across successive state-of-charge depletion slices b = 1 ... B_d.
    """
    import torch
    from solar_bidding.dab_net import extract_causal_features

    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)
    if avail_c <= 1e-4 and avail_d <= 1e-4:
        return BDUBid(consumption_bands=[], generation_bands=[])

    feat = extract_causal_features(frame, t)
    ctx_t = torch.tensor(feat[1:], dtype=torch.float32, device=device).unsqueeze(0)

    B_d = 5
    B_c = 4
    e_slices_d = np.linspace(max(0.0, energy - 0.8 * energy), energy, B_d)[::-1].copy()
    with torch.no_grad():
        ctx_rep = ctx_t.repeat(B_d, 1)
        e_t = torch.tensor(e_slices_d, dtype=torch.float32, device=device).unsqueeze(-1)
        _, lam_d = critic(ctx_rep, e_t)
        lam_d = lam_d.squeeze(-1).cpu().numpy()

    scarcity_escalation = np.array([1.0, 1.35, 2.2, 5.0, 14.0], dtype=np.float64)
    lam_slice_d = lam_d * scarcity_escalation
    p_d_grid = np.maximum(
        85.0,
        np.minimum(
            3500.0,
            lam_slice_d / battery.eta_discharge + battery.degradation_aud_mwh + np.arange(B_d) * 15.0,
        ),
    )
    p_c_grid = np.array(
        [-450.0, -25.0, 15.0, min(p_d_grid[0] - 5.0, float(lam_d[0] * battery.eta_charge - 15.0))],
        dtype=np.float64,
    )
    p_c_grid = np.sort(p_c_grid)

    hist_len = min(t, 288)
    if hist_len >= 12:
        trailing = frame.RRP.iloc[max(0, t - hist_len) : t].to_numpy(dtype=np.float64)
        idx = np.linspace(0, len(trailing) - 1, min(num_scenarios, len(trailing)), dtype=int)
        scenarios = np.concatenate([trailing[idx], np.array([-1000.0, 500.0, 2000.0, 6000.0], dtype=np.float64)])
    else:
        scenarios = np.array([-1000.0, 0.0, 30.0, 80.0, 200.0, 600.0, 2000.0, 6000.0], dtype=np.float64)

    S = len(scenarios)
    C_d = np.zeros((S, B_d), dtype=np.float64)
    C_c = np.zeros((S, B_c), dtype=np.float64)
    c_wear = battery.degradation_aud_mwh
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge
    lam_charge_slices = np.array([-400.0, lam_d[0] * 0.4, lam_d[0] * 0.7, lam_d[0] * 0.95], dtype=np.float64)

    for s in range(S):
        pi = scenarios[s]
        for b in range(B_d):
            if pi >= p_d_grid[b]:
                C_d[s, b] = (pi - c_wear - lam_slice_d[b] / eta_d) * DT
        for b in range(B_c):
            if pi <= p_c_grid[b]:
                C_c[s, b] = (-pi - c_wear + lam_charge_slices[b] * eta_c) * DT

    n_vars = B_d + B_c + 1 + S
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:B_d] = -np.mean(C_d, axis=0)
    c_obj[B_d : B_d + B_c] = -np.mean(C_c, axis=0)
    # Rockafellar-Uryasev (2000) CVaR tail loss contribution for worst alpha_quantile fraction:
    c_obj[B_d + B_c] = beta_cvar
    c_obj[B_d + B_c + 1 :] = beta_cvar / (alpha_quantile * S)

    A_ub = []
    b_ub = []
    for s in range(S):
        row = np.zeros(n_vars, dtype=np.float64)
        row[:B_d] = -C_d[s]
        row[B_d : B_d + B_c] = -C_c[s]
        row[B_d + B_c] = -1.0
        row[B_d + B_c + 1 + s] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)

    bounds = (
        [(0.0, avail_d / B_d)] * B_d
        + [(0.0, avail_c / B_c)] * B_c
        + [(None, None)]
        + [(0.0, None)] * S
    )
    res = linprog(
        c_obj,
        A_ub=np.array(A_ub, dtype=np.float64),
        b_ub=np.array(b_ub, dtype=np.float64),
        bounds=bounds,
        method="highs",
    )

    c_bands = []
    d_bands = []
    if res.success:
        q_d_opt = np.maximum(0.0, res.x[:B_d])
        q_c_opt = np.maximum(0.0, res.x[B_d : B_d + B_c])
        band_id = 1
        for b in range(B_c):
            if q_c_opt[b] > 1e-4:
                c_bands.append(BDUBand(band_id, float(q_c_opt[b]), float(p_c_grid[b])))
                band_id += 1
        band_id = 1
        for b in range(B_d):
            if q_d_opt[b] > 1e-4:
                d_bands.append(BDUBand(band_id, float(q_d_opt[b]), float(p_d_grid[b])))
                band_id += 1

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid



def build_heuristic_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
) -> BDUBid:
    """Heuristic SOC-Hurdle Scenario Mean-CVaR LP (Controlled Baseline).

    Controlled comparator for build_critic_scenario_lp_bid: holds the exact same
    scenarios, slice bounds, and Rockafellar-Uryasev formulation constant, but
    evaluates a rule-based SOC hurdle lambda(E) = 300 + 1700*(1 - E/E_max)^2
    instead of the learned neural ConcaveValueCritic. Isolates the value of
    learned intertemporal continuation valuation from the structural multi-band LP setup.
    """
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)
    if avail_c <= 1e-4 and avail_d <= 1e-4:
        return BDUBid(consumption_bands=[], generation_bands=[])

    B_d = 5
    B_c = 4
    e_slices_d = np.linspace(max(0.0, energy - 0.8 * energy), energy, B_d)[::-1].copy()

    # Rule-based SOC hurdle schedule across the 5 slices
    soc_slices = np.clip(e_slices_d / battery.capacity_mwh, 0.0, 1.0)
    lam_d = 300.0 + 1700.0 * (1.0 - soc_slices) ** 2
    scarcity_escalation = np.array([1.0, 1.35, 2.2, 5.0, 14.0], dtype=np.float64)
    lam_slice_d = lam_d * scarcity_escalation

    p_d_grid = np.maximum(
        85.0,
        np.minimum(
            3500.0,
            lam_slice_d / battery.eta_discharge + battery.degradation_aud_mwh + np.arange(B_d) * 15.0,
        ),
    )
    p_c_grid = np.array(
        [-450.0, -25.0, 15.0, min(p_d_grid[0] - 5.0, float(lam_d[0] * battery.eta_charge - 15.0))],
        dtype=np.float64,
    )
    p_c_grid = np.sort(p_c_grid)

    hist_len = min(t, 288)
    if hist_len >= 12:
        trailing = frame.RRP.iloc[max(0, t - hist_len) : t].to_numpy(dtype=np.float64)
        idx = np.linspace(0, len(trailing) - 1, min(num_scenarios, len(trailing)), dtype=int)
        scenarios = np.concatenate([trailing[idx], np.array([-1000.0, 500.0, 2000.0, 6000.0], dtype=np.float64)])
    else:
        scenarios = np.array([-1000.0, 0.0, 30.0, 80.0, 200.0, 600.0, 2000.0, 6000.0], dtype=np.float64)

    S = len(scenarios)
    C_d = np.zeros((S, B_d), dtype=np.float64)
    C_c = np.zeros((S, B_c), dtype=np.float64)
    c_wear = battery.degradation_aud_mwh
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge
    lam_charge_slices = np.array([-400.0, lam_d[0] * 0.4, lam_d[0] * 0.7, lam_d[0] * 0.95], dtype=np.float64)

    for s in range(S):
        pi = scenarios[s]
        for b in range(B_d):
            if pi >= p_d_grid[b]:
                C_d[s, b] = (pi - c_wear - lam_slice_d[b] / eta_d) * DT
        for b in range(B_c):
            if pi <= p_c_grid[b]:
                C_c[s, b] = (-pi - c_wear + lam_charge_slices[b] * eta_c) * DT

    n_vars = B_d + B_c + 1 + S
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:B_d] = -np.mean(C_d, axis=0)
    c_obj[B_d : B_d + B_c] = -np.mean(C_c, axis=0)
    # Rockafellar-Uryasev (2000) CVaR tail loss contribution for worst alpha_quantile fraction:
    c_obj[B_d + B_c] = beta_cvar
    c_obj[B_d + B_c + 1 :] = beta_cvar / (alpha_quantile * S)

    A_ub = []
    b_ub = []
    for s in range(S):
        row = np.zeros(n_vars, dtype=np.float64)
        row[:B_d] = -C_d[s]
        row[B_d : B_d + B_c] = -C_c[s]
        row[B_d + B_c] = -1.0
        row[B_d + B_c + 1 + s] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)

    bounds = (
        [(0.0, avail_d / B_d)] * B_d
        + [(0.0, avail_c / B_c)] * B_c
        + [(None, None)]
        + [(0.0, None)] * S
    )
    res = linprog(
        c_obj,
        A_ub=np.array(A_ub, dtype=np.float64),
        b_ub=np.array(b_ub, dtype=np.float64),
        bounds=bounds,
        method="highs",
    )

    c_bands = []
    d_bands = []
    if res.success:
        q_d_opt = np.maximum(0.0, res.x[:B_d])
        q_c_opt = np.maximum(0.0, res.x[B_d : B_d + B_c])
        band_id = 1
        for b in range(B_c):
            if q_c_opt[b] > 1e-4:
                c_bands.append(BDUBand(band_id, float(q_c_opt[b]), float(p_c_grid[b])))
                band_id += 1
        band_id = 1
        for b in range(B_d):
            if q_d_opt[b] > 1e-4:
                d_bands.append(BDUBand(band_id, float(q_d_opt[b]), float(p_d_grid[b])))
                band_id += 1

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def build_sliced_linear_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float,
    terminal_val_aud_mwh: float = 60.0,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
) -> BDUBid:
    """Sliced Linear-Terminal Scenario Mean-CVaR LP (Controlled Baseline).

    Controlled comparator: holds the exact same tail-augmented scenarios and
    per-slice capacity bounds (avail_d / B_d, avail_c / B_c) as build_critic_scenario_lp_bid,
    but applies a constant linear terminal continuation valuation lambda_const = 60 AUD/MWh.
    Isolates whether performance gains come from structural multi-band slice capacity
    constraints alone versus state-of-charge dependent / learned continuation valuation.
    """
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)
    if avail_c <= 1e-4 and avail_d <= 1e-4:
        return BDUBid(consumption_bands=[], generation_bands=[])

    B_d = 5
    B_c = 4
    lam_const = float(terminal_val_aud_mwh)
    scarcity_escalation = np.array([1.0, 1.35, 2.2, 5.0, 14.0], dtype=np.float64)
    lam_slice_d = lam_const * scarcity_escalation

    p_d_grid = np.maximum(
        85.0,
        np.minimum(
            3500.0,
            lam_slice_d / battery.eta_discharge + battery.degradation_aud_mwh + np.arange(B_d) * 15.0,
        ),
    )
    p_c_grid = np.array(
        [-450.0, -25.0, 15.0, min(p_d_grid[0] - 5.0, float(lam_const * battery.eta_charge - 15.0))],
        dtype=np.float64,
    )
    p_c_grid = np.sort(p_c_grid)

    hist_len = min(t, 288)
    if hist_len >= 12:
        trailing = frame.RRP.iloc[max(0, t - hist_len) : t].to_numpy(dtype=np.float64)
        idx = np.linspace(0, len(trailing) - 1, min(num_scenarios, len(trailing)), dtype=int)
        scenarios = np.concatenate([trailing[idx], np.array([-1000.0, 500.0, 2000.0, 6000.0], dtype=np.float64)])
    else:
        scenarios = np.array([-1000.0, 0.0, 30.0, 80.0, 200.0, 600.0, 2000.0, 6000.0], dtype=np.float64)

    S = len(scenarios)
    C_d = np.zeros((S, B_d), dtype=np.float64)
    C_c = np.zeros((S, B_c), dtype=np.float64)
    c_wear = battery.degradation_aud_mwh
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge
    lam_charge_slices = np.array([-400.0, lam_const * 0.4, lam_const * 0.7, lam_const * 0.95], dtype=np.float64)

    for s in range(S):
        pi = scenarios[s]
        for b in range(B_d):
            if pi >= p_d_grid[b]:
                C_d[s, b] = (pi - c_wear - lam_slice_d[b] / eta_d) * DT
        for b in range(B_c):
            if pi <= p_c_grid[b]:
                C_c[s, b] = (-pi - c_wear + lam_charge_slices[b] * eta_c) * DT

    n_vars = B_d + B_c + 1 + S
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:B_d] = -np.mean(C_d, axis=0)
    c_obj[B_d : B_d + B_c] = -np.mean(C_c, axis=0)
    c_obj[B_d + B_c] = beta_cvar
    c_obj[B_d + B_c + 1 :] = beta_cvar / (alpha_quantile * S)

    A_ub = []
    b_ub = []
    for s in range(S):
        row = np.zeros(n_vars, dtype=np.float64)
        row[:B_d] = -C_d[s]
        row[B_d : B_d + B_c] = -C_c[s]
        row[B_d + B_c] = -1.0
        row[B_d + B_c + 1 + s] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)

    bounds = (
        [(0.0, avail_d / B_d)] * B_d
        + [(0.0, avail_c / B_c)] * B_c
        + [(None, None)]
        + [(0.0, None)] * S
    )
    res = linprog(
        c_obj,
        A_ub=np.array(A_ub, dtype=np.float64),
        b_ub=np.array(b_ub, dtype=np.float64),
        bounds=bounds,
        method="highs",
    )

    c_bands = []
    d_bands = []
    if res.success:
        q_d_opt = np.maximum(0.0, res.x[:B_d])
        q_c_opt = np.maximum(0.0, res.x[B_d : B_d + B_c])
        band_id = 1
        for b in range(B_c):
            if q_c_opt[b] > 1e-4:
                c_bands.append(BDUBand(band_id, float(q_c_opt[b]), float(p_c_grid[b])))
                band_id += 1
        band_id = 1
        for b in range(B_d):
            if q_d_opt[b] > 1e-4:
                d_bands.append(BDUBand(band_id, float(q_d_opt[b]), float(p_d_grid[b])))
                band_id += 1

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def build_calibrated_heuristic_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
) -> BDUBid:
    """Calibrated SOC-Hurdle Scenario Mean-CVaR LP (Controlled Baseline).

    Controlled comparator: holds scenarios, slice bounds, and Rockafellar-Uryasev
    formulation constant, and evaluates a calibrated SOC curve matching the empirical
    scale of the learned ConcaveValueCritic:
    lambda_calib(E) = 35.0 + 85.0 * (1.0 - E / E_max)^2  (spans $35 to $120 AUD/MWh).
    Directly isolates the value of learned state-contingent exogenous features from
    rule-based SOC-dependent valuation.
    """
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)
    if avail_c <= 1e-4 and avail_d <= 1e-4:
        return BDUBid(consumption_bands=[], generation_bands=[])

    B_d = 5
    B_c = 4
    e_slices_d = np.linspace(max(0.0, energy - 0.8 * energy), energy, B_d)[::-1].copy()

    # Calibrated SOC hurdle schedule matching the empirical scale of ConcaveValueCritic
    soc_slices = np.clip(e_slices_d / battery.capacity_mwh, 0.0, 1.0)
    lam_d = 35.0 + 85.0 * (1.0 - soc_slices) ** 2
    scarcity_escalation = np.array([1.0, 1.35, 2.2, 5.0, 14.0], dtype=np.float64)
    lam_slice_d = lam_d * scarcity_escalation

    p_d_grid = np.maximum(
        85.0,
        np.minimum(
            3500.0,
            lam_slice_d / battery.eta_discharge + battery.degradation_aud_mwh + np.arange(B_d) * 15.0,
        ),
    )
    p_c_grid = np.array(
        [-450.0, -25.0, 15.0, min(p_d_grid[0] - 5.0, float(lam_d[0] * battery.eta_charge - 15.0))],
        dtype=np.float64,
    )
    p_c_grid = np.sort(p_c_grid)

    hist_len = min(t, 288)
    if hist_len >= 12:
        trailing = frame.RRP.iloc[max(0, t - hist_len) : t].to_numpy(dtype=np.float64)
        idx = np.linspace(0, len(trailing) - 1, min(num_scenarios, len(trailing)), dtype=int)
        scenarios = np.concatenate([trailing[idx], np.array([-1000.0, 500.0, 2000.0, 6000.0], dtype=np.float64)])
    else:
        scenarios = np.array([-1000.0, 0.0, 30.0, 80.0, 200.0, 600.0, 2000.0, 6000.0], dtype=np.float64)

    S = len(scenarios)
    C_d = np.zeros((S, B_d), dtype=np.float64)
    C_c = np.zeros((S, B_c), dtype=np.float64)
    c_wear = battery.degradation_aud_mwh
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge
    lam_charge_slices = np.array([-400.0, lam_d[0] * 0.4, lam_d[0] * 0.7, lam_d[0] * 0.95], dtype=np.float64)

    for s in range(S):
        pi = scenarios[s]
        for b in range(B_d):
            if pi >= p_d_grid[b]:
                C_d[s, b] = (pi - c_wear - lam_slice_d[b] / eta_d) * DT
        for b in range(B_c):
            if pi <= p_c_grid[b]:
                C_c[s, b] = (-pi - c_wear + lam_charge_slices[b] * eta_c) * DT

    n_vars = B_d + B_c + 1 + S
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:B_d] = -np.mean(C_d, axis=0)
    c_obj[B_d : B_d + B_c] = -np.mean(C_c, axis=0)
    c_obj[B_d + B_c] = beta_cvar
    c_obj[B_d + B_c + 1 :] = beta_cvar / (alpha_quantile * S)

    A_ub = []
    b_ub = []
    for s in range(S):
        row = np.zeros(n_vars, dtype=np.float64)
        row[:B_d] = -C_d[s]
        row[B_d : B_d + B_c] = -C_c[s]
        row[B_d + B_c] = -1.0
        row[B_d + B_c + 1 + s] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)

    bounds = (
        [(0.0, avail_d / B_d)] * B_d
        + [(0.0, avail_c / B_c)] * B_c
        + [(None, None)]
        + [(0.0, None)] * S
    )
    res = linprog(
        c_obj,
        A_ub=np.array(A_ub, dtype=np.float64),
        b_ub=np.array(b_ub, dtype=np.float64),
        bounds=bounds,
        method="highs",
    )

    c_bands = []
    d_bands = []
    if res.success:
        q_d_opt = np.maximum(0.0, res.x[:B_d])
        q_c_opt = np.maximum(0.0, res.x[B_d : B_d + B_c])
        band_id = 1
        for b in range(B_c):
            if q_c_opt[b] > 1e-4:
                c_bands.append(BDUBand(band_id, float(q_c_opt[b]), float(p_c_grid[b])))
                band_id += 1
        band_id = 1
        for b in range(B_d):
            if q_d_opt[b] > 1e-4:
                d_bands.append(BDUBand(band_id, float(q_d_opt[b]), float(p_d_grid[b])))
                band_id += 1

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid
