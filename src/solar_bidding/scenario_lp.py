"""Single-Period Scenario Mean-CVaR Linear Program for Battery Bidding.

Implementation of scenario-based linear programming formulations for price-taker
energy storage bidding under price uncertainty, inspired by:
Vincent Yinjun-Wang and Madeleine Udell (2026),
"Battery Bidding under Price Uncertainty in Wholesale Electricity Markets",
arXiv:2606.14050.

Methodology:
- Single-period surrogate formulation in rolling dispatch with trailing historical scenarios.
- Candidate generation price bands {p_{d,b}} and consumption price bands {p_{c,b}}.
- Scenarios {pi^{(s)}} drawn causally from trailing historical price distribution.
- Decision variables: offered capacities q_{d,b} >= 0 and q_{c,b} >= 0.
- Price-contingent reserve ladder: one deterministic inventory row per threshold.
- Cleared volumes per scenario are linear in q:
    x^{(s)} = sum_{b: p_{d,b} <= pi^{(s)}} q_{d,b}
    y^{(s)} = sum_{b: p_{c,b} >= pi^{(s)}} q_{c,b}
- Scenario net revenue:
    Rev^{(s)} = (pi^{(s)} - c_wear) * x^{(s)} * DT - (pi^{(s)} + c_wear) * y^{(s)} * DT
                + ContinuationValue^{(s)}
- Objective: Maximize Mean - beta_cvar * CVaR_{alpha}(Loss)
  Reformulated via Rockafellar-Uryasev (2000) into an exact linear program (LP)
  solved via HiGHS.

Architectural Modes Supported:
1. Capacity-Constrained Bid Diversification (Factorial Engine):
   - Capacity modes: "global" (sum q <= P_avail) vs "per_band" (q_b <= P_avail / B)
   - Valuation modes: "constant" (pure lambda=const across all bands),
                     "calibrated_soc" (lambda(E) = 35 + 85*(1 - E/E_max)^2),
                     "critic" (neural ConcaveValueCritic lambda_phi(x_context, E_b)).
2. Exact Piecewise-Linear Continuation Hypograph LP:
   - Direct epigraph/hypograph cutting planes: z_s <= a_k * E'_s + b_k
     where E'_s = E_t + (y^{(s)} * eta_c - x^{(s)} / eta_d) * DT is the post-dispatch energy.
"""
from typing import Optional, Sequence
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from solar_bidding.model import Battery, DT
from solar_bidding.bdu_bidding import BDUBid, BDUBand, MARKET_CAP_2025_AUD


# Standard candidate price grids ensuring cross-direction convexity (max P_c < min P_d)
DEFAULT_P_C_GRID = np.array([-450.0, -25.0, 15.0, 45.0], dtype=np.float64)
DEFAULT_P_D_GRID = np.array([85.0, 150.0, 350.0, 1500.0, 15000.0], dtype=np.float64)


def extract_trailing_scenarios(
    frame: pd.DataFrame,
    t: int,
    num_scenarios: int = 48,
    include_tail_anchors: bool = True,
) -> np.ndarray:
    """Extract causal price scenarios from trailing history with optional tail anchors.
    
    Parameters:
    - frame: Market historical DataFrame containing 'RRP'
    - t: Current interval index (strictly trailing data up to t - 1)
    - num_scenarios: Number of historical scenarios to subsample
    - include_tail_anchors: Whether to append synthetic tail anchors to represent rare extremes
    """
    hist_len = min(t, 288)  # trailing 24 hours
    if hist_len >= 12:
        trailing = frame.RRP.iloc[max(0, t - hist_len) : t].to_numpy(dtype=np.float64)
        if len(trailing) > num_scenarios:
            indices = np.linspace(0, len(trailing) - 1, num_scenarios, dtype=int)
            scenarios = trailing[indices]
        else:
            scenarios = trailing
        if include_tail_anchors:
            tail_anchors = np.array([-1000.0, 500.0, 2000.0, 6000.0], dtype=np.float64)
            scenarios = np.concatenate([scenarios, tail_anchors])
    else:
        if include_tail_anchors:
            scenarios = np.array([-1000.0, -50.0, 0.0, 30.0, 80.0, 200.0, 600.0, 2000.0, 6000.0], dtype=np.float64)
        else:
            scenarios = np.array([-50.0, 0.0, 30.0, 50.0, 100.0, 300.0, 1000.0, 5000.0], dtype=np.float64)
    return scenarios.astype(np.float64)


def solve_factorial_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
    capacity_mode: str = "per_band",       # "global" (un-sliced) or "per_band" (capacity-constrained)
    valuation_mode: str = "constant",      # "constant", "calibrated_soc", or "critic"
    terminal_val_aud_mwh: float = 60.0,    # for valuation_mode="constant"
    critic = None,                         # for valuation_mode="critic"
    device = None,                         # for valuation_mode="critic"
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
    include_tail_anchors: bool = True,
    p_c_grid: Optional[np.ndarray] = None,
    p_d_grid: Optional[np.ndarray] = None,
) -> BDUBid:
    """Unified Factorial Scenario Mean-CVaR LP Engine for Battery Bidding.
    
    Guarantees strict experimental control by holding scenarios, candidate price grids,
    and CVaR parameters identical across all capacity and valuation configurations.
    """
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)

    if avail_c <= 1e-4 and avail_d <= 1e-4:
        return BDUBid(consumption_bands=[], generation_bands=[])

    # 1. Scenarios
    scenarios = extract_trailing_scenarios(
        frame=frame,
        t=t,
        num_scenarios=num_scenarios,
        include_tail_anchors=include_tail_anchors,
    )
    S = len(scenarios)

    # 2. Candidate Price Grids (strictly monotonic, max P_c < min P_d)
    if p_c_grid is None:
        p_c_grid = DEFAULT_P_C_GRID.copy()
    else:
        p_c_grid = np.array(p_c_grid, dtype=np.float64)

    if p_d_grid is None:
        p_d_grid = DEFAULT_P_D_GRID.copy()
        p_d_grid[-1] = min(market_cap_aud, p_d_grid[-1])
    else:
        p_d_grid = np.array(p_d_grid, dtype=np.float64)

    B_c = len(p_c_grid)
    B_d = len(p_d_grid)

    # 3. Inventory Valuation Hurdles across Bands
    c_wear = battery.degradation_aud_mwh
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge

    lam_slice_d = np.zeros(B_d, dtype=np.float64)
    lam_slice_c = np.zeros(B_c, dtype=np.float64)

    if valuation_mode == "constant":
        # Pure constant marginal inventory valuation across ALL bands. No artificial escalation.
        lam_slice_d[:] = float(terminal_val_aud_mwh)
        lam_slice_c[:] = float(terminal_val_aud_mwh)

    elif valuation_mode == "calibrated_soc":
        # Calibrated SOC curve matching empirical scale of learned critic:
        # lambda(E) = 35.0 + 85.0 * (1 - E / E_max)^2
        e_slices_d = np.linspace(max(0.0, energy - 0.8 * energy), energy, B_d)[::-1].copy()
        soc_slices_d = np.clip(e_slices_d / battery.capacity_mwh, 0.0, 1.0)
        lam_slice_d = 35.0 + 85.0 * (1.0 - soc_slices_d) ** 2
        # Charging marginal valuation: higher incentive to soak when battery is empty
        soc_now = np.clip(energy / battery.capacity_mwh, 0.0, 1.0)
        lam_c_base = 35.0 + 85.0 * (1.0 - soc_now) ** 2
        lam_slice_c = np.linspace(lam_c_base * 0.5, lam_c_base, B_c)

    elif valuation_mode == "critic":
        if critic is None:
            raise ValueError("critic must be provided when valuation_mode='critic'")
        import torch
        from solar_bidding.dab_net import extract_causal_features

        feat = extract_causal_features(frame, t)
        ctx_t = torch.tensor(feat[1:], dtype=torch.float32, device=device).unsqueeze(0)
        e_slices_d = np.linspace(max(0.0, energy - 0.8 * energy), energy, B_d)[::-1].copy()

        with torch.no_grad():
            ctx_rep = ctx_t.repeat(B_d, 1)
            e_t = torch.tensor(e_slices_d, dtype=torch.float32, device=device).unsqueeze(-1)
            _, lam_d = critic(ctx_rep, e_t)
            lam_slice_d = lam_d.squeeze(-1).cpu().numpy().astype(np.float64)

        lam_c_base = float(lam_slice_d[0])
        lam_slice_c = np.linspace(lam_c_base * 0.5, lam_c_base, B_c)

    else:
        raise ValueError(f"Unknown valuation_mode: {valuation_mode}")

    # 4. Scenario Revenue Matrix Coefficients
    C_d = np.zeros((S, B_d), dtype=np.float64)
    C_c = np.zeros((S, B_c), dtype=np.float64)

    for s in range(S):
        pi = scenarios[s]
        for b in range(B_d):
            if pi >= p_d_grid[b]:
                C_d[s, b] = (pi - c_wear - lam_slice_d[b] / eta_d) * DT
        for b in range(B_c):
            if pi <= p_c_grid[b]:
                C_c[s, b] = (-pi - c_wear + lam_slice_c[b] * eta_c) * DT

    # 5. Formulate standard LP: min c_obj^T z
    # Variables z: [q_d (B_d), q_c (B_c), zeta (1), u_1 ... u_S (S)]
    n_vars = B_d + B_c + 1 + S
    c_obj = np.zeros(n_vars, dtype=np.float64)

    # Expected revenue contribution: -1/S sum_s Rev^(s)
    c_obj[:B_d] = -np.mean(C_d, axis=0)
    c_obj[B_d : B_d + B_c] = -np.mean(C_c, axis=0)

    # Rockafellar-Uryasev (2000) CVaR tail loss contribution:
    c_obj[B_d + B_c] = beta_cvar
    c_obj[B_d + B_c + 1 :] = beta_cvar / (alpha_quantile * S)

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

    # Constraint 2: Global capacity limits sum q_d <= avail_d, sum q_c <= avail_c
    row_d = np.zeros(n_vars, dtype=np.float64)
    row_d[:B_d] = 1.0
    A_ub.append(row_d)
    b_ub.append(avail_d)

    row_c = np.zeros(n_vars, dtype=np.float64)
    row_c[B_d : B_d + B_c] = 1.0
    A_ub.append(row_c)
    b_ub.append(avail_c)

    # Variable bounds: Capacity Mode determines global vs per-band limits
    if capacity_mode == "global":
        # Un-sliced: individual variables bounded only by global capacity
        bounds = (
            [(0.0, avail_d)] * B_d +
            [(0.0, avail_c)] * B_c +
            [(None, None)] +          # zeta (unbounded real)
            [(0.0, None)] * S         # u_s >= 0
        )
    elif capacity_mode == "per_band":
        # Capacity-Constrained Bid Diversification: each band bounded by slice capacity
        bounds = (
            [(0.0, avail_d / B_d)] * B_d +
            [(0.0, avail_c / B_c)] * B_c +
            [(None, None)] +          # zeta (unbounded real)
            [(0.0, None)] * S         # u_s >= 0
        )
    else:
        raise ValueError(f"Unknown capacity_mode: {capacity_mode}")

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
    else:
        # Fallback to conservative threshold if solver encounters numerical issue
        if avail_d > 1e-4:
            d_bands.append(BDUBand(1, avail_d, 300.0))
        if avail_c > 1e-4:
            c_bands.append(BDUBand(1, avail_c, 30.0))

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def _normalize_reserve_ladder(
    reserve_ladder: Optional[Sequence[tuple[float, float]]],
    reserve_mwh: float,
    reserve_price_threshold: float,
) -> list[tuple[float, float]]:
    """Validate and normalize a price-conditioned reserve ladder.

    Thresholds must be strictly increasing and protected reserves must be
    nonincreasing.  A scalar ``reserve_mwh`` is converted to a one-row ladder.
    """
    if reserve_ladder is None:
        if reserve_mwh <= 0.0:
            return []
        return [(float(reserve_price_threshold), float(reserve_mwh))]

    ladder = sorted(
        [(float(threshold), float(reserve)) for threshold, reserve in reserve_ladder],
        key=lambda item: item[0],
    )
    if not ladder:
        return []
    if any(threshold <= 0.0 for threshold, _ in ladder):
        raise ValueError("reserve thresholds must be positive")
    if len({threshold for threshold, _ in ladder}) != len(ladder):
        raise ValueError("reserve thresholds must be unique")
    for index in range(1, len(ladder)):
        if ladder[index][0] <= ladder[index - 1][0]:
            raise ValueError("reserve thresholds must be strictly increasing")
        if ladder[index][1] > ladder[index - 1][1] + 1e-9:
            raise ValueError("protected reserves must be nonincreasing")
    if any(reserve < 0.0 for _, reserve in ladder):
        raise ValueError("protected reserves must be nonnegative")
    return ladder


def solve_hypograph_continuation_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
    critic = None,
    device = None,
    slopes: Optional[np.ndarray] = None,
    intercepts: Optional[np.ndarray] = None,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
    include_tail_anchors: bool = True,
    p_c_grid: Optional[np.ndarray] = None,
    p_d_grid: Optional[np.ndarray] = None,
    enforce_slice_limits: bool = False,
    reserve_mwh: float = 0.0,
    reserve_price_threshold: float = 5000.0,
    reserve_ladder: Optional[Sequence[tuple[float, float]]] = None,
    absolute_cap_mwh: Optional[float] = None,
    absolute_cap_threshold: float = 5000.0,
    diagnostics_sink: Optional[list] = None,
) -> BDUBid:
    """Exact Piecewise-Linear Concave Continuation Hypograph Scenario LP.
    
    Implements a mathematically rigorous hypograph reformulation of concave continuation value:
        V(E) = min_{k=1}^K (a_k * E + b_k)
    For each scenario s with clearing price pi^{(s)}:
        E'_s = E_t + (y^{(s)} * eta_c - x^{(s)} / eta_d) * DT
        z_s <= a_k * E'_s + b_k   forall k in {1, ..., K}
    
    When critic is provided, tangent cuts (a_k, b_k) are dynamically derived from the
    learned ConcaveValueCritic supporting hyperplanes at knot points across [0, E_max],
    dynamically scaled to the battery's energy capacity E_cap.
    """
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)

    if avail_c <= 1e-4 and avail_d <= 1e-4:
        return BDUBid(consumption_bands=[], generation_bands=[])

    # 1. Scenarios
    scenarios = extract_trailing_scenarios(
        frame=frame,
        t=t,
        num_scenarios=num_scenarios,
        include_tail_anchors=include_tail_anchors,
    )
    S = len(scenarios)

    # 2. Candidate Price Grids
    if p_c_grid is None:
        p_c_grid = DEFAULT_P_C_GRID.copy()
    else:
        p_c_grid = np.array(p_c_grid, dtype=np.float64)

    if p_d_grid is None:
        p_d_grid = DEFAULT_P_D_GRID.copy()
        p_d_grid[-1] = min(market_cap_aud, p_d_grid[-1])
    else:
        p_d_grid = np.array(p_d_grid, dtype=np.float64)

    B_c = len(p_c_grid)
    B_d = len(p_d_grid)

    c_wear = battery.degradation_aud_mwh
    eta_c = battery.eta_charge
    eta_d = battery.eta_discharge

    # 3. Derive Supporting Hyperplanes (Tangent Cuts) for Continuation Hypograph
    if critic is not None:
        import torch
        from solar_bidding.dab_net import extract_causal_features

        feat = extract_causal_features(frame, t)
        ctx_t = torch.tensor(feat[1:], dtype=torch.float32, device=device).unsqueeze(0)

        # 5 knot points spanning the battery capacity proportionally [0.05, 0.25, 0.50, 0.75, 0.95]
        knots_fractions = [0.05, 0.25, 0.50, 0.75, 0.95]
        E_knots = torch.tensor(
            [f * battery.capacity_mwh for f in knots_fractions],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(-1)
        K = len(E_knots)
        ctx_rep = ctx_t.repeat(K, 1)

        with torch.no_grad():
            V_knots, lam_knots = critic(ctx_rep, E_knots)
            V_knots = V_knots.squeeze(-1).cpu().numpy().astype(np.float64)
            lam_knots = lam_knots.squeeze(-1).cpu().numpy().astype(np.float64)
            e_np = E_knots.squeeze(-1).cpu().numpy().astype(np.float64)

        # Supporting hyperplanes: V(E) <= lam_k * E + (V_k - lam_k * E_k)
        a_k = lam_knots
        b_k = V_knots - a_k * e_np
    elif slopes is not None and intercepts is not None:
        a_k = np.array(slopes, dtype=np.float64)
        b_k = np.array(intercepts, dtype=np.float64)
        K = len(a_k)
    else:
        # Default concave piecewise-linear approximation (3 segments) scaled to capacity
        a_k = np.array([250.0, 85.0, 35.0], dtype=np.float64)
        e_break1 = 0.25 * battery.capacity_mwh
        e_break2 = 0.60 * battery.capacity_mwh
        b_1 = 0.0
        b_2 = b_1 + (a_k[0] - a_k[1]) * e_break1
        b_3 = b_2 + (a_k[1] - a_k[2]) * e_break2
        b_k = np.array([b_1, b_2, b_3], dtype=np.float64)
        K = len(a_k)

    # 4. Immediate Cash Flow Matrices
    cash_d = np.zeros((S, B_d), dtype=np.float64)
    cash_c = np.zeros((S, B_c), dtype=np.float64)

    for s in range(S):
        pi = scenarios[s]
        for b in range(B_d):
            if pi >= p_d_grid[b]:
                cash_d[s, b] = (pi - c_wear) * DT
        for b in range(B_c):
            if pi <= p_c_grid[b]:
                cash_c[s, b] = (-pi - c_wear) * DT

    # 5. LP Formulation
    # Decision variables: [q_d (B_d), q_c (B_c), z_1 ... z_S (S), zeta (1), u_1 ... u_S (S)]
    n_vars = B_d + B_c + S + 1 + S
    c_obj = np.zeros(n_vars, dtype=np.float64)

    # Objective: Maximize E[Cash + z] - beta * CVaR(Loss)
    # <==> Minimize -1/S sum_s Cash^(s) - 1/S sum_s z_s + beta * zeta + beta/(alpha S) sum_s u_s
    c_obj[:B_d] = -np.mean(cash_d, axis=0)
    c_obj[B_d : B_d + B_c] = -np.mean(cash_c, axis=0)
    c_obj[B_d + B_c : B_d + B_c + S] = -1.0 / S
    c_obj[B_d + B_c + S] = beta_cvar
    c_obj[B_d + B_c + S + 1 :] = beta_cvar / (alpha_quantile * S)

    A_ub = []
    b_ub = []

    # Constraint 1: Exact Hypograph Cutting Planes
    # z_s <= a_k * E'_s + b_k
    # where E'_s = energy - (d^{(s)} / eta_d) * DT + (c^{(s)} * eta_c) * DT
    # <==> z_s + a_k * (DT / eta_d) * d^{(s)} - a_k * (eta_c * DT) * c^{(s)} <= a_k * energy + b_k
    for s in range(S):
        pi = scenarios[s]
        d_mask = (pi >= p_d_grid).astype(np.float64)
        c_mask = (pi <= p_c_grid).astype(np.float64)
        for k in range(K):
            row = np.zeros(n_vars, dtype=np.float64)
            row[:B_d] = a_k[k] * (DT / eta_d) * d_mask
            row[B_d : B_d + B_c] = -a_k[k] * (eta_c * DT) * c_mask
            row[B_d + B_c + s] = 1.0  # +z_s
            A_ub.append(row)
            b_ub.append(float(a_k[k] * energy + b_k[k]))

    # Constraint 2: CVaR tail loss slack
    # u_s >= -Rev^(s) - zeta  <==>  -Cash^(s) - z_s - zeta - u_s <= 0
    for s in range(S):
        row = np.zeros(n_vars, dtype=np.float64)
        row[:B_d] = -cash_d[s]
        row[B_d : B_d + B_c] = -cash_c[s]
        row[B_d + B_c + s] = -1.0        # -z_s
        row[B_d + B_c + S] = -1.0        # -zeta
        row[B_d + B_c + S + 1 + s] = -1.0 # -u_s
        A_ub.append(row)
        b_ub.append(0.0)

    # Constraint 3: Scenario energy feasibility and optional reserve ladder.
    # For each threshold tau_k, all bands priced below tau_k together cannot
    # consume below R_k.  This is deterministic over every clearing outcome.
    ladder = _normalize_reserve_ladder(
        reserve_ladder, reserve_mwh, reserve_price_threshold
    )
    if ladder:
        for s in range(S):
            pi = scenarios[s]
            d_mask = (pi >= p_d_grid).astype(np.float64)
            c_mask = (pi <= p_c_grid).astype(np.float64)
            # total post-dispatch energy must be non-negative
            row = np.zeros(n_vars, dtype=np.float64)
            row[:B_d] = (DT / eta_d) * d_mask
            row[B_d : B_d + B_c] = -(eta_c * DT) * c_mask
            A_ub.append(row)
            b_ub.append(float(energy))
        for threshold, reserve in ladder:
            if reserve <= 0.0:
                continue
            lower_mask_d = (p_d_grid < float(threshold)).astype(np.float64)
            row = np.zeros(n_vars, dtype=np.float64)
            row[:B_d] = (DT / eta_d) * lower_mask_d
            A_ub.append(row)
            b_ub.append(float(max(0.0, energy - reserve)))

    # Optional absolute cap on the bid quantity offered below a price
    # threshold.  This is the state-independent adaptive cap used by V35 E5:
    # it does not co-move with stored energy, unlike the fixed reserve ladder.
    if absolute_cap_mwh is not None and float(absolute_cap_mwh) > 0.0:
        lower_mask = (p_d_grid < float(absolute_cap_threshold)).astype(np.float64)
        row_cap = np.zeros(n_vars, dtype=np.float64)
        row_cap[:B_d] = (DT / eta_d) * lower_mask
        A_ub.append(row_cap)
        b_ub.append(float(absolute_cap_mwh))

    # Constraint 4: Physical Power Limits
    row_d = np.zeros(n_vars, dtype=np.float64)
    row_d[:B_d] = 1.0
    A_ub.append(row_d)
    b_ub.append(avail_d)

    row_c = np.zeros(n_vars, dtype=np.float64)
    row_c[B_d : B_d + B_c] = 1.0
    A_ub.append(row_c)
    b_ub.append(avail_c)

    # Row bookkeeping for optional dual diagnostics.  The row order is:
    # hypograph cuts, CVaR slack rows, scenario energy rows (only when a
    # ladder is present), reserve rows, then the two power rows.
    n_hypograph_rows = S * K
    n_cvar_rows = S
    n_energy_rows = S if ladder else 0
    reserve_start = n_hypograph_rows + n_cvar_rows + n_energy_rows
    reserve_row_specs = []
    if ladder:
        offset = 0
        for threshold, reserve in ladder:
            if reserve <= 0.0:
                continue
            reserve_row_specs.append(
                dict(
                    threshold=float(threshold),
                    reserve_mwh=float(reserve),
                    row=reserve_start + offset,
                    b_ub=float(max(0.0, energy - reserve)),
                )
            )
            offset += 1

    if enforce_slice_limits:
        bounds = (
            [(0.0, avail_d / float(B_d))] * B_d +
            [(0.0, avail_c / float(B_c))] * B_c +
            [(None, None)] * S +      # z_s unbounded
            [(None, None)] +          # zeta unbounded
            [(0.0, None)] * S         # u_s >= 0
        )
    else:
        bounds = (
            [(0.0, avail_d)] * B_d +
            [(0.0, avail_c)] * B_c +
            [(None, None)] * S +      # z_s unbounded
            [(None, None)] +          # zeta unbounded
            [(0.0, None)] * S         # u_s >= 0
        )

    A_ub_array = np.array(A_ub, dtype=np.float64)
    b_ub_array = np.array(b_ub, dtype=np.float64)
    res = linprog(
        c_obj,
        A_ub=A_ub_array,
        b_ub=b_ub_array,
        bounds=bounds,
        method="highs",
    )

    if diagnostics_sink is not None:
        diagnostics = dict(
            success=bool(res.success),
            status=int(res.status),
            message=str(res.message),
            n_vars=int(n_vars),
            n_rows=int(len(A_ub)),
            ladder=[[float(t), float(r)] for t, r in ladder],
            reserve_rows=reserve_row_specs,
            reserve_duals=[],
            marginals_available=bool(
                res.success and getattr(res, "ineqlin", None) is not None
            ),
        )
        if res.success:
            diagnostics["lp_cost_aud"] = float(res.fun)
            diagnostics["lp_profit_aud"] = float(-res.fun)
            diagnostics["scenario_values_aud"] = [
                float(
                    np.dot(cash_d[s], res.x[:B_d])
                    + np.dot(cash_c[s], res.x[B_d : B_d + B_c])
                    + res.x[B_d + B_c + s]
                )
                for s in range(S)
            ]
            if getattr(res, "ineqlin", None) is not None:
                marginals = np.asarray(res.ineqlin.marginals, dtype=np.float64)
                for spec in reserve_row_specs:
                    row = int(spec["row"])
                    marginal = float(marginals[row])
                    slack = float(
                        b_ub_array[row] - float(np.dot(A_ub_array[row], res.x))
                    )
                    shadow_price = float(max(0.0, -marginal))
                    diagnostics["reserve_duals"].append(
                        dict(
                            **spec,
                            marginal_cost_aud_mwh=marginal,
                            shadow_price_aud_mwh=shadow_price,
                            slack_mwh=slack,
                            tight=bool(slack <= 1e-6),
                            binding=bool(slack <= 1e-6 and shadow_price > 1e-9),
                        )
                    )
        diagnostics_sink.append(diagnostics)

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
    else:
        if avail_d > 1e-4:
            d_bands.append(BDUBand(1, avail_d, 300.0))
        if avail_c > 1e-4:
            c_bands.append(BDUBand(1, avail_c, 30.0))

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


# ==============================================================================
# Controlled 4-Tier Wrappers for Benchmarking and Backward Compatibility
# ==============================================================================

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
    """Tier 1: Standard Wang & Udell 2026 Scenario LP Surrogate (Un-sliced).
    
    Global capacity bounds (sum q_d <= avail_d) with linear continuation valuation (lambda=const).
    """
    return solve_factorial_scenario_lp_bid(
        frame=frame,
        t=t,
        energy=energy,
        battery=battery,
        market_cap_aud=market_cap_aud,
        capacity_mode="global",
        valuation_mode="constant",
        terminal_val_aud_mwh=terminal_val_aud_mwh,
        beta_cvar=beta_cvar,
        alpha_quantile=alpha_quantile,
        num_scenarios=num_scenarios,
        include_tail_anchors=True,
    )


def build_sliced_linear_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
    terminal_val_aud_mwh: float = 60.0,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
) -> BDUBid:
    """Tier 2: Sliced Linear Scenario LP (Capacity-Constrained Diversification).
    
    Holds scenarios, candidate grids, and valuation (lambda=const) identical to Tier 1,
    but imposes per-band capacity constraints (q_b <= avail / B).
    Isolates the pure effect of capacity-constrained bid diversification.
    """
    return solve_factorial_scenario_lp_bid(
        frame=frame,
        t=t,
        energy=energy,
        battery=battery,
        market_cap_aud=market_cap_aud,
        capacity_mode="per_band",
        valuation_mode="constant",
        terminal_val_aud_mwh=terminal_val_aud_mwh,
        beta_cvar=beta_cvar,
        alpha_quantile=alpha_quantile,
        num_scenarios=num_scenarios,
        include_tail_anchors=True,
    )


def build_calibrated_heuristic_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
) -> BDUBid:
    """Tier 3: Sliced Calibrated Heuristic SOC LP.
    
    Holds scenarios, grids, and per-band capacity constraints identical to Tier 2,
    but evaluates a calibrated state-of-charge hurdle:
        lambda(E) = 35.0 + 85.0 * (1 - E / E_max)^2
    Isolates the effect of state-of-charge scarcity reservation.
    """
    return solve_factorial_scenario_lp_bid(
        frame=frame,
        t=t,
        energy=energy,
        battery=battery,
        market_cap_aud=market_cap_aud,
        capacity_mode="per_band",
        valuation_mode="calibrated_soc",
        beta_cvar=beta_cvar,
        alpha_quantile=alpha_quantile,
        num_scenarios=num_scenarios,
        include_tail_anchors=True,
    )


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
    """Tier 4: Sliced Critic-Grounded Scenario LP (Hybrid RL + OR).
    
    Holds scenarios, grids, and per-band capacity constraints identical to Tiers 2 & 3,
    evaluating the learned neural ConcaveValueCritic lambda_phi(x_context, E_b).
    Isolates the value of contextual conditioning on exogenous solar, load, and price forecasts.
    """
    return solve_factorial_scenario_lp_bid(
        frame=frame,
        t=t,
        energy=energy,
        battery=battery,
        market_cap_aud=market_cap_aud,
        capacity_mode="per_band",
        valuation_mode="critic",
        critic=critic,
        device=device,
        beta_cvar=beta_cvar,
        alpha_quantile=alpha_quantile,
        num_scenarios=num_scenarios,
        include_tail_anchors=True,
    )


def build_heuristic_scenario_lp_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    num_scenarios: int = 48,
) -> BDUBid:
    """Convenience alias for Tier 3 Calibrated Heuristic SOC LP."""
    return build_calibrated_heuristic_scenario_lp_bid(
        frame=frame,
        t=t,
        energy=energy,
        battery=battery,
        market_cap_aud=market_cap_aud,
        beta_cvar=beta_cvar,
        alpha_quantile=alpha_quantile,
        num_scenarios=num_scenarios,
    )
