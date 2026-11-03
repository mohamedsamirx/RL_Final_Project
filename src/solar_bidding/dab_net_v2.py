"""DAB-Net V2: Neuro-Symbolic Intertemporal BDU Bidding with Concave Continuation Value.

Implements DAB-Net V2 for battery storage bidding in wholesale electricity markets (AEMO NEM):
1. Concave Value Critic (ConcaveValueCritic):
   - Closed-form concave continuation value V_phi(x, E) and exact marginal shadow price lambda(x, E) = dV/dE.
   - Mathematically guarantees diminishing marginal returns to stored energy (d^2V/dE^2 <= 0).
2. Neuro-Symbolic Actor (DABNetV2):
   - Feasible volume allocation via dynamic softmax simplex: sum(Q^c) <= P_avail^c, sum(Q^d) <= P_avail^d.
   - Economic arbitrage condition: grounds buy threshold below eta_c * lambda - C_wear
     and sell hurdle above (1/eta_d) * lambda + C_wear.
   - Strictly satisfies AEMO EMMS cross-direction convexity (max(P^c) <= min(P^d)).
   - Exact export to certified AEMO BDUBid dataclasses with 0 physical infeasibilities.
3. Differentiable temperature-relaxed clearing for end-to-end gradient learning.
"""
from typing import Tuple, List, Optional, Union, Callable
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from solar_bidding.model import Battery, DT
from solar_bidding.bdu_bidding import (
    BDUBand,
    BDUBid,
    MARKET_FLOOR_AUD,
    MARKET_CAP_2025_AUD,
    MARKET_CAP_2026_AUD,
)
from solar_bidding.dab_net import (
    extract_causal_features,
    get_market_cap_for_timestamp,
    PRICE_NORM,
    SOLAR_NORM,
)


class ConcaveValueCritic(nn.Module):
    """Input-Concave Continuation Value Network for Storage Valuation.
    
    Closed-form formulation:
    V(x, E) = V_base(x) + lambda_0(x) * E + sum_{k=1}^K [w_k(x) / beta_k(x) * (1 - exp(-beta_k(x) * E))]
    
    Marginal shadow price (opportunity cost of energy):
    lambda(x, E) = dV/dE = lambda_0(x) + sum_{k=1}^K [w_k(x) * exp(-beta_k(x) * E)]
    
    Guarantees:
    1. dV/dE >= 0 (Energy always has non-negative continuation value).
    2. d^2V/dE^2 <= 0 (Strictly concave: marginal value diminishes as SOC increases).
    """

    def __init__(self, obs_dim: int = 10, hidden_dim: int = 128, K: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.K = K

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )

        self.v_base_head = nn.Linear(hidden_dim, 1)
        self.lambda0_head = nn.Linear(hidden_dim, 1)
        self.w_head = nn.Linear(hidden_dim, K)
        self.beta_head = nn.Linear(hidden_dim, K)

    def forward(self, obs: torch.Tensor, energy_mwh: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute continuation value V(x, E) and shadow price lambda(x, E)."""
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        energy_mwh = energy_mwh.view(-1, 1)

        h = self.backbone(obs)
        v_base = self.v_base_head(h) * 100.0

        # Baseline long-run marginal price floor (AUD/MWh, e.g. $25 to $120)
        lambda0 = F.softplus(self.lambda0_head(h)) * 30.0 + 25.0
        # Scarcity increments (AUD/MWh, e.g. up to $200 AUD when empty)
        w = F.softplus(self.w_head(h)) * 50.0
        # Saturation decay rates per MWh (e.g. 0.05 to 0.40)
        beta = F.softplus(self.beta_head(h)) * 0.15 + 0.05

        exp_decay = torch.exp(-beta * energy_mwh)  # [B, K]
        integrated = (w / beta) * (1.0 - exp_decay) # [B, K]

        # Value in AUD
        v = v_base + lambda0 * energy_mwh + torch.sum(integrated, dim=-1, keepdim=True)
        # Shadow price in AUD/MWh
        lambda_val = lambda0 + torch.sum(w * exp_decay, dim=-1, keepdim=True)

        return v, lambda_val


class DABNetV2(nn.Module):
    """Differentiable Adaptive BDU Network V2 with Dynamic Marginal Value Grounding."""

    def __init__(
        self,
        obs_dim: int = 10,
        hidden_dim: int = 128,
        num_bands: int = 10,
        market_floor_aud: float = MARKET_FLOOR_AUD,
        market_cap_aud: float = MARKET_CAP_2025_AUD,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.context_dim = obs_dim - 1 if obs_dim > 1 else obs_dim  # Exogenous context excluding SoC
        self.hidden_dim = hidden_dim
        self.num_bands = num_bands
        self.market_floor_aud = market_floor_aud
        self.market_cap_aud = market_cap_aud

        # Intertemporal Value Critic receives strictly exogenous context (obs[:, 1:])
        # This guarantees dV/dE == lambda_phi identically without confounding chain-rule derivatives
        self.critic = ConcaveValueCritic(obs_dim=self.context_dim, hidden_dim=hidden_dim, K=4)

        # Actor Backbone (receives full state: SoC + context + shadow price lambda)
        self.in_proj = nn.Linear(obs_dim + 1, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Head 1: Volume Allocation (Softmax Simplex)
        self.c_vol_head = nn.Linear(hidden_dim, num_bands)
        self.d_vol_head = nn.Linear(hidden_dim, num_bands)
        self.mode_gate = nn.Linear(hidden_dim, 1)

        # Head 2: Dynamic Hurdle & Margin Offsets
        # spread_markup >= 0, charge_discount >= 0, c_span_mult >= 0
        self.spread_head = nn.Linear(hidden_dim, 3)

        # Head 3: Price Increment Distributions (num_bands - 1 increments)
        self.c_inc_head = nn.Linear(hidden_dim, num_bands - 1)
        self.d_inc_head = nn.Linear(hidden_dim, num_bands - 1)

    def forward(
        self,
        obs: torch.Tensor,
        current_energy_mwh: torch.Tensor,
        battery_power_mw: float = 10.0,
        battery_capacity_mwh: float = 20.0,
        eta_charge: float = 0.95,
        eta_discharge: float = 0.95,
        degradation_aud_mwh: float = 1.0,
        dt_hours: float = DT,
        market_cap_aud: Optional[float] = None,
        tail_preserving: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass generating compliant 10+10 band AEMO BDU curves grounded by marginal value.

        Returns:
            Q_c: [B, 10] Consumption band quantities (MW)
            P_c: [B, 10] Consumption band prices (AUD/MWh, strictly monotonic)
            Q_d: [B, 10] Generation band quantities (MW)
            P_d: [B, 10] Generation band prices (AUD/MWh, strictly monotonic, >= max(P_c))
            V:   [B, 1]  Continuation value estimate (AUD)
            lambda_val: [B, 1] Marginal shadow price (AUD/MWh)
        """
        cap = market_cap_aud if market_cap_aud is not None else self.market_cap_aud
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        current_energy_mwh = current_energy_mwh.view(-1, 1)

        # 1. Critic evaluation: get continuation value and marginal opportunity cost lambda
        # Strip obs[:, 0] (SoC) so dV/dE == lambda_val strictly by chain rule
        context_obs = obs[:, 1:] if obs.shape[-1] == self.obs_dim else obs
        V, lambda_val = self.critic(context_obs, current_energy_mwh)
        lambda_norm = lambda_val / PRICE_NORM

        # 2. Actor Feature Backbone
        actor_in = torch.cat([obs, lambda_norm], dim=-1)
        h0 = F.silu(self.in_proj(actor_in))
        h1 = F.silu(self.fc1(self.norm1(h0))) + h0
        h2 = F.silu(self.fc2(self.norm2(h1))) + h1

        # 3. Dynamic Physical Headroom
        avail_c = torch.clamp(
            (battery_capacity_mwh - current_energy_mwh) / (eta_charge * dt_hours),
            0.0,
            battery_power_mw,
        )
        avail_d = torch.clamp(
            (current_energy_mwh * eta_discharge) / dt_hours,
            0.0,
            battery_power_mw,
        )

        # 4. Feasible Tail-Preserving Simplex Volume Allocation Head
        # Active arbitrage volume is weighted by alpha / (1 - alpha); residual physical headroom
        # is parked in the extreme tail bands (e_1 at market floor, e_10 at scarcity ceiling)
        # to preserve 100% closed-loop contingency insurance without forfeiting tail optionality.
        if tail_preserving:
            alpha = torch.sigmoid(self.mode_gate(h2))  # [B, 1]
            c_weights = F.softmax(self.c_vol_head(h2), dim=-1)
            d_weights = F.softmax(self.d_vol_head(h2), dim=-1)

            e_first = torch.zeros_like(c_weights)
            e_first[:, 0] = 1.0
            e_last = torch.zeros_like(d_weights)
            e_last[:, -1] = 1.0

            w_c_full = alpha * c_weights + (1.0 - alpha) * e_first
            w_d_full = (1.0 - alpha) * d_weights + alpha * e_last
        else:
            w_c_full = F.softmax(self.c_vol_head(h2), dim=-1)
            w_d_full = F.softmax(self.d_vol_head(h2), dim=-1)

        Q_c = w_c_full * avail_c
        Q_d = w_d_full * avail_d

        # 5. Economic Arbitrage Grounding: Buy & Sell Boundaries
        # Base discharge hurdle: (1 / eta_d) * lambda + wear + spread_markup
        # Base charge ceiling: eta_c * lambda - wear - charge_discount
        offsets = F.softplus(self.spread_head(h2))  # [B, 3]
        spread_markup = offsets[:, 0:1] * 20.0
        charge_discount = offsets[:, 1:2] * 20.0
        c_span_mult = offsets[:, 2:3]

        p_sell_base = (lambda_val / eta_discharge) + degradation_aud_mwh + spread_markup
        p_buy_base = (lambda_val * eta_charge) - degradation_aud_mwh - charge_discount

        # Clamp base thresholds within market limits (p_sell_base strictly positive)
        p_sell_base = torch.clamp(p_sell_base, min=10.0, max=cap - 50.0)
        p_buy_base = torch.clamp(p_buy_base, min=self.market_floor_aud + 10.0)
        p_buy_base = torch.min(p_buy_base, p_sell_base - 1.0)

        # 6. Monotonic BDU Curve Construction via Geometric & Log-Spaced Fanning
        # Consumption prices: span from p_buy_base down by c_span, with Band 1 anchored at deep floor (-450 AUD/MWh)
        c_span_raw = torch.clamp(c_span_mult * 50.0 + 100.0, min=10.0)
        c_span = torch.minimum(c_span_raw, p_buy_base - self.market_floor_aud)
        c_inc_w = F.softmax(self.c_inc_head(h2), dim=-1)  # [B, num_bands - 1]
        cum_w_c = torch.cat([torch.zeros_like(c_inc_w[:, :1]), torch.cumsum(c_inc_w, dim=-1)], dim=-1)  # [B, num_bands], 0.0 to 1.0
        P_c_raw = p_buy_base - (1.0 - cum_w_c) * c_span
        p_c1_floor = torch.minimum(P_c_raw[:, 0:1], torch.full_like(P_c_raw[:, 0:1], -450.0))
        P_c = torch.cat([p_c1_floor, P_c_raw[:, 1:]], dim=-1)

        # Generation prices: geometric / log-spaced fanning from p_sell_base up to scarcity ceiling (3500 AUD/MWh)
        d_inc_w = F.softmax(self.d_inc_head(h2), dim=-1)  # [B, num_bands - 1]
        cum_w_d = torch.cat([torch.zeros_like(d_inc_w[:, :1]), torch.cumsum(d_inc_w, dim=-1)], dim=-1)  # [B, num_bands], 0.0 to 1.0
        scarcity_cap = min(cap, 3500.0)
        d_ratio = torch.clamp(scarcity_cap / p_sell_base, min=1.001)
        P_d = p_sell_base * torch.exp(cum_w_d * torch.log(d_ratio))

        # Final safety bounds clamping
        P_c = torch.clamp(P_c, self.market_floor_aud, cap)
        P_d = torch.clamp(P_d, self.market_floor_aud, cap)

        return Q_c, P_c, Q_d, P_d, V, lambda_val

    def forward_actor_only(
        self,
        obs: torch.Tensor,
        current_energy_mwh: torch.Tensor,
        lambda_val: torch.Tensor,
        battery_power_mw: float = 10.0,
        battery_capacity_mwh: float = 20.0,
        eta_charge: float = 0.95,
        eta_discharge: float = 0.95,
        degradation_aud_mwh: float = 1.0,
        dt_hours: float = DT,
        market_cap_aud: Optional[float] = None,
        tail_preserving: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Actor forward pass conditioned on an explicit or static hurdle lambda."""
        cap = market_cap_aud if market_cap_aud is not None else self.market_cap_aud
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        current_energy_mwh = current_energy_mwh.view(-1, 1)
        lambda_val = lambda_val.view(-1, 1)
        lambda_norm = lambda_val / PRICE_NORM

        actor_in = torch.cat([obs, lambda_norm], dim=-1)
        h0 = F.silu(self.in_proj(actor_in))
        h1 = F.silu(self.fc1(self.norm1(h0))) + h0
        h2 = F.silu(self.fc2(self.norm2(h1))) + h1

        avail_c = torch.clamp(
            (battery_capacity_mwh - current_energy_mwh) / (eta_charge * dt_hours),
            0.0,
            battery_power_mw,
        )
        avail_d = torch.clamp(
            (current_energy_mwh * eta_discharge) / dt_hours,
            0.0,
            battery_power_mw,
        )

        if tail_preserving:
            alpha = torch.sigmoid(self.mode_gate(h2))
            c_weights = F.softmax(self.c_vol_head(h2), dim=-1)
            d_weights = F.softmax(self.d_vol_head(h2), dim=-1)

            e_first = torch.zeros_like(c_weights)
            e_first[:, 0] = 1.0
            e_last = torch.zeros_like(d_weights)
            e_last[:, -1] = 1.0

            w_c_full = alpha * c_weights + (1.0 - alpha) * e_first
            w_d_full = (1.0 - alpha) * d_weights + alpha * e_last
        else:
            w_c_full = F.softmax(self.c_vol_head(h2), dim=-1)
            w_d_full = F.softmax(self.d_vol_head(h2), dim=-1)

        Q_c = w_c_full * avail_c
        Q_d = w_d_full * avail_d

        offsets = F.softplus(self.spread_head(h2))
        spread_markup = offsets[:, 0:1] * 20.0
        charge_discount = offsets[:, 1:2] * 20.0
        c_span_mult = offsets[:, 2:3]

        p_sell_base = (lambda_val / eta_discharge) + degradation_aud_mwh + spread_markup
        p_buy_base = (lambda_val * eta_charge) - degradation_aud_mwh - charge_discount

        p_sell_base = torch.clamp(p_sell_base, min=10.0, max=cap - 50.0)
        p_buy_base = torch.clamp(p_buy_base, min=self.market_floor_aud + 10.0)
        p_buy_base = torch.min(p_buy_base, p_sell_base - 1.0)

        c_span_raw = torch.clamp(c_span_mult * 50.0 + 100.0, min=10.0)
        c_span = torch.minimum(c_span_raw, p_buy_base - self.market_floor_aud)
        c_inc_w = F.softmax(self.c_inc_head(h2), dim=-1)
        cum_w_c = torch.cat([torch.zeros_like(c_inc_w[:, :1]), torch.cumsum(c_inc_w, dim=-1)], dim=-1)
        P_c_raw = p_buy_base - (1.0 - cum_w_c) * c_span
        p_c1_floor = torch.minimum(P_c_raw[:, 0:1], torch.full_like(P_c_raw[:, 0:1], -450.0))
        P_c = torch.cat([p_c1_floor, P_c_raw[:, 1:]], dim=-1)

        d_inc_w = F.softmax(self.d_inc_head(h2), dim=-1)
        cum_w_d = torch.cat([torch.zeros_like(d_inc_w[:, :1]), torch.cumsum(d_inc_w, dim=-1)], dim=-1)
        scarcity_cap = min(cap, 3500.0)
        d_ratio = torch.clamp(scarcity_cap / p_sell_base, min=1.001)
        P_d = p_sell_base * torch.exp(cum_w_d * torch.log(d_ratio))

        P_c = torch.clamp(P_c, self.market_floor_aud, cap)
        P_d = torch.clamp(P_d, self.market_floor_aud, cap)

        return Q_c, P_c, Q_d, P_d

    def differentiable_clear(
        self,
        Q_c: torch.Tensor,
        P_c: torch.Tensor,
        Q_d: torch.Tensor,
        P_d: torch.Tensor,
        p_spot: torch.Tensor,
        tau: float = 10.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Smooth, temperature-relaxed market clearing for gradient backpropagation."""
        if p_spot.ndim == 1:
            p_spot = p_spot.unsqueeze(-1)

        clear_prob_c = torch.sigmoid((P_c - p_spot) / tau)
        clear_prob_d = torch.sigmoid((p_spot - P_d) / tau)

        cleared_c = torch.sum(Q_c * clear_prob_c, dim=-1)
        cleared_d = torch.sum(Q_d * clear_prob_d, dim=-1)

        return cleared_c, cleared_d

    def export_bdu_bid(
        self,
        obs: np.ndarray,
        current_energy_mwh: float,
        battery: Battery,
        market_cap_aud: Optional[float] = None,
        lambda_override: Optional[Union[float, Callable[[float], float]]] = None,
        tail_preserving: bool = True,
        device: torch.device = torch.device("cpu"),
    ) -> BDUBid:
        """Export exact AEMO-compliant BDUBid dataclass for certified non-clipped execution."""
        cap = market_cap_aud if market_cap_aud is not None else self.market_cap_aud
        self.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            e_t = torch.tensor([current_energy_mwh], dtype=torch.float32, device=device)

            if lambda_override is not None:
                if callable(lambda_override):
                    lam_scalar = float(lambda_override(current_energy_mwh))
                else:
                    lam_scalar = float(lambda_override)
                lam_t = torch.tensor([lam_scalar], dtype=torch.float32, device=device)
                Q_c, P_c, Q_d, P_d = self.forward_actor_only(
                    obs_t,
                    e_t,
                    lam_t,
                    battery_power_mw=battery.power_mw,
                    battery_capacity_mwh=battery.capacity_mwh,
                    eta_charge=battery.eta_charge,
                    eta_discharge=battery.eta_discharge,
                    degradation_aud_mwh=battery.degradation_aud_mwh,
                    dt_hours=DT,
                    market_cap_aud=cap,
                    tail_preserving=tail_preserving,
                )
            else:
                Q_c, P_c, Q_d, P_d, _, _ = self.forward(
                    obs_t,
                    e_t,
                    battery_power_mw=battery.power_mw,
                    battery_capacity_mwh=battery.capacity_mwh,
                    eta_charge=battery.eta_charge,
                    eta_discharge=battery.eta_discharge,
                    degradation_aud_mwh=battery.degradation_aud_mwh,
                    dt_hours=DT,
                    market_cap_aud=cap,
                    tail_preserving=tail_preserving,
                )

            q_c = Q_c.squeeze(0).cpu().numpy().astype(np.float64)
            p_c = P_c.squeeze(0).cpu().numpy().astype(np.float64)
            q_d = Q_d.squeeze(0).cpu().numpy().astype(np.float64)
            p_d = P_d.squeeze(0).cpu().numpy().astype(np.float64)

        avail_c = min(battery.power_mw, max(0.0, (battery.capacity_mwh - current_energy_mwh) / (battery.eta_charge * DT)))
        avail_d = min(battery.power_mw, max(0.0, current_energy_mwh * battery.eta_discharge / DT))

        # Eliminate float32 -> float64 upward rounding overshoot at 100% simplex boundary
        sum_c = float(np.sum(q_c))
        if sum_c > avail_c and sum_c > 1e-12:
            q_c = q_c * (avail_c / sum_c)
        sum_d = float(np.sum(q_d))
        if sum_d > avail_d and sum_d > 1e-12:
            q_d = q_d * (avail_d / sum_d)

        c_bands = [
            BDUBand(band_id=i + 1, mw=float(q), price_aud_mwh=float(p))
            for i, (q, p) in enumerate(zip(q_c, p_c))
            if q > 1e-6
        ]
        d_bands = [
            BDUBand(band_id=j + 1, mw=float(q), price_aud_mwh=float(p))
            for j, (q, p) in enumerate(zip(q_d, p_d))
            if q > 1e-6
        ]

        bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
        bid.validate(avail_c, avail_d, market_cap_aud=cap)

        return bid
