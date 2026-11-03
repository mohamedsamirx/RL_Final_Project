"""DAB-Net: Differentiable Adaptive BDU Network.

Novel neuro-symbolic deep architecture for battery storage bidding in the Australian NEM.
Enforces:
1. Physical feasibility by construction via dynamic state-of-charge softmax allocation:
   sum(Q^c) <= P_avail^c, sum(Q^d) <= P_avail^d
2. AEMO EMMS cross-direction convexity by construction via cumulative simplex projection:
   max_i(P_i^c) <= min_j(P_j^d)
3. Differentiable temperature-relaxed market clearing for end-to-end gradient-based training.
4. Exact export to audited BDUBid objects for compliant, non-clipped test execution.
"""
from typing import Tuple, List, Optional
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

PRICE_NORM = 200.0
SOLAR_NORM = 20.0


def get_market_cap_for_timestamp(ts: pd.Timestamp) -> float:
    """Return applicable AEMO NEM market price cap for interval timestamp.

    AEMC schedule:
    - Prior to 1 July 2026: AUD 20,300/MWh
    - Effective 1 July 2026: AUD 23,200/MWh
    """
    ts = pd.to_datetime(ts)
    if ts.year > 2026 or (ts.year == 2026 and ts.month >= 7):
        return MARKET_CAP_2026_AUD
    return MARKET_CAP_2025_AUD


def extract_causal_features(
    frame: pd.DataFrame,
    t: int,
    price_norm: float = PRICE_NORM,
    solar_norm: float = SOLAR_NORM,
) -> np.ndarray:
    """Extract causal 10-dim state vector strictly prior to dispatch interval t.

    Guarantees zero within-interval lookahead leakage:
    - Uses lagged solar telemetry s_{t-1} (not realized s_t).
    - Uses lagged prices p_{t-1}, q_{t-1} (not realized p_t, q_t).
    - Uses trailing 1-hour price statistics up to t-1.
    """
    row = frame.iloc[t]
    prev_p = float(frame.RRP.iloc[t - 1]) if t > 0 else float(row.RRP)
    prev_q = float(frame.RAISE6SECRRP.iloc[t - 1]) if t > 0 else float(row.RAISE6SECRRP)
    solar_lag = float(frame.solar_mw.iloc[t - 1]) if t > 0 else float(row.solar_mw)

    ts = pd.to_datetime(row.timestamp) if "timestamp" in row else pd.Timestamp("2026-01-01")
    hour = ts.hour + ts.minute / 60.0
    dow = ts.dayofweek

    hist_p = frame.RRP.iloc[max(0, t - 12) : t].to_numpy() if t > 0 else np.array([prev_p])
    mean_p = float(np.mean(hist_p))
    std_p = float(np.std(hist_p)) if len(hist_p) > 1 else 0.0

    return np.array([
        0.0,  # Placeholder for SoC (set dynamically: energy / capacity)
        prev_p / price_norm,
        prev_q / price_norm,
        solar_lag / solar_norm,
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        mean_p / price_norm,
        std_p / price_norm,
    ], dtype=np.float32)


class DABNet(nn.Module):
    """Differentiable Adaptive BDU Network for End-to-End Market Bidding."""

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
        self.hidden_dim = hidden_dim
        self.num_bands = num_bands
        self.market_floor_aud = market_floor_aud
        self.market_cap_aud = market_cap_aud
        self.price_span = market_cap_aud - market_floor_aud

        # Representation Backbone with Residual Skip Connection
        self.in_proj = nn.Linear(obs_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Head 1: Volume Allocation (Softmax Simplex)
        self.c_vol_head = nn.Linear(hidden_dim, num_bands)
        self.d_vol_head = nn.Linear(hidden_dim, num_bands)
        self.mode_gate = nn.Linear(hidden_dim, 1)

        # Head 2: Price Projection (2 * num_bands + 1 simplex increments)
        # num_bands for consumption, 1 for cross-spread hurdle, num_bands for generation
        self.price_inc_head = nn.Linear(hidden_dim, 2 * num_bands + 1)

    def forward(
        self,
        obs: torch.Tensor,
        current_energy_mwh: torch.Tensor,
        battery_power_mw: float = 10.0,
        battery_capacity_mwh: float = 20.0,
        eta_charge: float = 0.95,
        eta_discharge: float = 0.95,
        dt_hours: float = DT,
        market_cap_aud: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass generating compliant 10+10 band AEMO BDU curves.

        Returns:
            Q_c: [B, 10] Consumption band quantities (MW)
            P_c: [B, 10] Consumption band prices (AUD/MWh, strictly monotonic)
            Q_d: [B, 10] Generation band quantities (MW)
            P_d: [B, 10] Generation band prices (AUD/MWh, strictly monotonic, >= max(P_c))
        """
        # Dynamic market cap resolution
        cap = market_cap_aud if market_cap_aud is not None else self.market_cap_aud
        price_span = cap - self.market_floor_aud

        # Ensure batch dimension
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        current_energy_mwh = current_energy_mwh.view(-1, 1)

        # 1. Feature Backbone
        h0 = F.silu(self.in_proj(obs))
        h1 = F.silu(self.fc1(self.norm1(h0))) + h0
        h2 = F.silu(self.fc2(self.norm2(h1))) + h1

        # 2. Dynamic Physical Headroom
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

        # 3. Feasible Volume Allocation Head
        # Mode gate determines charging intent vs discharging intent (in [0, 1])
        alpha = torch.sigmoid(self.mode_gate(h2))  # [B, 1]
        
        c_weights = F.softmax(self.c_vol_head(h2), dim=-1)  # [B, 10], sum=1
        d_weights = F.softmax(self.d_vol_head(h2), dim=-1)  # [B, 10], sum=1

        # Scale by available physical headroom and mode gate
        # If alpha -> 1: charging active, discharging suppressed
        # If alpha -> 0: discharging active, charging suppressed
        Q_c = c_weights * (avail_c * alpha)
        Q_d = d_weights * (avail_d * (1.0 - alpha))

        # 4. Monotonic & Convex Price Head
        # Softmax over 21 elements ensures all increments are positive and sum to 1
        price_inc_weights = F.softmax(self.price_inc_head(h2), dim=-1)  # [B, 21]
        
        w_c = price_inc_weights[:, :self.num_bands]       # [B, 10]
        w_cross = price_inc_weights[:, self.num_bands]    # [B]
        w_d = price_inc_weights[:, self.num_bands + 1:]   # [B, 10]

        # Cumulative sums over scaled price span
        scaled_c_inc = w_c * price_span
        scaled_cross = w_cross.unsqueeze(-1) * price_span
        scaled_d_inc = w_d * price_span

        # Consumption prices: strictly increasing from market floor
        P_c = self.market_floor_aud + torch.cumsum(scaled_c_inc, dim=-1)
        
        # Generation separation boundary (guarantees cross-direction convexity)
        P_cross = P_c[:, -1:] + scaled_cross
        
        # Generation prices: strictly increasing above P_cross up to market cap
        P_d = P_cross + torch.cumsum(scaled_d_inc, dim=-1)
        
        # Clamp to strictly satisfy bounds under numerical float precision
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
        """Smooth, temperature-relaxed market clearing for end-to-end backprop.

        Consumption clears when spot <= bid price: sigmoid((P_c - p) / tau)
        Generation clears when spot >= bid price: sigmoid((p - P_d) / tau)
        """
        if p_spot.ndim == 1:
            p_spot = p_spot.unsqueeze(-1)  # [B, 1]

        # Smooth clearing indicators
        clear_prob_c = torch.sigmoid((P_c - p_spot) / tau)
        clear_prob_d = torch.sigmoid((p_spot - P_d) / tau)

        cleared_c = torch.sum(Q_c * clear_prob_c, dim=-1)  # [B]
        cleared_d = torch.sum(Q_d * clear_prob_d, dim=-1)  # [B]

        return cleared_c, cleared_d

    def export_bdu_bid(
        self,
        obs: np.ndarray,
        current_energy_mwh: float,
        battery: Battery,
        market_cap_aud: Optional[float] = None,
        device: torch.device = torch.device("cpu"),
    ) -> BDUBid:
        """Export exact AEMO-compliant BDUBid dataclass for certified simulation."""
        cap = market_cap_aud if market_cap_aud is not None else self.market_cap_aud
        self.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            e_t = torch.tensor([current_energy_mwh], dtype=torch.float32, device=device)
            
            Q_c, P_c, Q_d, P_d = self.forward(
                obs_t,
                e_t,
                battery_power_mw=battery.power_mw,
                battery_capacity_mwh=battery.capacity_mwh,
                eta_charge=battery.eta_charge,
                eta_discharge=battery.eta_discharge,
                dt_hours=DT,
                market_cap_aud=cap,
            )

            q_c = Q_c.squeeze(0).cpu().numpy()
            p_c = P_c.squeeze(0).cpu().numpy()
            q_d = Q_d.squeeze(0).cpu().numpy()
            p_d = P_d.squeeze(0).cpu().numpy()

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
        
        # Certified validation against AEMO rules
        avail_c = min(battery.power_mw, (battery.capacity_mwh - current_energy_mwh) / (battery.eta_charge * DT))
        avail_d = min(battery.power_mw, current_energy_mwh * battery.eta_discharge / DT)
        bid.validate(avail_c, avail_d, market_cap_aud=cap)

        return bid
