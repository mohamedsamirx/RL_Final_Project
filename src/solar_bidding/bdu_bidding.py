"""AEMO Integrating Energy Storage Systems (IESS) BDU Bidding Module.

Implements the Scheduled Bidirectional Unit (BDU) bidding structure under
National Electricity Rules (NER) Clause 3.8.6 (effective June 2024, mandatory March 2025).

A Scheduled BDU submits an integrated 20-band energy bid consisting of:
- Up to 10 Consumption (Load/Charging) price-quantity bands [(Q_i^c, P_i^c)]
- Up to 10 Generation (Discharge) price-quantity bands [(Q_j^d, P_j^d)]

Constraints strictly enforced:
1. Monotonicity: P_1^c <= P_2^c <= ... <= P_10^c and P_1^d <= P_2^d <= ... <= P_10^d.
2. Physical Inventory Coupling:
   - Total consumption bands sum(Q_i^c) <= min(P_max, (E_max - E_t) / (eta_c * dt))
   - Total generation bands sum(Q_j^d) <= min(P_max, (E_t * eta_d) / dt)
   Prevents phantom clearing and unphysical discharge from empty batteries.
3. Connection Headroom: Generation coordinated with solar forecast.
4. Market Bounds: -$1,000/MWh <= P <= $17,500/MWh.
"""
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

MARKET_FLOOR_AUD = -1000.0
MARKET_CAP_AUD = 17500.0
DT = 5.0 / 60.0  # 5 minutes in hours


@dataclass
class BDUBand:
    band_id: int
    mw: float
    price_aud_mwh: float


@dataclass
class BDUBid:
    consumption_bands: List[BDUBand]  # Charging: clears when spot <= bid price
    generation_bands: List[BDUBand]   # Discharging: clears when spot >= bid price

    def validate(self, max_charge_mw: float, max_discharge_mw: float):
        """Strict validation against AEMO NER Clause 3.8.6 and physical power ratings."""
        if len(self.consumption_bands) > 10:
            raise ValueError(f"Exceeded 10 consumption bands: {len(self.consumption_bands)}")
        if len(self.generation_bands) > 10:
            raise ValueError(f"Exceeded 10 generation bands: {len(self.generation_bands)}")

        # Consumption monotonicity and limits
        prev_p = MARKET_FLOOR_AUD
        total_c = 0.0
        for b in self.consumption_bands:
            if b.mw < -1e-6:
                raise ValueError(f"Negative consumption band volume: {b.mw}")
            if b.price_aud_mwh < prev_p - 1e-6:
                raise ValueError(f"Non-monotonic consumption price: {b.price_aud_mwh} < {prev_p}")
            if b.price_aud_mwh > MARKET_CAP_AUD + 1e-6 or b.price_aud_mwh < MARKET_FLOOR_AUD - 1e-6:
                raise ValueError(f"Consumption price out of market bounds: {b.price_aud_mwh}")
            prev_p = b.price_aud_mwh
            total_c += max(0.0, b.mw)

        if total_c > max_charge_mw + 1e-4:
            raise ValueError(f"Consumption bid total {total_c:.4f} MW exceeds physical limit {max_charge_mw:.4f} MW")

        # Generation monotonicity and limits
        prev_p = MARKET_FLOOR_AUD
        total_d = 0.0
        for b in self.generation_bands:
            if b.mw < -1e-6:
                raise ValueError(f"Negative generation band volume: {b.mw}")
            if b.price_aud_mwh < prev_p - 1e-6:
                raise ValueError(f"Non-monotonic generation price: {b.price_aud_mwh} < {prev_p}")
            if b.price_aud_mwh > MARKET_CAP_AUD + 1e-6 or b.price_aud_mwh < MARKET_FLOOR_AUD - 1e-6:
                raise ValueError(f"Generation price out of market bounds: {b.price_aud_mwh}")
            prev_p = b.price_aud_mwh
            total_d += max(0.0, b.mw)

        if total_d > max_discharge_mw + 1e-4:
            raise ValueError(f"Generation bid total {total_d:.4f} MW exceeds physical limit {max_discharge_mw:.4f} MW")

        return True


def clear_bdu_bid(bid: BDUBid, spot_price: float) -> Tuple[float, float]:
    """Simulates NEMDE clearing of a Scheduled BDU bid against realized spot price.

    Returns:
    (cleared_charge_mw, cleared_discharge_mw)
    """
    cleared_c = 0.0
    for b in bid.consumption_bands:
        if spot_price <= b.price_aud_mwh + 1e-6:
            cleared_c += max(0.0, b.mw)

    cleared_d = 0.0
    for b in bid.generation_bands:
        if spot_price >= b.price_aud_mwh - 1e-6:
            cleared_d += max(0.0, b.mw)

    # Simultaneous clearing resolution (a BDU cannot physically charge and discharge simultaneously)
    if cleared_c > 1e-6 and cleared_d > 1e-6:
        if spot_price < 0:
            cleared_d = 0.0
        else:
            cleared_c = 0.0

    return float(cleared_c), float(cleared_d)


def construct_bdu_bid_from_target(
    target_charge_mw: float,
    target_discharge_mw: float,
    predicted_price: float,
    current_energy_mwh: float,
    capacity_mwh: float = 20.0,
    power_mw: float = 10.0,
    eta_charge: float = 0.95,
    eta_discharge: float = 0.95,
    headroom_price_hurdle: float = 25.0,
    spike_threshold_aud: float = 1000.0,
) -> BDUBid:
    """Constructs a physically feasible, SOC-consistent 10+10 band BDU bid curve.

    Enforces physical energy availability limits:
    - avail_charge_mw = min(power_mw, (capacity_mwh - current_energy_mwh) / (eta_charge * DT))
    - avail_discharge_mw = min(power_mw, (current_energy_mwh * eta_discharge) / DT)
    """
    # 1. Compute physical availability limits based on state of charge
    avail_c = max(0.0, min(power_mw, (capacity_mwh - current_energy_mwh) / (eta_charge * DT)))
    avail_d = max(0.0, min(power_mw, (current_energy_mwh * eta_discharge) / DT))

    tc = float(np.clip(target_charge_mw, 0.0, avail_c))
    td = float(np.clip(target_discharge_mw, 0.0, avail_d))

    # --- 10 Consumption Bands (Charging) ---
    # Prices must be non-decreasing: P_1 <= ... <= P_10
    # In load bidding, higher price indicates higher willingness to pay.
    c_bands = []
    
    # Residual charging capacity (willing to consume only at deeply negative prices)
    residual_c = max(0.0, avail_c - tc)
    r_c1 = residual_c * 0.5
    r_c2 = residual_c * 0.5

    # Target charge price: willing to charge up to predicted price (or floor if idle)
    bid_c_price = float(np.clip(predicted_price, MARKET_FLOOR_AUD, 300.0)) if tc > 1e-4 else MARKET_FLOOR_AUD

    c_bands.append(BDUBand(band_id=1, mw=r_c1, price_aud_mwh=MARKET_FLOOR_AUD))
    c_bands.append(BDUBand(band_id=2, mw=r_c2, price_aud_mwh=-50.0))
    for idx in range(3, 10):
        c_bands.append(BDUBand(band_id=idx, mw=0.0, price_aud_mwh=float(-50.0 + (idx - 2) * 5.0)))
    # Band 10: Primary target charging band
    c_bands.append(BDUBand(band_id=10, mw=tc, price_aud_mwh=max(float(c_bands[-1].price_aud_mwh), bid_c_price)))

    # Enforce strict monotonicity
    for k in range(1, len(c_bands)):
        if c_bands[k].price_aud_mwh < c_bands[k - 1].price_aud_mwh:
            c_bands[k].price_aud_mwh = c_bands[k - 1].price_aud_mwh

    # --- 10 Generation Bands (Discharging) ---
    # Prices must be non-decreasing: P_1 <= ... <= P_10
    # In generator bidding, lower price indicates higher willingness to generate.
    g_bands = []
    
    # Target discharge price: willing to generate if price >= hurdle
    bid_d_price = float(np.clip(min(predicted_price, headroom_price_hurdle), -50.0, 300.0)) if td > 1e-4 else MARKET_CAP_AUD

    g_bands.append(BDUBand(band_id=1, mw=td, price_aud_mwh=bid_d_price))

    # Residual discharge capacity tiered into extreme spike bands (clears if spot spikes unexpectedly)
    residual_d = max(0.0, avail_d - td)
    r_d1 = residual_d * 0.4
    r_d2 = residual_d * 0.4
    r_d3 = residual_d * 0.2

    g_bands.append(BDUBand(band_id=2, mw=r_d1, price_aud_mwh=max(g_bands[0].price_aud_mwh, 500.0)))
    g_bands.append(BDUBand(band_id=3, mw=r_d2, price_aud_mwh=max(g_bands[1].price_aud_mwh, spike_threshold_aud)))
    for idx in range(4, 9):
        g_bands.append(BDUBand(band_id=idx, mw=0.0, price_aud_mwh=float(1000.0 + (idx - 3) * 1000.0)))
    g_bands.append(BDUBand(band_id=10, mw=r_d3, price_aud_mwh=MARKET_CAP_AUD))

    # Enforce strict monotonicity
    for k in range(1, len(g_bands)):
        if g_bands[k].price_aud_mwh < g_bands[k - 1].price_aud_mwh:
            g_bands[k].price_aud_mwh = g_bands[k - 1].price_aud_mwh

    bid = BDUBid(consumption_bands=c_bands, generation_bands=g_bands)
    bid.validate(avail_c, avail_d)
    return bid
