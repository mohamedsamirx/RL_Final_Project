"""AEMO Integrating Energy Storage Systems (IESS) BDU Bidding Module.

Implements the Scheduled Bidirectional Unit (BDU) bidding structure under
National Electricity Rules (NER) Clause 3.8.6 and AEMO EMMS Bidding Validation
Guidelines (mandatory since March 3, 2025).

A Scheduled BDU submits an integrated 20-band energy bid consisting of:
- Up to 10 Consumption (Load/Charging) price-quantity bands [(Q_i^c, P_i^c)]
- Up to 10 Generation (Discharge) price-quantity bands [(Q_j^d, P_j^d)]

Strict Rules Enforced:
1. Within-Direction Monotonicity:
   P_1^c <= P_2^c <= ... <= P_10^c and P_1^d <= P_2^d <= ... <= P_10^d.
2. Cross-Direction Bid Convexity (AEMO EMMS Requirement):
   max_i(P_i^c) <= min_j(P_j^d). Effective consumption prices must be below
   effective generation prices to prevent simultaneous clearing / circular arbitrage.
3. Physical Power and Reserve Coupling:
   sum(Q_i^c) <= min(P_max, (E_max - E_t) / (eta_c * dt))
   sum(Q_j^d) <= min(P_max - R_t, (E_t * eta_d) / dt - R_t)
   Guarantees that cleared discharge + reserve commitment NEVER exceeds battery power rating:
   P_dis + R_t <= P_max.
4. Causal Information Separation:
   Bids are constructed strictly from pre-dispatch information. Realized spot prices
   are only used inside market clearing, not during bid parameterization.
5. Regulated Market Bounds:
   Floor = -$1,000/MWh. Cap = $20,300/MWh (2025/2026) or $23,200/MWh (2026/2027).
"""
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

MARKET_FLOOR_AUD = -1000.0
MARKET_CAP_2025_AUD = 20300.0
MARKET_CAP_2026_AUD = 23200.0
MARKET_CAP_AUD = MARKET_CAP_2025_AUD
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

    def validate(
        self,
        max_charge_mw: float,
        max_discharge_mw: float,
        market_cap_aud: float = MARKET_CAP_2025_AUD,
        allow_fractional_mw: bool = True,
    ):
        """Strict validation against AEMO NER Clause 3.8.6 and EMMS bid convexity rules."""
        if len(self.consumption_bands) > 10:
            raise ValueError(f"Exceeded 10 consumption bands: {len(self.consumption_bands)}")
        if len(self.generation_bands) > 10:
            raise ValueError(f"Exceeded 10 generation bands: {len(self.generation_bands)}")

        # 1. Consumption Bands Monotonicity and Limits
        prev_p = MARKET_FLOOR_AUD
        total_c = 0.0
        max_c_price = MARKET_FLOOR_AUD
        for b in self.consumption_bands:
            if b.mw < -1e-6:
                raise ValueError(f"Negative consumption band volume: {b.mw}")
            if not allow_fractional_mw and abs(b.mw - round(b.mw)) > 1e-4:
                raise ValueError(f"Fractional MW quantity in whole-MW mode: {b.mw}")
            if b.price_aud_mwh < prev_p - 1e-6:
                raise ValueError(f"Non-monotonic consumption price: {b.price_aud_mwh} < {prev_p}")
            if b.price_aud_mwh > market_cap_aud + 1e-6 or b.price_aud_mwh < MARKET_FLOOR_AUD - 1e-6:
                raise ValueError(f"Consumption price out of market bounds: {b.price_aud_mwh}")
            prev_p = b.price_aud_mwh
            total_c += max(0.0, b.mw)
            if b.mw > 1e-6:
                max_c_price = max(max_c_price, b.price_aud_mwh)

        if total_c > max_charge_mw + 1e-4:
            raise ValueError(f"Consumption bid total {total_c:.4f} MW exceeds physical limit {max_charge_mw:.4f} MW")

        # 2. Generation Bands Monotonicity and Limits
        prev_p = MARKET_FLOOR_AUD
        total_d = 0.0
        min_d_price = market_cap_aud
        for b in self.generation_bands:
            if b.mw < -1e-6:
                raise ValueError(f"Negative generation band volume: {b.mw}")
            if not allow_fractional_mw and abs(b.mw - round(b.mw)) > 1e-4:
                raise ValueError(f"Fractional MW quantity in whole-MW mode: {b.mw}")
            if b.price_aud_mwh < prev_p - 1e-6:
                raise ValueError(f"Non-monotonic generation price: {b.price_aud_mwh} < {prev_p}")
            if b.price_aud_mwh > market_cap_aud + 1e-6 or b.price_aud_mwh < MARKET_FLOOR_AUD - 1e-6:
                raise ValueError(f"Generation price out of market bounds: {b.price_aud_mwh}")
            prev_p = b.price_aud_mwh
            total_d += max(0.0, b.mw)
            if b.mw > 1e-6:
                min_d_price = min(min_d_price, b.price_aud_mwh)

        if total_d > max_discharge_mw + 1e-4:
            raise ValueError(f"Generation bid total {total_d:.4f} MW exceeds physical limit {max_discharge_mw:.4f} MW")

        # 3. Cross-Direction Bid Convexity (AEMO Rule: max(P^c) <= min(P^d) for active volumes)
        if total_c > 1e-6 and total_d > 1e-6:
            if max_c_price > min_d_price + 1e-6:
                raise ValueError(
                    f"Cross-direction bid convexity violated: max consumption price ({max_c_price:.2f}) "
                    f"> min generation price ({min_d_price:.2f})"
                )

        return True


def clear_bdu_bid(bid: BDUBid, spot_price: float) -> Tuple[float, float]:
    """Price-Triggered Bid-Clearing Proxy (PTBC) against realized spot price.

    Simulates a price-taking BDU cleared against an exogenous NEM spot price:
    - Consumption clears if spot_price <= band price.
    - Generation clears if spot_price >= band price.
    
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

    # In case of overlapping bands at the exact boundary, net out to zero simultaneous dispatch
    if cleared_c > 1e-6 and cleared_d > 1e-6:
        if spot_price < 0:
            cleared_d = 0.0
        else:
            cleared_c = 0.0

    return float(cleared_c), float(cleared_d)


def compute_physical_availability(
    current_energy_mwh: float,
    reserve_mw: float,
    capacity_mwh: float = 20.0,
    power_mw: float = 10.0,
    eta_charge: float = 0.95,
    eta_discharge: float = 0.95,
) -> Tuple[float, float]:
    """Calculates instantaneous physical charging and discharging limits honoring reserve obligations.

    Ensures:
    1. Discharge power + reserve power <= power_mw.
    2. Energy reserve floor: must hold at least (reserve_mw * DT / eta_d) MWh for reserve delivery.
    """
    # Charging: limited by inverter power and remaining headroom to capacity
    avail_c = max(0.0, min(power_mw, (capacity_mwh - current_energy_mwh) / (eta_charge * DT)))
    
    # Discharging: limited by inverter power headroom (power_mw - reserve_mw)
    # and stored energy after deducting the full reserve delivery commitment
    power_headroom_d = max(0.0, power_mw - reserve_mw)
    energy_reserve_floor = (reserve_mw * DT) / eta_discharge
    usable_energy = max(0.0, current_energy_mwh - energy_reserve_floor)
    energy_headroom_d = (usable_energy * eta_discharge) / DT
    
    avail_d = max(0.0, min(power_headroom_d, energy_headroom_d))
    return float(avail_c), float(avail_d)


def construct_simple_contingent_bid(
    target_charge_mw: float,
    target_discharge_mw: float,
    predicted_price: float,
    current_energy_mwh: float,
    reserve_mw: float = 0.0,
    capacity_mwh: float = 20.0,
    power_mw: float = 10.0,
    eta_charge: float = 0.95,
    eta_discharge: float = 0.95,
    headroom_price_hurdle: float = 25.0,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
) -> BDUBid:
    """Simple 2-band price-contingent bid curve benchmark.

    Evaluates whether sophisticated 10-band curves offer any incremental benefit
    over an elementary 2-band rule:
    - Generation Band 1: target discharge at hurdle price.
    - Generation Band 2: remaining headroom at market price cap.
    - Consumption Band 1: target charge at predicted price.
    - Consumption Band 2: remaining headroom at market floor (-$1,000/MWh).
    """
    avail_c, avail_d = compute_physical_availability(
        current_energy_mwh, reserve_mw, capacity_mwh, power_mw, eta_charge, eta_discharge
    )
    tc = float(np.clip(target_charge_mw, 0.0, avail_c))
    td = float(np.clip(target_discharge_mw, 0.0, avail_d))

    # Cross-direction price separation: consumption price must be <= generation price
    bid_c_price = float(np.clip(predicted_price, MARKET_FLOOR_AUD, headroom_price_hurdle - 1.0)) if tc > 1e-4 else MARKET_FLOOR_AUD
    bid_d_price = float(np.clip(max(predicted_price, headroom_price_hurdle), headroom_price_hurdle, market_cap_aud)) if td > 1e-4 else market_cap_aud

    if bid_c_price > bid_d_price:
        bid_c_price = bid_d_price - 0.01

    # 2 Consumption Bands
    r_c = max(0.0, avail_c - tc)
    c_bands = [
        BDUBand(band_id=1, mw=r_c, price_aud_mwh=MARKET_FLOOR_AUD),
        BDUBand(band_id=2, mw=tc, price_aud_mwh=bid_c_price),
    ]

    # 2 Generation Bands
    r_d = max(0.0, avail_d - td)
    g_bands = [
        BDUBand(band_id=1, mw=td, price_aud_mwh=bid_d_price),
        BDUBand(band_id=2, mw=r_d, price_aud_mwh=market_cap_aud),
    ]

    bid = BDUBid(consumption_bands=c_bands, generation_bands=g_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def construct_multi_band_bdu_bid(
    target_charge_mw: float,
    target_discharge_mw: float,
    predicted_price: float,
    current_energy_mwh: float,
    reserve_mw: float = 0.0,
    capacity_mwh: float = 20.0,
    power_mw: float = 10.0,
    eta_charge: float = 0.95,
    eta_discharge: float = 0.95,
    headroom_price_hurdle: float = 25.0,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
    quantize_whole_mw: bool = False,
) -> BDUBid:
    """AEMO-compliant 10+10 Band BDU bid curve with strict cross-direction convexity.

    Strictly satisfies:
    1. max(P^c) <= min(P^d).
    2. sum(Q^c) <= avail_c and sum(Q^d) <= avail_d (where avail_d <= power_mw - reserve_mw).
    3. Monotonically increasing prices within both consumption and generation.
    4. Optional whole-MW integer quantity formatting.
    """
    avail_c, avail_d = compute_physical_availability(
        current_energy_mwh, reserve_mw, capacity_mwh, power_mw, eta_charge, eta_discharge
    )
    tc = float(np.clip(target_charge_mw, 0.0, avail_c))
    td = float(np.clip(target_discharge_mw, 0.0, avail_d))

    if quantize_whole_mw:
        tc = float(np.floor(tc))
        td = float(np.floor(td))
        avail_c = float(np.floor(avail_c))
        avail_d = float(np.floor(avail_d))

    # Cross-direction price separation
    # Separation point: headroom_price_hurdle ensures charging price is strictly below discharge hurdle
    sep_price = max(10.0, headroom_price_hurdle)
    bid_c_price = float(np.clip(predicted_price, MARKET_FLOOR_AUD, sep_price - 1.0)) if tc > 1e-4 else MARKET_FLOOR_AUD
    bid_d_price = float(np.clip(max(predicted_price, sep_price), sep_price, market_cap_aud)) if td > 1e-4 else market_cap_aud

    # --- 10 Consumption Bands ---
    residual_c = max(0.0, avail_c - tc)
    r_c1 = residual_c * 0.5
    r_c2 = residual_c * 0.5
    if quantize_whole_mw:
        r_c1 = float(np.floor(r_c1))
        r_c2 = float(max(0.0, residual_c - r_c1))

    c_bands = []
    # Band 1: Deep negative market floor
    c_bands.append(BDUBand(band_id=1, mw=r_c1, price_aud_mwh=MARKET_FLOOR_AUD))
    # Band 2: Midday solar glut negative price (-$50/MWh)
    c_bands.append(BDUBand(band_id=2, mw=r_c2, price_aud_mwh=-50.0))
    # Bands 3-9: Zero volume spacing tiers
    for idx in range(3, 10):
        c_bands.append(BDUBand(band_id=idx, mw=0.0, price_aud_mwh=float(-50.0 + (idx - 2) * 5.0)))
    # Band 10: Primary target charge volume
    c_bands.append(BDUBand(band_id=10, mw=tc, price_aud_mwh=max(float(c_bands[-1].price_aud_mwh), bid_c_price)))

    # Strictly enforce monotonicity
    for k in range(1, len(c_bands)):
        if c_bands[k].price_aud_mwh < c_bands[k - 1].price_aud_mwh:
            c_bands[k].price_aud_mwh = c_bands[k - 1].price_aud_mwh

    # --- 10 Generation Bands ---
    residual_d = max(0.0, avail_d - td)
    r_d1 = residual_d * 0.4
    r_d2 = residual_d * 0.4
    r_d3 = residual_d * 0.2
    if quantize_whole_mw:
        r_d1 = float(np.floor(r_d1))
        r_d2 = float(np.floor(r_d2))
        r_d3 = float(max(0.0, residual_d - r_d1 - r_d2))

    g_bands = []
    # Band 1: Primary target discharge
    # Ensure min generation price >= max consumption price
    min_gen_floor = min(market_cap_aud, max(float(c_bands[-1].price_aud_mwh) + 0.01, bid_d_price))
    g_bands.append(BDUBand(band_id=1, mw=td, price_aud_mwh=min_gen_floor))

    # Bands 2-3: Intermediate spike tiers ($500, $1,000)
    p_b2 = min(market_cap_aud, max(g_bands[0].price_aud_mwh, 500.0))
    p_b3 = min(market_cap_aud, max(p_b2, 1000.0))
    g_bands.append(BDUBand(band_id=2, mw=r_d1, price_aud_mwh=p_b2))
    g_bands.append(BDUBand(band_id=3, mw=r_d2, price_aud_mwh=p_b3))

    # Bands 4-9: Stepped high-price escalation
    for idx in range(4, 10):
        p_step = min(market_cap_aud, max(p_b3, float(1000.0 + (idx - 3) * 1500.0)))
        g_bands.append(BDUBand(band_id=idx, mw=0.0, price_aud_mwh=p_step))
    # Band 10: Market price cap tier
    g_bands.append(BDUBand(band_id=10, mw=r_d3, price_aud_mwh=market_cap_aud))

    # Strictly enforce monotonicity
    for k in range(1, len(g_bands)):
        if g_bands[k].price_aud_mwh < g_bands[k - 1].price_aud_mwh:
            g_bands[k].price_aud_mwh = g_bands[k - 1].price_aud_mwh

    bid = BDUBid(consumption_bands=c_bands, generation_bands=g_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud, allow_fractional_mw=not quantize_whole_mw)
    return bid


# Backward compatibility alias
construct_bdu_bid_from_target = construct_multi_band_bdu_bid

