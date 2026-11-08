"""Hand-designed bidding baselines for the V21 learning-versus-optimization study."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from solar_bidding.bdu_bidding import BDUBand, BDUBid
from solar_bidding.model import Battery, DT
from solar_bidding.scenario_lp import solve_hypograph_continuation_scenario_lp_bid

GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)


def fixed_threshold_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float,
    *,
    reserve_mwh: float = 6.0,
    charge_price: float = 30.0,
    ordinary_price: float = 300.0,
    spike_price: float = 5000.0,
) -> BDUBid:
    """A fixed price-threshold bid with an explicit spike reserve.

    The ordinary generation band may consume only ``energy - reserve``; the
    spike band may use the reserve.  No scenario optimization or learning.
    """
    avail_c = min(
        battery.power_mw,
        max(0.0, battery.capacity_mwh - energy) / (battery.eta_charge * DT),
    )
    avail_d = min(
        battery.power_mw, max(0.0, energy) * battery.eta_discharge / DT
    )
    ordinary_energy = max(0.0, energy - reserve_mwh)
    ordinary_q = min(
        avail_d, ordinary_energy * battery.eta_discharge / DT
    )
    remaining_q = max(0.0, avail_d - ordinary_q)

    consumption = []
    if avail_c > 1e-6:
        consumption.append(BDUBand(1, float(avail_c), float(charge_price)))
    generation = []
    band_id = 1
    if ordinary_q > 1e-6:
        generation.append(BDUBand(band_id, float(ordinary_q), float(ordinary_price)))
        band_id += 1
    if remaining_q > 1e-6:
        generation.append(BDUBand(band_id, float(remaining_q), float(spike_price)))
    bid = BDUBid(consumption_bands=consumption, generation_bands=generation)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def heuristic_value_cuts(
    battery: Battery,
    knots: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95),
    *,
    base_value: float = 35.0,
    scarcity_value: float = 85.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Supporting cuts of the hand-designed SOC value V(E).

    The two parameters are exposed so the non-neural baseline can be tuned on
    periods outside the evaluation windows.
    """
    E = np.asarray(knots, dtype=float) * battery.capacity_mwh
    emax = battery.capacity_mwh
    slopes = base_value + scarcity_value * (1.0 - E / emax) ** 2
    values = base_value * E + scarcity_value * (
        E - E**2 / emax + E**3 / (3.0 * emax**2)
    )
    intercepts = values - slopes * E
    return slopes, intercepts


def heuristic_value_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float,
    *,
    reserve_mwh: float = 6.0,
    reserve_price_threshold: float = 5000.0,
    reserve_ladder: Optional[Sequence[tuple[float, float]]] = None,
    p_d_grid: Optional[tuple[float, ...]] = GRID6,
    base_value: float = 35.0,
    scarcity_value: float = 85.0,
) -> BDUBid:
    """Scenario LP grounded by a hand-designed concave inventory value."""
    slopes, intercepts = heuristic_value_cuts(
        battery, base_value=base_value, scarcity_value=scarcity_value
    )
    return solve_hypograph_continuation_scenario_lp_bid(
        frame,
        t,
        energy,
        battery,
        market_cap_aud,
        slopes=slopes,
        intercepts=intercepts,
        beta_cvar=0.05,
        reserve_mwh=reserve_mwh,
        reserve_price_threshold=reserve_price_threshold,
        reserve_ladder=reserve_ladder,
        p_d_grid=np.asarray(p_d_grid, dtype=float) if p_d_grid else None,
    )
