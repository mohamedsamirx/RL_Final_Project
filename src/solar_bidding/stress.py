"""Stress scenario generation for NEM 5-minute price/solar paths.

The generator is deliberately transparent:

1. sample a historical day block (preserves diurnal shape, solar, reserve
   prices, negative prices and intra-day dependence);
2. with probability ``spike_probability`` replace a short window with a
   generalized-Pareto tail draw, biased toward the evening peak;
3. clip to the NEM floor/cap.

It is a stress-test and stress-training tool, not a calibrated probabilistic
forecast. The synthetic distribution is validated against historical marginal,
diurnal and autocorrelation statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import genpareto

NEM_FLOOR = -1000.0
NEM_CAP_2025 = 20300.0
NEM_CAP_2026 = 23200.0
INTERVALS_PER_DAY = 288


@dataclass
class TailFit:
    threshold: float
    shape: float
    scale: float
    n_exceedances: int

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        draws = genpareto.rvs(
            self.shape,
            loc=0.0,
            scale=self.scale,
            size=size,
            random_state=rng,
        )
        return self.threshold + draws


def fit_gpd_tail(prices: np.ndarray, quantile: float = 0.95) -> TailFit:
    """Fit a GPD to exceedances above an empirical quantile."""
    prices = np.asarray(prices, dtype=float)
    threshold = float(np.quantile(prices, quantile))
    excess = prices[prices > threshold] - threshold
    if len(excess) < 20:
        raise ValueError(
            f"Not enough tail exceedances at q={quantile}: {len(excess)}"
        )
    shape, _loc, scale = genpareto.fit(excess, floc=0.0)
    return TailFit(
        threshold=threshold,
        shape=float(shape),
        scale=float(scale),
        n_exceedances=int(len(excess)),
    )


def split_days(frame: pd.DataFrame) -> list[pd.DataFrame]:
    """Split a 5-minute frame into contiguous 288-interval days."""
    if len(frame) % INTERVALS_PER_DAY != 0:
        raise ValueError("Frame length is not a multiple of 288")
    days = []
    for start in range(0, len(frame), INTERVALS_PER_DAY):
        block = frame.iloc[start : start + INTERVALS_PER_DAY].reset_index(drop=True).copy()
        if len(block) != INTERVALS_PER_DAY:
            raise ValueError("Incomplete day block")
        days.append(block)
    return days


class StressGenerator:
    """Block-bootstrap historical days with GPD tail injection."""

    def __init__(
        self,
        historical_frame: pd.DataFrame,
        *,
        tail_quantile: float = 0.95,
        floor: float = NEM_FLOOR,
        cap: float = NEM_CAP_2026,
        start_timestamp: str = "2025-01-01 00:05",
        timezone: str = "Etc/GMT-10",
    ):
        required = {"timestamp", "RRP", "RAISE6SECRRP", "solar_mw"}
        missing = required - set(historical_frame.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        self.days = split_days(historical_frame)
        self.tail = fit_gpd_tail(
            historical_frame.RRP.to_numpy(dtype=float), tail_quantile
        )
        self.floor = float(floor)
        self.cap = float(cap)
        self.start_timestamp = pd.Timestamp(start_timestamp, tz=timezone)
        self.timezone = timezone

    def generate(
        self,
        n_days: int,
        *,
        seed: int = 0,
        spike_probability: float = 0.30,
        min_spike_duration: int = 1,
        max_spike_duration: int = 12,
        min_spike_aud_mwh: float = 1000.0,
        evening_bias: float = 0.80,
        magnitude_scale: float = 1.0,
    ) -> pd.DataFrame:
        """Generate ``n_days`` synthetic days of 5-minute paths."""
        rng = np.random.default_rng(seed)
        timestamps = pd.date_range(
            self.start_timestamp,
            periods=n_days * INTERVALS_PER_DAY,
            freq="5min",
            tz=self.timezone,
        )
        blocks = []
        for day in range(n_days):
            base = (
                self.days[int(rng.integers(0, len(self.days)))]
                .reset_index(drop=True)
                .copy()
            )
            base["timestamp"] = timestamps[
                day * INTERVALS_PER_DAY : (day + 1) * INTERVALS_PER_DAY
            ]
            if rng.random() < spike_probability:
                duration = int(
                    rng.integers(min_spike_duration, max_spike_duration + 1)
                )
                duration = min(duration, INTERVALS_PER_DAY)
                if rng.random() < evening_bias:
                    # 16:00 to 21:00 local; leave room for the whole spike.
                    latest = min(252, INTERVALS_PER_DAY - duration)
                    if latest <= 192:
                        start = int(
                            rng.integers(0, INTERVALS_PER_DAY - duration + 1)
                        )
                    else:
                        start = int(rng.integers(192, latest + 1))
                else:
                    start = int(
                        rng.integers(0, INTERVALS_PER_DAY - duration + 1)
                    )
                peak = float(
                    self.tail.sample(1, rng)[0] * float(magnitude_scale)
                )
                peak = float(np.clip(peak, min_spike_aud_mwh, self.cap))
                if duration == 1:
                    profile = np.array([1.0])
                else:
                    triangle = 1.0 - np.abs(
                        np.linspace(-1.0, 1.0, duration, dtype=float)
                    )
                    profile = 0.35 + 0.65 * triangle
                    profile = np.maximum(profile, 0.35)
                base.loc[
                    start : start + duration - 1, "RRP"
                ] = peak * profile
                # A stress event is an evening scarcity event: keep solar at
                # its historical value for that interval.  Do not inject solar.
            base["RRP"] = base["RRP"].astype(float).clip(self.floor, self.cap)
            blocks.append(base)
        synthetic = pd.concat(blocks, ignore_index=True)
        synthetic["simulated"] = 1
        return synthetic


def stress_summary(frame: pd.DataFrame, label: str) -> dict:
    """Distributional summary for validation and reporting."""
    prices = frame.RRP.to_numpy(dtype=float)
    diurnal = frame.groupby(frame.timestamp.dt.hour)["RRP"].mean()
    # Lag-1 autocorrelation of 5-minute prices.
    if len(prices) > 2 and np.std(prices[:-1]) > 0 and np.std(prices[1:]) > 0:
        acf1 = float(np.corrcoef(prices[:-1], prices[1:])[0, 1])
    else:
        acf1 = float("nan")
    return dict(
        label=label,
        n=len(frame),
        mean=float(np.mean(prices)),
        std=float(np.std(prices)),
        min=float(np.min(prices)),
        max=float(np.max(prices)),
        q95=float(np.quantile(prices, 0.95)),
        q99=float(np.quantile(prices, 0.99)),
        negative_fraction=float(np.mean(prices < 0)),
        gt1000_fraction=float(np.mean(prices > 1000)),
        gt5000_fraction=float(np.mean(prices > 5000)),
        gt10000_fraction=float(np.mean(prices > 10000)),
        acf_lag1=acf1,
        evening_peak_mean=float(diurnal.loc[17:20].mean()) if len(diurnal) else float("nan"),
    )
