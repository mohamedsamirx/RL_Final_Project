"""Causal reserve policies for V20 adaptive-reserve experiments.

Every policy sees only information available at decision time: current stored
energy, lagged prices, lagged solar, and the interval timestamp.  No future
prices are used.  The policy returns the reserve in MWh that ordinary-price
bands must leave untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from solar_bidding.dab_net import extract_causal_features
from solar_bidding.model import Battery

ReservePolicy = Callable[[pd.DataFrame, int, float, Battery], float]
RESERVE_LEVELS = (0.0, 2.0, 4.0, 6.0, 8.0)
FEATURE_DIM = 20


def reserve_features(
    frame: pd.DataFrame, t: int, energy: float, battery: Battery
) -> np.ndarray:
    """Causal feature vector for the contextual reserve selector."""
    history = frame.RRP.iloc[max(0, t - 12) : t].to_numpy(dtype=float)
    if len(history) < 12:
        history = np.pad(history, (12 - len(history), 0), mode="edge")
    prices = history / 500.0
    solar_lag = (
        float(frame.solar_mw.iloc[t - 1]) if t > 0 else float(frame.solar_mw.iloc[t])
    )
    ts = pd.to_datetime(frame.timestamp.iloc[t])
    hour = ts.hour + ts.minute / 60.0
    dow = ts.dayofweek
    std = float(np.std(history)) / 50.0
    recent_max = float(np.max(history)) / 500.0
    return np.concatenate(
        [
            [float(energy) / battery.capacity_mwh],
            prices,
            [solar_lag / 20.0],
            [np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)],
            [np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0)],
            [std, recent_max],
        ]
    ).astype(np.float32)


class ReserveSelectorMLP(nn.Module):
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, len(RESERVE_LEVELS)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class MLPReserve:
    checkpoint: str
    hidden_dim: int = 64
    name: str = "mlp"

    def __post_init__(self):
        self.model = ReserveSelectorMLP(self.hidden_dim)
        self.model.load_state_dict(
            torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        )
        self.model.eval()

    def __call__(self, frame: pd.DataFrame, t: int, energy: float, battery: Battery) -> float:
        features = reserve_features(frame, t, energy, battery)
        with torch.no_grad():
            logits = self.model(torch.tensor(features).unsqueeze(0))
            index = int(torch.argmax(logits, dim=-1).item())
        return float(RESERVE_LEVELS[index])


def _trailing(frame: pd.DataFrame, t: int, column: str, lookback: int = 12) -> np.ndarray:
    return frame[column].iloc[max(0, t - lookback) : t].to_numpy(dtype=float)


def _sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + np.exp(-value)))


@dataclass
class FixedReserve:
    mwh: float
    name: str = "fixed"

    def __call__(self, frame: pd.DataFrame, t: int, energy: float, battery: Battery) -> float:
        return float(np.clip(self.mwh, 0.0, battery.capacity_mwh))


@dataclass
class SOCScaledReserve:
    """More reserve when the battery is scarce; reacts to current SOC only."""

    max_reserve: float = 6.0
    slope: float = 0.60
    name: str = "soc_scaled"

    def __call__(self, frame: pd.DataFrame, t: int, energy: float, battery: Battery) -> float:
        scarcity = max(0.0, 1.0 - float(energy) / battery.capacity_mwh)
        return float(
            np.clip(self.slope * scarcity * battery.capacity_mwh, 0.0, self.max_reserve)
        )


@dataclass
class VolatilityReserve:
    """Reserve only when the trailing price window is volatile or elevated."""

    base: float = 4.0
    std_threshold: float = 25.0
    max_threshold: float = 250.0
    lookback: int = 12
    name: str = "volatility"

    def __call__(self, frame: pd.DataFrame, t: int, energy: float, battery: Battery) -> float:
        history = _trailing(frame, t, "RRP", self.lookback)
        if len(history) == 0:
            return 0.0
        high = float(np.std(history)) > self.std_threshold or float(np.max(history)) > self.max_threshold
        return float(np.clip(self.base if high else 0.0, 0.0, battery.capacity_mwh))


@dataclass
class EveningReserve:
    """Reserve during the morning and evening scarcity windows."""

    base: float = 4.0
    morning: tuple[int, int] = (6, 9)
    evening: tuple[int, int] = (16, 21)
    name: str = "evening"

    def __call__(self, frame: pd.DataFrame, t: int, energy: float, battery: Battery) -> float:
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        hour = ts.hour + ts.minute / 60.0
        in_morning = self.morning[0] <= hour < self.morning[1]
        in_evening = self.evening[0] <= hour < self.evening[1]
        return float(
            np.clip(self.base if (in_morning or in_evening) else 0.0, 0.0, battery.capacity_mwh)
        )


@dataclass
class RiskScoreReserve:
    """Causal risk score: time-of-day, trailing volatility, low solar and SOC.

    The weights are hand-set, not fitted.  This is the interpretable
    adaptive-reserve baseline; an MLP selector can be compared against it.
    """

    max_reserve: float = 6.0
    bias: float = -2.0
    w_evening: float = 2.0
    w_price: float = 1.5
    w_volatility: float = 1.0
    w_low_solar: float = 1.0
    w_scarcity: float = 1.0
    name: str = "risk_score"

    def __call__(self, frame: pd.DataFrame, t: int, energy: float, battery: Battery) -> float:
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        hour = ts.hour + ts.minute / 60.0
        evening = 1.0 if (16.0 <= hour < 21.0 or 6.0 <= hour < 9.0) else 0.0
        history = _trailing(frame, t, "RRP", 12)
        if len(history):
            vol = min(1.0, float(np.std(history)) / 50.0)
            price_risk = min(1.0, max(0.0, float(np.max(history)) - 150.0) / 500.0)
        else:
            vol = 0.0
            price_risk = 0.0
        solar_lag = (
            float(frame.solar_mw.iloc[t - 1]) if t > 0 else float(frame.solar_mw.iloc[t])
        )
        low_solar = max(0.0, 1.0 - min(1.0, solar_lag / 20.0))
        scarcity = max(0.0, 1.0 - float(energy) / battery.capacity_mwh)
        score = (
            self.bias
            + self.w_evening * evening
            + self.w_price * price_risk
            + self.w_volatility * vol
            + self.w_low_solar * low_solar
            + self.w_scarcity * scarcity
        )
        return float(np.clip(self.max_reserve * _sigmoid(score), 0.0, battery.capacity_mwh))


@dataclass
class SpikeGuardReserve:
    """Battery-matched version of the earlier SPI Spike Guard logic.

    Preserve headroom when the recent window has seen a high price but the
    current price is still in the ordinary range.  This isolates the guard
    mechanism, not the full SPI meta-selector.
    """

    base: float = 4.0
    spike_threshold: float = 1000.0
    current_price_threshold: float = 500.0
    lookback: int = 36
    name: str = "spike_guard"

    def __call__(self, frame: pd.DataFrame, t: int, energy: float, battery: Battery) -> float:
        history = _trailing(frame, t, "RRP", self.lookback)
        if len(history) == 0:
            return 0.0
        recent_high = float(np.max(history)) >= self.spike_threshold
        current_low = (
            float(frame.RRP.iloc[t - 1]) < self.current_price_threshold if t > 0 else True
        )
        return float(
            np.clip(self.base if (recent_high and current_low) else 0.0, 0.0, battery.capacity_mwh)
        )


@dataclass
class SpikeHeadReserve:
    """Use a trained causal spike-probability head to size the reserve."""

    head: object
    max_reserve: float = 6.0
    threshold: float = 0.20
    name: str = "spike_head"

    def __call__(self, frame: pd.DataFrame, t: int, energy: float, battery: Battery) -> float:
        import torch

        feat = extract_causal_features(frame, t)[1:]
        with torch.no_grad():
            logit = self.head(torch.tensor(feat, dtype=torch.float32).unsqueeze(0))
            probability = float(torch.sigmoid(logit).item())
        if probability < self.threshold:
            return 0.0
        return float(
            np.clip(self.max_reserve * probability, 0.0, battery.capacity_mwh)
        )


def policy_registry(
    head: Optional[object] = None, mlp_checkpoint: Optional[str] = None
) -> dict[str, ReservePolicy]:
    policies: dict[str, ReservePolicy] = {
        "fixed0": FixedReserve(0.0, name="fixed0"),
        "fixed2": FixedReserve(2.0, name="fixed2"),
        "fixed4": FixedReserve(4.0, name="fixed4"),
        "fixed6": FixedReserve(6.0, name="fixed6"),
        "fixed8": FixedReserve(8.0, name="fixed8"),
        "soc_scaled": SOCScaledReserve(),
        "volatility": VolatilityReserve(),
        "evening": EveningReserve(),
        "risk_score": RiskScoreReserve(),
        "spike_guard": SpikeGuardReserve(),
    }
    if head is not None:
        policies["spike_head"] = SpikeHeadReserve(head=head)
    if mlp_checkpoint is not None:
        policies["mlp"] = MLPReserve(checkpoint=mlp_checkpoint)
    return policies
