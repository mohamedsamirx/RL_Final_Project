"""Direct multi-horizon ridge forecasts trained strictly before evaluation."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLS = ["RRP", "RAISE6SECRRP", "solar_mw"]
LAGS = (1, 2, 3, 12, 288)


def features(frame, t):
    if t < max(LAGS):
        raise ValueError("Insufficient past data")
    history = frame[COLS].iloc[[t - lag for lag in LAGS]].to_numpy().ravel()
    stamp = frame.timestamp.iloc[t]
    phase = 2 * np.pi * (stamp.hour * 60 + stamp.minute) / 1440
    return np.r_[history, np.sin(phase), np.cos(phase), stamp.dayofweek / 6]


def feature_matrix(frame, origins):
    """Vectorized version of features, with exactly the same causal lag ordering."""
    origins = np.asarray(origins, dtype=int)
    if len(origins) == 0 or origins.min() < max(LAGS):
        raise ValueError("Insufficient past data")
    values = frame[COLS].to_numpy()
    history = values[origins[:, None] - np.asarray(LAGS)].reshape(len(origins), -1)
    stamps = pd.DatetimeIndex(frame.timestamp.iloc[origins])
    phase = 2 * np.pi * (stamps.hour * 60 + stamps.minute) / 1440
    return np.column_stack(
        [history, np.sin(phase), np.cos(phase), stamps.dayofweek / 6]
    )


class DirectRidge:
    def __init__(self, horizon, alpha=100.0):
        self.horizon = horizon
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, frame, end):
        origins = np.arange(max(LAGS), end - self.horizon + 1)
        if not len(origins):
            raise ValueError("Training window too short")
        x = feature_matrix(frame, origins)
        y = (
            frame[COLS]
            .to_numpy()[origins[:, None] + np.arange(self.horizon)]
            .reshape(len(origins), -1)
        )
        self.model.fit(x, y)
        self.fit_end = end
        return self

    def predict(self, frame, t, horizon):
        if t < self.fit_end:
            raise ValueError("Prediction overlaps training targets")
        result = (
            self.model.predict(features(frame, t).reshape(1, -1))[0]
            .reshape(self.horizon, 3)[:horizon]
            .copy()
        )
        result[:, 1:] = np.maximum(result[:, 1:], 0)
        return result


def persistence(frame, t, horizon):
    return np.tile(frame[COLS].iloc[t - 1].to_numpy(), (horizon, 1))


def seasonal(frame, t, horizon):
    # Cap horizon at one day, so every referenced interval is strictly in the past.
    if horizon > 288 or t < 288:
        raise ValueError("Invalid seasonal horizon")
    return frame[COLS].iloc[t - 288 : t - 288 + horizon].to_numpy().copy()
