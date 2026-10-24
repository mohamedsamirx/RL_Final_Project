"""Causal joint residual-path bootstrap, with disjoint forecast calibration."""

import numpy as np
import pandas as pd
from solar_bidding.forecast import COLS, DirectRidge, feature_matrix


class JointResidualBootstrap:
    def __init__(
        self,
        horizon=72,
        alpha=100.0,
        scenarios=8,
        seed=42,
        solar_capacity=20.0,
        stride=12,
        clock_hours=2,
    ):
        self.horizon = horizon
        self.alpha = alpha
        self.scenarios = scenarios
        self.seed = seed
        self.solar_capacity = solar_capacity
        self.stride = stride
        self.clock_hours = clock_hours

    def fit(self, frame, train_end, calibration_end):
        self.model = DirectRidge(self.horizon, self.alpha).fit(frame, train_end)
        origins = np.arange(train_end, calibration_end - self.horizon + 1, self.stride)
        if len(origins) < self.scenarios:
            raise ValueError("Too few complete calibration paths")
        forecast = self.model.model.predict(feature_matrix(frame, origins)).reshape(
            len(origins), self.horizon, 3
        )
        forecast[:, :, 1:] = np.maximum(forecast[:, :, 1:], 0)
        forecast[:, :, 2] = np.clip(forecast[:, :, 2], 0, self.solar_capacity)
        actual = frame[COLS].to_numpy()[origins[:, None] + np.arange(self.horizon)]
        self.residuals = (actual - forecast)[:, :, [0, 2]].copy()
        self.origins = origins
        self.calibration_end = calibration_end
        self.train_end = train_end
        stamps = pd.DatetimeIndex(frame.timestamp.iloc[origins])
        self.clock_minutes = (stamps.hour * 60 + stamps.minute).to_numpy()
        return self

    def point_cube(self, frame, start, end):
        if start < self.calibration_end:
            raise ValueError("Prediction overlaps calibration targets")
        forecasts = self.model.model.predict(
            feature_matrix(frame, np.arange(start, end))
        ).reshape(end - start, self.horizon, 3)[:, :, [0, 2]]
        forecasts[:, :, 1] = np.clip(forecasts[:, :, 1], 0, self.solar_capacity)
        return forecasts

    def indices(self, t, stamp):
        minute = stamp.hour * 60 + stamp.minute
        distance = np.abs(self.clock_minutes - minute)
        distance = np.minimum(distance, 1440 - distance)
        candidates = np.flatnonzero(distance <= self.clock_hours * 60)
        if len(candidates) < self.scenarios:
            candidates = np.argsort(distance)[: self.scenarios]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(t)]))
        return rng.choice(candidates, size=self.scenarios, replace=False)

    def paths(self, point, t, stamp, horizon=None):
        horizon = self.horizon if horizon is None else horizon
        indices = self.indices(t, stamp)
        result = point[None, :horizon, :] + self.residuals[indices, :horizon, :]
        result[:, :, 1] = np.clip(result[:, :, 1], 0, self.solar_capacity)
        return result, indices
