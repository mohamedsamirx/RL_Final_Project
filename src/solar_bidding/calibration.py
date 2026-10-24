"""Causally matured error banks and empirical-copula quantile ensembles."""

import numpy as np
from solar_bidding.forecast import COLS, feature_matrix
from solar_bidding.uncertainty import JointResidualBootstrap


def ensemble_crps(samples, truth):
    """Proper CRPS of the actual equally weighted issued empirical distribution."""
    samples = np.asarray(samples, dtype=float)
    truth = np.asarray(truth, dtype=float)
    return np.abs(samples - truth).mean(axis=0) - 0.5 * np.abs(
        samples[:, None] - samples[None, :]
    ).mean(axis=(0, 1))


class TracedFixedBootstrap(JointResidualBootstrap):
    def fit(self, frame, train_end, calibration_end):
        super().fit(frame, train_end, calibration_end)
        self.trace = []
        return self

    def paths(self, point, t, stamp, horizon=None):
        if t < self.calibration_end:
            raise ValueError("Scenario request precedes calibration end")
        paths, indices = super().paths(point, t, stamp, horizon)
        self.trace.append(
            {
                "decision_index": int(t),
                "pool_size": len(self.origins),
                "pool_max_origin": int(self.origins.max()),
                "latest_target_index": int(self.origins.max() + self.horizon - 1),
                "sample_max_origin": int(self.origins[indices].max()),
                "variant": "fixed",
            }
        )
        return paths, indices


class MaturedResidualEnsemble(JointResidualBootstrap):
    def __init__(self, *args, window_days=14, variant="rolling", **kwargs):
        super().__init__(*args, **kwargs)
        if variant not in ["rolling", "ecc"]:
            raise ValueError("Unknown rolling calibration variant")
        self.window_intervals = window_days * 288
        self.variant = variant

    def fit(self, frame, train_end, calibration_end):
        super().fit(frame, train_end, calibration_end)
        self._frame = frame
        self._cache = {
            int(o): error.copy() for o, error in zip(self.origins, self.residuals)
        }
        self.trace = []
        return self

    def pool(self, t, stamp):
        if t < self.calibration_end:
            raise ValueError("Scenario request precedes calibration end")
        earliest = max(self.train_end, t - self.window_intervals)
        first = (
            self.train_end
            + int(np.ceil((earliest - self.train_end) / self.stride)) * self.stride
        )
        origins = np.arange(first, t - self.horizon + 1, self.stride, dtype=int)
        if len(origins) < self.scenarios:
            raise ValueError("Too few mature residual paths")
        missing = np.asarray(
            [o for o in origins if int(o) not in self._cache], dtype=int
        )
        if len(missing):
            # Access targets only AFTER restricting origin+horizon <= decision t.
            predicted = self.model.model.predict(
                feature_matrix(self._frame, missing)
            ).reshape(len(missing), self.horizon, 3)
            predicted[:, :, 1:] = np.maximum(predicted[:, :, 1:], 0)
            predicted[:, :, 2] = np.clip(predicted[:, :, 2], 0, self.solar_capacity)
            actual = self._frame[COLS].to_numpy()[
                missing[:, None] + np.arange(self.horizon)
            ]
            residual = (actual - predicted)[:, :, [0, 2]]
            self._cache.update({int(o): error for o, error in zip(missing, residual)})
        stamps = self._frame.timestamp.iloc[origins]
        minutes = np.array([s.hour * 60 + s.minute for s in stamps])
        minute = stamp.hour * 60 + stamp.minute
        distance = np.abs(minutes - minute)
        distance = np.minimum(distance, 1440 - distance)
        selected = np.flatnonzero(distance <= self.clock_hours * 60)
        if len(selected) < self.scenarios:
            selected = np.argsort(distance)[: self.scenarios]
        origins = origins[selected]
        return origins, np.stack([self._cache[int(o)] for o in origins])

    def paths(self, point, t, stamp, horizon=None):
        horizon = self.horizon if horizon is None else horizon
        origins, bank = self.pool(t, stamp)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(t)]))
        chosen = rng.choice(len(origins), self.scenarios, replace=False)
        template = bank[chosen]
        residual = template.copy()
        if self.variant == "ecc":
            # ECC-Q: marginal quantiles i/(S+1), retaining template rank ordering.
            levels = np.arange(1, self.scenarios + 1) / (self.scenarios + 1)
            quantiles = np.quantile(bank, levels, axis=0, method="linear")
            ranks = np.argsort(
                np.argsort(template, axis=0, kind="stable"), axis=0, kind="stable"
            )
            residual = np.take_along_axis(quantiles, ranks, axis=0)
        result = point[None, :horizon] + residual[:, :horizon]
        result[:, :, 1] = np.clip(result[:, :, 1], 0, self.solar_capacity)
        latest = int(origins.max() + self.horizon - 1)
        if latest >= t:
            raise AssertionError("Immature target accessed")
        self.trace.append(
            {
                "decision_index": int(t),
                "pool_size": len(origins),
                "pool_max_origin": int(origins.max()),
                "latest_target_index": latest,
                "sample_max_origin": int(origins[chosen].max()),
                "variant": self.variant,
            }
        )
        return result, origins[chosen]
