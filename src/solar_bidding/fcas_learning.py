"""Joint energy/R6 forecasting and training-only SPO+ with shared solar model."""

import numpy as np
from solar_bidding.forecast import COLS, DirectRidge, feature_matrix
from solar_bidding.fcas import joint_spo_gradient


class JointForecaster:
    def __init__(self, frame, config, weights=None, alpha=None):
        self.config = config
        self.horizon = config["horizon"]
        self.train_end = config["train_days"] * 288
        self.calibration_end = self.train_end + config["calibration_days"] * 288
        self.base = DirectRidge(self.horizon, config["ridge_alpha"]).fit(
            frame, self.train_end
        )
        price_model = (
            self.base
            if alpha is None
            else DirectRidge(self.horizon, alpha).fit(frame, self.train_end)
        )
        coef = (
            price_model.model[-1]
            .coef_.reshape(self.horizon, 3, -1)[:, :2]
            .transpose(2, 0, 1)
        )
        intercept = price_model.model[-1].intercept_.reshape(self.horizon, 3)[:, :2][
            None
        ]
        self.initial_weights = np.concatenate([coef, intercept], axis=0)
        self.weights = (
            self.initial_weights.copy()
            if weights is None
            else np.asarray(weights).copy()
        )
        if (
            self.weights.shape != self.initial_weights.shape
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("Invalid joint weights")
        self.trace = []

    def design(self, frame, origins):
        scaled = self.base.model[0].transform(
            feature_matrix(frame, np.asarray(origins, dtype=int))
        )
        return np.c_[scaled, np.ones(len(scaled))]

    def raw_cube(self, frame, origins):
        origins = np.asarray(origins, dtype=int)
        prices = (
            self.design(frame, origins)
            @ self.weights.reshape(self.weights.shape[0], -1)
        ).reshape(len(origins), self.horizon, 2)
        solar = self.base.model.predict(feature_matrix(frame, origins)).reshape(
            len(origins), self.horizon, 3
        )[:, :, 2]
        return np.concatenate(
            [prices, np.clip(solar, 0, self.config["solar_capacity_mw"])[:, :, None]],
            axis=2,
        )

    def point_cube(self, frame, start, end):
        if start < self.calibration_end:
            raise ValueError("Prediction precedes calibration end")
        result = self.raw_cube(frame, np.arange(start, end))
        result[:, :, 0] = np.clip(
            result[:, :, 0], self.config["price_floor"], self.config["price_cap"]
        )
        result[:, :, 1] = np.clip(result[:, :, 1], 0, self.config["price_cap"])
        return result

    def paths(self, point, t, stamp, horizon):
        if t < self.calibration_end:
            raise ValueError("Decision precedes calibration")
        return point[None, :horizon].copy()


class JointEnsemble(JointForecaster):
    """Clock-matched, fully matured joint three-signal residuals; optional ECC-Q."""

    def __init__(self, frame, config, variant):
        super().__init__(frame, config)
        if variant not in ["fixed", "rolling", "ecc"]:
            raise ValueError("Unknown ensemble")
        self.frame = frame
        self.variant = variant
        self.cache = {}

    def paths(self, point, t, stamp, horizon):
        if t < self.calibration_end:
            raise ValueError("Immature calibration")
        end = self.calibration_end if self.variant == "fixed" else t
        earliest = (
            self.train_end
            if self.variant == "fixed"
            else max(self.train_end, t - self.config["rolling_error_days"] * 288)
        )
        stride = self.config["calibration_origin_stride"]
        first = (
            self.train_end + int(np.ceil((earliest - self.train_end) / stride)) * stride
        )
        origins = np.arange(first, end - self.horizon + 1, stride, dtype=int)
        missing = np.array([o for o in origins if int(o) not in self.cache], dtype=int)
        if len(missing):
            raw = self.raw_cube(self.frame, missing)
            # Match residual centering to the raw forecast before truncating the issued ensemble.
            actual = self.frame[COLS].to_numpy()[
                missing[:, None] + np.arange(self.horizon)
            ]
            self.cache.update({int(o): r for o, r in zip(missing, actual - raw)})
        minutes = np.array(
            [s.hour * 60 + s.minute for s in self.frame.timestamp.iloc[origins]]
        )
        clock = stamp.hour * 60 + stamp.minute
        distance = np.minimum(abs(minutes - clock), 1440 - abs(minutes - clock))
        chosen_pool = np.flatnonzero(distance <= self.config["clock_match_hours"] * 60)
        count = self.config["scenarios"]
        if len(chosen_pool) < count:
            chosen_pool = np.argsort(distance)[:count]
        origins = origins[chosen_pool]
        if len(origins) < count:
            raise ValueError("Insufficient mature joint residuals")
        bank = np.stack([self.cache[int(o)] for o in origins])
        chosen = np.random.default_rng(
            np.random.SeedSequence([self.config["seed"], int(t)])
        ).choice(len(origins), count, replace=False)
        errors = bank[chosen]
        if self.variant == "ecc":
            quantiles = np.quantile(bank, np.arange(1, count + 1) / (count + 1), axis=0)
            ranks = np.argsort(
                np.argsort(errors, axis=0, kind="stable"), axis=0, kind="stable"
            )
            errors = np.take_along_axis(quantiles, ranks, axis=0)
        # point is raw here, not an already truncated residual center.
        result = point[None, :horizon] + errors[:, :horizon]
        result[:, :, 0] = np.clip(
            result[:, :, 0], self.config["price_floor"], self.config["price_cap"]
        )
        result[:, :, 1] = np.clip(result[:, :, 1], 0, self.config["price_cap"])
        result[:, :, 2] = np.clip(result[:, :, 2], 0, self.config["solar_capacity_mw"])
        latest = int(origins.max() + self.horizon - 1)
        if latest >= t:
            raise AssertionError("Future calibration label")
        self.trace.append(
            dict(
                decision_index=int(t),
                latest_target_index=latest,
                pool_size=len(origins),
                variant=self.variant,
                price_min=float(result[:, :, 0].min()),
                price_max=float(result[:, :, 0].max()),
                reserve_price_min=float(result[:, :, 1].min()),
                reserve_price_max=float(result[:, :, 1].max()),
            )
        )
        return result

    def point_cube(self, frame, start, end):
        if start < self.calibration_end:
            raise ValueError("Prediction precedes calibration end")
        return self.raw_cube(frame, np.arange(start, end))


def train_joint_spo(frame, c, b, progress=None):
    model = JointForecaster(frame, c)
    end = c["train_days"] * 288
    h = c["horizon"]
    origins = np.arange(288, end - h + 1, c["training_origin_stride"])
    x = model.design(frame, origins)
    solar = model.raw_cube(frame, origins)[:, :, 2]
    truth = frame[COLS[:2]].to_numpy()[origins[:, None] + np.arange(h)]
    initial = model.initial_weights.copy()
    checkpoints = {"init": initial.copy()}
    logs = []
    teachers = {}
    terminal = float(frame.RRP.iloc[:end].median())
    lower = np.array([c["price_floor"], 0.0])
    upper = c["price_cap"]
    for lr in c["learning_rates"]:
        weights = initial.copy()
        m = np.zeros_like(weights)
        v = np.zeros_like(weights)
        step = 0
        rng = np.random.default_rng(c["seed"])
        for epoch in range(1, c["training_epochs"] + 1):
            for i in rng.permutation(len(origins)):
                energy = c["training_energy_contexts_mwh"][
                    (i + epoch - 1) % len(c["training_energy_contexts_mwh"])
                ]
                raw = np.einsum("f,fhc->hc", x[i], weights)
                guess = np.clip(raw, lower, upper)
                key = (int(i), energy)
                loss, g, teacher = joint_spo_gradient(
                    guess,
                    truth[i],
                    solar[i],
                    b,
                    energy,
                    terminal,
                    c["reserve_limit_mw"],
                    teachers.get(key),
                )
                teachers[key] = teacher
                gradient = (
                    x[i, :, None, None] * (g * ((raw > lower) & (raw < upper)))[None]
                )
                gradient += c["anchor_gradient_weight"] * (weights - initial)
                norm = float(np.linalg.norm(gradient))
                gradient *= min(1, c["gradient_clip_norm"] / max(norm, 1e-12))
                step += 1
                m = 0.9 * m + 0.1 * gradient
                v = 0.999 * v + 0.001 * gradient**2
                weights -= (
                    lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
                )
                logs.append(
                    dict(
                        learning_rate=lr,
                        epoch=epoch,
                        origin=int(origins[i]),
                        last_target_index=int(origins[i] + h - 1),
                        energy_context_mwh=energy,
                        spo_plus_loss_aud=loss,
                        gradient_norm_before_clip=norm,
                    )
                )
            if epoch in c["checkpoint_epochs"]:
                checkpoints[f"lr{lr:g}_epoch{epoch}"] = weights.copy()
            if progress:
                progress(
                    lr,
                    epoch,
                    float(
                        np.mean(
                            [
                                r["spo_plus_loss_aud"]
                                for r in logs
                                if r["learning_rate"] == lr and r["epoch"] == epoch
                            ]
                        )
                    ),
                )
    return (
        checkpoints,
        logs,
        dict(
            train_end=end,
            max_training_target_index=int((origins + h - 1).max()),
            training_origins=len(origins),
            teacher_contexts=len(teachers),
            features=initial.shape[0],
            price_channels=2,
            horizon=h,
            terminal_aud_mwh=terminal,
            reflected_costs_clipped=False,
            activation_prediction="zero nominal; robust full-interval physical guard",
            direct_rl=False,
        ),
    )
