"""Horizonwise SPO+ price learning with black-box MILP oracles.

Realized prices appear only as offline training labels. Prediction and reflected
auxiliary oracle costs are different objects: only predictions are market-clipped.
"""

import numpy as np
from solar_bidding.forecast import DirectRidge, feature_matrix
from solar_bidding.model import DT
from solar_bidding.scenario import solve_scenarios


class PointCostForecaster:
    def __init__(self, frame, config, price_weights=None, price_alpha=None):
        self.config = config
        self.horizon = config["horizon"]
        self.train_end = config["train_days"] * 288
        self.calibration_end = self.train_end + config["calibration_days"] * 288
        self.base = DirectRidge(self.horizon, config["ridge_alpha"]).fit(
            frame, self.train_end
        )
        self.model = self.base.model
        price_model = (
            self.base
            if price_alpha is None or price_alpha == config["ridge_alpha"]
            else DirectRidge(self.horizon, price_alpha).fit(frame, self.train_end)
        )
        np.testing.assert_allclose(price_model.model[0].mean_, self.model[0].mean_)
        self.initial_weights = np.r_[
            price_model.model[-1].coef_[0::3].T,
            price_model.model[-1].intercept_[None, 0::3],
        ]
        self.weights = (
            self.initial_weights.copy()
            if price_weights is None
            else np.asarray(price_weights, dtype=float).copy()
        )
        if self.weights.shape != self.initial_weights.shape:
            raise ValueError("Invalid predictor weight shape")
        self.trace = []

    def design(self, frame, origins):
        x = self.model[0].transform(
            feature_matrix(frame, np.asarray(origins, dtype=int))
        )
        return np.c_[x, np.ones(len(x))]

    def raw_solar(self, frame, origins):
        result = self.model.predict(
            feature_matrix(frame, np.asarray(origins, dtype=int))
        ).reshape(len(origins), self.horizon, 3)
        return np.clip(result[:, :, 2], 0, self.config["solar_capacity_mw"])

    def point_cube(self, frame, start, end):
        if start < self.calibration_end:
            raise ValueError("Online forecast overlaps pre-calibration period")
        origins = np.arange(start, end)
        prices = np.clip(
            self.design(frame, origins) @ self.weights,
            self.config["price_floor"],
            self.config["price_cap"],
        )
        return np.stack([prices, self.raw_solar(frame, origins)], axis=2)

    def paths(self, point, t, stamp, horizon=None):
        if t < self.calibration_end:
            raise ValueError("Online decision precedes calibration")
        h = self.horizon if horizon is None else horizon
        return point[None, :h].copy(), np.array([0])


def plan_cost(prices, solar, controls, b, terminal):
    c, d, f, e, _ = np.asarray(controls).T
    return float(
        DT
        * np.sum(
            (prices + b.degradation_aud_mwh) * c
            + (b.degradation_aud_mwh - prices) * d
            + prices * solar * f
        )
        - terminal * e[-1]
    )


def spo_plus_loss_gradient(
    prediction, truth, solar, b, energy, terminal, true_controls=None
):
    """Subgradient in price space for a fixed feasible set and linear cost map."""
    prediction, truth, solar = map(
        lambda x: np.asarray(x, dtype=float), (prediction, truth, solar)
    )
    if true_controls is None:
        true_controls = solve_scenarios(
            b, energy, np.stack([truth, solar], axis=1)[None], terminal
        ).controls
    reflected = 2 * prediction - truth
    # Reflected costs are not forecasts; clipping them would change the SPO+ oracle.
    adversary = solve_scenarios(
        b, energy, np.stack([reflected, solar], axis=1)[None], terminal
    ).controls
    loss = (
        -plan_cost(reflected, solar, adversary, b, terminal)
        + 2 * plan_cost(prediction, solar, true_controls, b, terminal)
        - plan_cost(truth, solar, true_controls, b, terminal)
    )
    c, d, f, _, _ = true_controls.T
    ca, da, fa, _, _ = adversary.T
    gradient = 2 * DT * ((c - d + solar * f) - (ca - da + solar * fa))
    return loss, gradient, true_controls


def train_spo(frame, config, b, progress=None):
    base = PointCostForecaster(frame, config)
    train_end = base.train_end
    h = base.horizon
    origins = np.arange(288, train_end - h + 1, config["training_origin_stride"])
    if not len(origins) or (origins + h > train_end).any():
        raise ValueError("Invalid training horizon boundary")
    x = base.design(frame, origins)
    solar = base.raw_solar(frame, origins)
    truth = frame.RRP.to_numpy()[origins[:, None] + np.arange(h)]
    terminal = float(frame.RRP.iloc[:train_end].median())
    initial = base.initial_weights
    checkpoints = {"init": initial.copy()}
    logs = []
    teacher_cache = {}
    energy_contexts = config["training_energy_contexts_mwh"]
    beta1 = 0.9
    beta2 = 0.999
    for lr in config["learning_rates"]:
        weights = initial.copy()
        moment = np.zeros_like(weights)
        variance = np.zeros_like(weights)
        step = 0
        rng = np.random.default_rng(config["seed"])
        for epoch in range(1, config["training_epochs"] + 1):
            for index in rng.permutation(len(origins)):
                energy = float(
                    energy_contexts[(int(index) + epoch - 1) % len(energy_contexts)]
                )
                key = (int(index), energy)
                if key not in teacher_cache:
                    teacher_cache[key] = solve_scenarios(
                        b,
                        energy,
                        np.stack([truth[index], solar[index]], axis=1)[None],
                        terminal,
                    ).controls
                raw = x[index] @ weights
                pred = np.clip(raw, config["price_floor"], config["price_cap"])
                loss, price_gradient, _ = spo_plus_loss_gradient(
                    pred,
                    truth[index],
                    solar[index],
                    b,
                    energy,
                    terminal,
                    teacher_cache[key],
                )
                mask = (raw > config["price_floor"]) & (raw < config["price_cap"])
                gradient = np.outer(x[index], price_gradient * mask) + config[
                    "anchor_gradient_weight"
                ] * (weights - initial)
                norm = float(np.linalg.norm(gradient))
                limit = config["gradient_clip_norm"]
                if norm > limit:
                    gradient *= limit / norm
                step += 1
                moment = beta1 * moment + (1 - beta1) * gradient
                variance = beta2 * variance + (1 - beta2) * gradient**2
                weights -= (
                    lr
                    * (moment / (1 - beta1**step))
                    / (np.sqrt(variance / (1 - beta2**step)) + 1e-8)
                )
                if not np.isfinite(weights).all():
                    raise ValueError("Nonfinite SPO+ weights")
                logs.append(
                    {
                        "learning_rate": lr,
                        "epoch": epoch,
                        "origin": int(origins[index]),
                        "last_target_index": int(origins[index] + h - 1),
                        "energy_context_mwh": energy,
                        "spo_plus_loss_aud": float(loss),
                        "gradient_norm_before_clip": norm,
                        "price_prediction_clip_fraction": float((~mask).mean()),
                    }
                )
            if epoch in config["checkpoint_epochs"]:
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
    metadata = {
        "train_end": train_end,
        "max_training_target_index": int((origins + h - 1).max()),
        "training_origins": len(origins),
        "teacher_context_oracles": len(teacher_cache),
        "terminal_aud_mwh": terminal,
        "feature_count_with_bias": initial.shape[0],
        "price_horizon": h,
        "price_forecasts_bounded": True,
        "auxiliary_reflected_costs_clipped": False,
        "optimizer": "NumPy Adam; one sample per update",
        "global_optimum_claim": False,
    }
    return checkpoints, logs, metadata


class MarketBoundedScenarios:
    """Truncate the complete raw scenario forecast, not its residual-building cost."""

    def __init__(self, base, config):
        self.base = base
        self.config = config
        self.train_end = base.train_end
        self.calibration_end = base.calibration_end
        self.horizon = base.horizon
        self.trace = base.trace

    def point_cube(self, frame, start, end):
        return self.base.point_cube(frame, start, end)

    def paths(self, point, t, stamp, horizon=None):
        paths, indices = self.base.paths(point, t, stamp, horizon)
        raw = paths[:, :, 0].copy()
        paths[:, :, 0] = np.clip(
            raw, self.config["price_floor"], self.config["price_cap"]
        )
        self.trace[-1].update(
            {
                "raw_price_min": float(raw.min()),
                "raw_price_max": float(raw.max()),
                "bounded_price_min": float(paths[:, :, 0].min()),
                "bounded_price_max": float(paths[:, :, 0].max()),
                "support_clipped_fraction": float((raw != paths[:, :, 0]).mean()),
            }
        )
        return paths, indices
