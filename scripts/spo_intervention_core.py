"""Matched output-coordinate / clipping-gradient training interventions."""
import numpy as np


def physical_gradient(x, raw, cost_gradient, weights, initial, rule, lower, upper, anchor):
    mask = (raw > lower) & (raw < upper)
    if rule == "exact_clip":
        direction = cost_gradient * mask
    elif rule == "straight_through":
        direction = cost_gradient
    else:
        raise ValueError("Unknown gradient rule")
    gradient = x[:, None, None] * direction[None]
    gradient += anchor * (weights - initial)
    return gradient, mask


class CoordinateAdam:
    def __init__(self, initial, scale):
        self.initial = np.asarray(initial).copy()
        self.scale = np.asarray(scale, dtype=float)
        if self.scale.shape != (2,) or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("Invalid output-coordinate scale")
        self.delta = np.zeros_like(self.initial)
        self.m = np.zeros_like(self.initial)
        self.v = np.zeros_like(self.initial)
        self.step = 0

    @property
    def weights(self):
        return self.initial + self.scale * self.delta

    def update(self, gradient, rate, clip_norm):
        # The SAME physical-space norm clipping precedes the coordinate change.
        # The regularized objective is also expressed in physical coefficients.
        norm = float(np.linalg.norm(gradient))
        clipped = gradient * min(1.0, clip_norm / max(norm, 1e-12))
        coordinate = clipped * self.scale
        before = self.weights
        self.step += 1
        self.m = .9 * self.m + .1 * coordinate
        self.v = .999 * self.v + .001 * coordinate ** 2
        self.delta -= rate * (self.m / (1 - .9 ** self.step)) / (np.sqrt(self.v / (1 - .999 ** self.step)) + 1e-8)
        physical_update = self.weights - before
        return norm, float(np.linalg.norm(coordinate)), physical_update
