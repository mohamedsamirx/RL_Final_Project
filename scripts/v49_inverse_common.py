"""Shared CVaR and supporting-hyperplane utilities for the V49 inverse tests.

The V49 inverse LPs use a concave continuation value

    V(E) = min_k (a_k * E + b_k)

represented by supporting hyperplanes.  A certificate is only valid if the
hyperplanes used by the forward LP are the same ones certified by the inverse
LP.  These helpers make that reconstruction explicit and testable.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

ALPHA = 0.20


def cvar_weights(payoffs: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """A deterministic CVaR subgradient at the worst-set boundary.

    For non-integer ``alpha * S`` the standard Rockafellar--Uryasev weights put
    ``1 / (alpha * S)`` on the floor(``alpha * S``) worst scenarios and the
    fractional remainder on the next one.
    """
    n = len(payoffs)
    order = np.argsort(payoffs)
    mass = alpha * n
    k = int(np.floor(mass))
    frac = mass - k
    w = np.zeros(n)
    if k:
        w[order[:k]] = 1.0 / mass
    if frac > 1e-12 and k < n:
        w[order[k]] = frac / mass
    return w


def cvar_value(payoffs: np.ndarray, alpha: float = ALPHA) -> float:
    """CVaR of ``payoffs``: the mean of the worst ``alpha`` fraction.

    This is the minimum of ``w . payoffs`` over the risk envelope
    ``W = {0 <= w_i <= 1/(alpha*S), sum_i w_i = 1}``.
    """
    n = len(payoffs)
    order = np.argsort(payoffs)
    mass = alpha * n
    k = int(np.floor(mass))
    frac = mass - k
    value = float(payoffs[order[:k]].sum())
    if frac > 1e-12 and k < n:
        value += frac * float(payoffs[order[k]])
    return value / mass


def cvar_subgradient_valid(
    weights: np.ndarray,
    payoffs: np.ndarray,
    alpha: float = ALPHA,
    tol: float = 1e-7,
) -> bool:
    """Check whether ``weights`` is a supergradient of lower-tail payoff CVaR.

    The risk envelope is ``W = {0 <= w_i <= 1/(alpha*S), sum_i w_i = 1}``.
    The CVaR payoff is the concave function ``min_{w in W} w . payoffs``; its
    superdifferential is the argmin set.  This is the condition required for the
    weights actually used in the inverse LP, not equality with an arbitrary
    deterministic selection of a minimizing weight vector.
    """
    n = len(payoffs)
    mass = alpha * n
    cap = 1.0 / mass
    if np.any(weights < -tol) or np.any(weights > cap + tol):
        return False
    if abs(float(weights.sum()) - 1.0) > tol:
        return False
    scale = max(1.0, abs(cvar_value(payoffs, alpha)))
    return abs(float(weights @ payoffs) - cvar_value(payoffs, alpha)) <= tol * scale


def cvar_projection(
    weights: np.ndarray,
    payoffs: np.ndarray,
    alpha: float = ALPHA,
    tol: float = 1e-9,
) -> np.ndarray | None:
    """L1-project ``weights`` onto the CVaR subdifferential at ``payoffs``.

    The projection is itself a valid subgradient.  It is used to stabilize the
    fixed-point iteration when the deterministic ``cvar_weights`` selection
    cycles between tied worst-set representations.
    """
    n = len(payoffs)
    mass = alpha * n
    cap = 1.0 / mass
    target = cvar_value(payoffs, alpha)
    # Variables: w (n), d (n).  Minimize sum d subject to
    # w in W, w.payoffs >= target - eps, and d >= |w - w0|.
    c = np.concatenate([np.zeros(n), np.ones(n)])
    rows = []
    rhs = []
    # sum w = 1
    row = np.zeros(2 * n)
    row[:n] = 1.0
    rows.append(row)
    rhs.append(1.0)
    # payoff target: w.payoffs <= target + eps
    row = np.zeros(2 * n)
    row[:n] = payoffs
    rows.append(row)
    rhs.append(target + 1e-9)
    # d >= w - w0  ->  w - d <= w0
    for i in range(n):
        row = np.zeros(2 * n)
        row[i] = 1.0
        row[n + i] = -1.0
        rows.append(row)
        rhs.append(float(weights[i]))
    # d >= w0 - w  ->  -w - d <= -w0
    for i in range(n):
        row = np.zeros(2 * n)
        row[i] = -1.0
        row[n + i] = -1.0
        rows.append(row)
        rhs.append(-float(weights[i]))
    bounds = [(0.0, cap)] * n + [(0.0, None)] * n
    res = linprog(
        c,
        A_ub=csr_matrix(np.asarray(rows)),
        b_ub=np.asarray(rhs),
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        return None
    w = np.asarray(res.x[:n], dtype=float)
    w = np.clip(w, 0.0, cap)
    total = float(w.sum())
    if total <= 0.0:
        return None
    w /= total
    if not cvar_subgradient_valid(w, payoffs, alpha, tol=1e-6):
        return None
    return w


def supporting_lines(
    points: np.ndarray,
    v_values: np.ndarray,
    post: np.ndarray,
    g_values: np.ndarray,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct the inverse LP's supporting hyperplanes.

    Each scenario occurrence has a supergradient ``g_s`` at post energy
    ``post_s`` and value ``V(post_s)``.  The supporting line is

        V(E) <= V(post_s) + g_s * (E - post_s).

    No flat left extension is added: a constant line at the minimum value
    would be below the nondecreasing value function to its right and would
    change the forward LP.
    """
    points = np.asarray(points, dtype=float)
    v_values = np.asarray(v_values, dtype=float)
    post = np.asarray(post, dtype=float)
    g_values = np.asarray(g_values, dtype=float)
    idx = np.array([int(np.argmin(np.abs(points - x))) for x in post])
    gaps = np.abs(points[idx] - post)
    if float(gaps.max(initial=0.0)) > tol:
        raise ValueError("post energy is not represented by a saved point")
    v_post = v_values[idx]
    slopes = g_values.astype(float, copy=True)
    intercepts = v_post - slopes * post
    return slopes, intercepts


def value_at(
    points: np.ndarray, slopes: np.ndarray, intercepts: np.ndarray
) -> np.ndarray:
    """Evaluate the hypograph value ``min_k(a_k E + b_k)`` at points."""
    points = np.asarray(points, dtype=float)
    slopes = np.asarray(slopes, dtype=float)
    intercepts = np.asarray(intercepts, dtype=float)
    return np.min(
        slopes[:, None] * points[None, :] + intercepts[:, None], axis=0
    )


def objective_from_payoffs(
    payoffs: np.ndarray, beta_cvar: float, alpha: float = ALPHA
) -> float:
    """Mean--CVaR objective ``mean(payoff) + beta * CVaR_payoff``."""
    return float(np.mean(payoffs)) + beta_cvar * cvar_value(payoffs, alpha)
