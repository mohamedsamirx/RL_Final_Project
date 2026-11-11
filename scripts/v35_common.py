"""V35 shared structural tools.

Correct finite-dimensional inverse problem:

    given target bids q_i at states E_i, does there exist one concave value V
    such that every q_i is optimal in the unshielded feasible set?

The test collects **all** post-energy points produced by the targets and by
every alternative vertex, puts a value V_p and a supergradient g_p at each
point, enforces concavity on the sorted point set, and checks the exact support
inequalities.  This is exact over the vertex set: a linear objective plus a
concave V is concave, so its maximum over a polytope is attained at a vertex.

The earlier V32/V33 implementation only carried values at the target points and
linearised the alternative post-energy with a coefficient, which is not a
concavity test.  The analytic V33 certificate is independent of that code; the
numerical V33/V34 scans are re-run here with the corrected LP.

Used by:
  - v35_e1_band_gap.py
  - v35_e2_fixed_ladder.py
  - v35_e3_general_ladder.py
  - v35_e4_full_lp.py
  - v35_e6_pear.py
  - v35_e7_minimal_shield.py
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np
from scipy.optimize import linprog


def energies(q: np.ndarray, e: float, masks: np.ndarray, dt: float = 1.0, eta: float = 1.0) -> np.ndarray:
    """Post-dispatch energy in every scenario."""
    return e - (dt / eta) * (masks @ q)


def simplex_vertices(n: int, qmax: float) -> list[np.ndarray]:
    """Vertices of {q >= 0, sum(q) <= qmax}."""
    out = [np.zeros(n)]
    for i in range(n):
        q = np.zeros(n)
        q[i] = qmax
        out.append(q)
    return out


def _constraint_vertices(
    rows: Sequence[np.ndarray],
    rhs: Sequence[float],
    n: int,
    qmax: float,
    tol: float = 1e-8,
) -> list[np.ndarray]:
    """Enumerate vertices of a bounded polytope in R^n by active-set combinations.

    Practical for n <= 7; used only for the small fixed/general ladder scans.
    """
    constraints: list[tuple[np.ndarray, float]] = []
    for i in range(n):
        row_lo = np.zeros(n)
        row_lo[i] = -1.0
        constraints.append((row_lo, 0.0))  # -q_i <= 0  <=>  q_i >= 0
        row_hi = np.zeros(n)
        row_hi[i] = 1.0
        constraints.append((row_hi, qmax))
    for row, b in zip(rows, rhs):
        constraints.append((np.asarray(row, dtype=float), float(b)))

    points: list[np.ndarray] = []
    for combo in itertools.combinations(range(len(constraints)), n):
        matrix = np.vstack([constraints[i][0] for i in combo])
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        try:
            q = np.linalg.solve(matrix, np.array([constraints[i][1] for i in combo]))
        except np.linalg.LinAlgError:
            continue
        if np.any(q < -tol):
            continue
        feasible = True
        for row, b in constraints:
            if float(np.dot(row, q)) > b + tol:
                feasible = False
                break
        if not feasible:
            continue
        q = np.clip(q, 0.0, qmax)
        if q.sum() > qmax + tol:
            continue
        if not any(np.allclose(q, point, atol=tol) for point in points):
            points.append(q)
    return points


def prefix_ladder_vertices(
    n: int,
    energy: float,
    reserves: Sequence[float],
    qmax: float,
) -> list[np.ndarray]:
    """Vertices of the fixed prefix ladder {sum_{b<=k} q_b <= E - R_k, q>=0}."""
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    prefix = np.zeros(n)
    for k, reserve in enumerate(reserves):
        prefix[k] = 1.0
        if k == n - 1:
            break
        rows.append(prefix.copy())
        rhs.append(float(max(0.0, energy - reserve)))
    rows.append(np.ones(n))
    rhs.append(qmax)
    return _constraint_vertices(rows, rhs, n, qmax)


def general_ladder_vertices(
    H: np.ndarray,
    energy: float,
    reserves: Sequence[float],
    qmax: float,
) -> list[np.ndarray]:
    """Vertices of {H q <= E - R, q>=0, sum(q)<=qmax}."""
    rhs = [float(max(0.0, energy - r)) for r in reserves]
    rows = [H[i] for i in range(H.shape[0])] + [np.ones(H.shape[1])]
    rhs = rhs + [qmax]
    return _constraint_vertices(rows, rhs, H.shape[1], qmax)


def target_linear(
    coeff: np.ndarray,
    rows: Sequence[np.ndarray],
    rhs: Sequence[float],
    qmax: float,
) -> np.ndarray:
    """Maximize coeff·q over the shield; a linear continuation is folded in."""
    n = len(coeff)
    res = linprog(
        -np.asarray(coeff, dtype=float),
        A_ub=np.asarray(rows, dtype=float) if rows else None,
        b_ub=np.asarray(rhs, dtype=float) if rhs else None,
        bounds=[(0.0, qmax)] * n,
        method="highs",
    )
    if not res.success:
        return np.zeros(n)
    q = np.maximum(res.x, 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def target_linear_effective(
    coeff: np.ndarray,
    masks: np.ndarray,
    weights: np.ndarray,
    slope: float,
    rows: Sequence[np.ndarray],
    rhs: Sequence[float],
    qmax: float,
    *,
    tiebreak: bool = False,
) -> np.ndarray:
    """Target for V0(E)=slope*E under the shield.

    With ``tiebreak=True``, among all targets with exactly the optimal linear
    objective, choose the one with the most discharge in the highest bands.
    This removes the solver's arbitrary choice when several high bands have
    identical expected revenue (the V33 construction needs the high state to
    use the highest band, not an equivalent lower one).
    """
    effective = np.asarray(coeff, dtype=float) - slope * (masks.T @ weights)
    if not tiebreak:
        return target_linear(effective, rows, rhs, qmax)

    n = len(effective)
    res = linprog(
        -effective,
        A_ub=np.asarray(rows, dtype=float) if rows else None,
        b_ub=np.asarray(rhs, dtype=float) if rhs else None,
        bounds=[(0.0, qmax)] * n,
        method="highs",
    )
    if not res.success:
        return np.zeros(n)
    optimum = float(np.dot(effective, res.x))
    full_rows = list(rows) + [effective, -effective]
    full_rhs = list(rhs) + [optimum, -optimum]
    lex = np.arange(n, dtype=float)
    res2 = linprog(
        -lex,
        A_ub=np.asarray(full_rows, dtype=float),
        b_ub=np.asarray(full_rhs, dtype=float),
        bounds=[(0.0, qmax)] * n,
        method="highs",
    )
    q = res2.x if res2.success else res.x
    q = np.maximum(q, 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def target_concave(
    prices: np.ndarray,
    masks: np.ndarray,
    weights: np.ndarray,
    energy: float,
    slopes: Sequence[float],
    intercepts: Sequence[float],
    rows: Sequence[np.ndarray],
    rhs: Sequence[float],
    qmax: float,
    *,
    tiebreak: bool = False,
) -> np.ndarray:
    """Target for a concave piecewise-linear V0 = min_k (a_k E + b_k).

    Variables are q (n) and z_s (S).  The hypograph constraints
    z_s <= a_k (E - M_s q) + b_k make z_s the value of V0 at the post-energy.
    """
    prices = np.asarray(prices, dtype=float)
    masks = np.asarray(masks, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = masks.shape[1]
    n_scen = len(prices)
    n_vars = n + n_scen
    c_obj = np.zeros(n_vars)
    for s in range(n_scen):
        c_obj[:n] += weights[s] * masks[s] * prices[s]
        c_obj[n + s] = weights[s]

    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for row, b in zip(rows, rhs):
        full = np.zeros(n_vars)
        full[:n] = row
        a_ub.append(full)
        b_ub.append(float(b))
    for s in range(n_scen):
        for a, b in zip(slopes, intercepts):
            row = np.zeros(n_vars)
            row[:n] = float(a) * masks[s]
            row[n + s] = 1.0
            a_ub.append(row)
            b_ub.append(float(a) * energy + float(b))

    bounds = [(0.0, qmax)] * n + [(None, None)] * n_scen
    res = linprog(
        -c_obj,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        return np.zeros(n)
    if not tiebreak:
        q = res.x[:n]
        q = np.maximum(q, 0.0)
        q[np.abs(q) < 1e-9] = 0.0
        return q

    optimum = float(np.dot(c_obj, res.x))
    a_ub.append(c_obj)
    b_ub.append(optimum)
    a_ub.append(-c_obj)
    b_ub.append(-optimum)
    lex = np.zeros(n_vars)
    lex[:n] = np.arange(n, dtype=float)
    res2 = linprog(
        -lex,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=bounds,
        method="highs",
    )
    q = res2.x[:n] if res2.success else res.x[:n]
    q = np.maximum(q, 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def _point_set(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
) -> tuple[np.ndarray, list[list[int]], list[list[list[int]]]]:
    """Collect every target and alternative post-energy point.

    Returns sorted unique energies, target indices [state][scenario], and
    alternative indices [state][alternative][scenario].
    """
    keys: dict[float, int] = {}
    raw: list[float] = []

    def index(value: float) -> int:
        key = round(float(value), 7)
        if key not in keys:
            keys[key] = len(raw)
            raw.append(key)
        return keys[key]

    target_idx: list[list[int]] = []
    alt_idx: list[list[list[int]]] = []
    for i, state in enumerate(states):
        target = energies(np.asarray(state["q"]), float(state["energy"]), masks)
        target_idx.append([index(v) for v in target])
        alt_idx.append([])
        for q in vertices_per_state[i]:
            e = energies(np.asarray(q), float(state["energy"]), masks)
            alt_idx[i].append([index(v) for v in e])

    points = np.array(sorted(raw), dtype=float)
    remap = {round(float(p), 7): j for j, p in enumerate(points)}
    target_idx = [[remap[round(float(raw[k]), 7)] for k in row] for row in target_idx]
    alt_idx = [
        [[remap[round(float(raw[k]), 7)] for k in row] for row in alt]
        for alt in alt_idx
    ]
    return points, target_idx, alt_idx


def _concavity_rows(points: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
    """Adjacent concavity and nonincreasing slopes on a sorted point set."""
    p = len(points)
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for k in range(p - 1):
        delta = float(points[k + 1] - points[k])
        # V_{k+1} <= V_k + g_k delta
        row = np.zeros(2 * p)
        row[k + 1] = 1.0
        row[k] = -1.0
        row[p + k] = -delta
        rows.append(row)
        rhs.append(0.0)
        # V_k <= V_{k+1} + g_{k+1} (-delta)  <=>  V_k - V_{k+1} + g_{k+1} delta <= 0
        row = np.zeros(2 * p)
        row[k] = 1.0
        row[k + 1] = -1.0
        row[p + k + 1] = delta
        rows.append(row)
        rhs.append(0.0)
        # g_{k+1} <= g_k
        row = np.zeros(2 * p)
        row[p + k + 1] = 1.0
        row[p + k] = -1.0
        rows.append(row)
        rhs.append(0.0)
    return rows, rhs


def feasible(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    *,
    g_bounds: tuple[float | None, float | None] | None = None,
    monotone: bool = False,
    value_bounds: tuple[float | None, float | None] | None = None,
    tol: float = 0.0,
) -> bool:
    """Is there one common concave V that makes every target optimal?"""
    points, target_idx, alt_idx = _point_set(states, vertices_per_state, masks)
    p = len(points)
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []

    # Support inequalities at every unshielded alternative vertex.
    for i, state in enumerate(states):
        qr = np.asarray(state["q"], dtype=float)
        for k, q in enumerate(vertices_per_state[i]):
            q = np.asarray(q, dtype=float)
            row = np.zeros(2 * p)
            for s in range(len(prices)):
                row[alt_idx[i][k][s]] += weights[s]
                row[target_idx[i][s]] -= weights[s]
            a_ub.append(row)
            b_ub.append(-float(np.dot(state["c"], q - qr)) + tol)

    conc_rows, conc_rhs = _concavity_rows(points)
    a_ub.extend(conc_rows)
    b_ub.extend(float(x) + tol for x in conc_rhs)

    bounds: list[tuple[float | None, float | None]] = [(None, None)] * (2 * p)
    if value_bounds is not None:
        lo, hi = value_bounds
        for index in range(p):
            bounds[index] = (lo, hi)
    for index in range(p, 2 * p):
        if monotone:
            lo = 0.0 if g_bounds is None else max(0.0, g_bounds[0] or 0.0)
            hi = None if g_bounds is None else g_bounds[1]
            bounds[index] = (lo, hi)
        elif g_bounds is not None:
            bounds[index] = g_bounds

    res = linprog(
        np.zeros(2 * p),
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=bounds,
        method="highs",
    )
    return bool(res.success)


def feasible_exact(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    *,
    g_bounds: tuple[float | None, float | None] | None = None,
    monotone: bool = False,
    value_bounds: tuple[float | None, float | None] | None = None,
    dt: float = 1.0,
    eta: float = 1.0,
    tol: float = 1e-6,
) -> bool:
    """Exact KKT/normal-cone representability test for a concave value.

    For each state i, the target q_i is optimal in the unshielded polytope Q_i
    iff there is a supergradient g_i of V at the target post-energy vector such
    that

        (c - (dt/eta) M^T W g_i) . (q - q_i) <= 0   for all q in Q_i.

    The expression is linear in q, so checking the vertices of Q_i is exact.
    Concavity of the piecewise-linear V is enforced on the finite point set.

    This is strictly stronger than the vertex-value comparison in ``feasible``:
    the latter checks necessary global value inequalities but does not require a
    consistent supergradient at the target.
    """
    points, target_idx, alt_idx = _point_set(states, vertices_per_state, masks)
    p = len(points)
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []

    # Concavity: V_p <= V_q + g_q (e_p - e_q).
    conc_rows, conc_rhs = _concavity_rows(points)
    a_ub.extend(conc_rows)
    b_ub.extend(float(x) + tol for x in conc_rhs)

    # Normal-cone / supergradient optimality at every state.
    for i, state in enumerate(states):
        qr = np.asarray(state["q"], dtype=float)
        for q in vertices_per_state[i]:
            q = np.asarray(q, dtype=float)
            row = np.zeros(2 * p)
            for s in range(len(prices)):
                coeff = -(dt / eta) * weights[s] * float(masks[s] @ (q - qr))
                row[p + target_idx[i][s]] += coeff
            a_ub.append(row)
            b_ub.append(-float(np.dot(state["c"], q - qr)) + tol)

    bounds: list[tuple[float | None, float | None]] = [(None, None)] * (2 * p)
    if value_bounds is not None:
        lo, hi = value_bounds
        for index in range(p):
            bounds[index] = (lo, hi)
    for index in range(p, 2 * p):
        if monotone:
            lo = 0.0 if g_bounds is None else max(0.0, g_bounds[0] or 0.0)
            hi = None if g_bounds is None else g_bounds[1]
            bounds[index] = (lo, hi)
        elif g_bounds is not None:
            bounds[index] = g_bounds

    res = linprog(
        np.zeros(2 * p),
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=bounds,
        method="highs",
    )
    return bool(res.success)


def feasible_exact_occ(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    *,
    monotone: bool = False,
    dt: float = 1.0,
    eta: float = 1.0,
    tol: float = 1e-6,
    slack_tol: float = 1e-4,
) -> bool:
    """Nonsmooth-exact KKT test with one supergradient per occurrence.

    Distinct state-scenario occurrences at the same post-energy may select
    different members of the superdifferential of the same concave value.  The
    common value is enforced by supporting-hyperplane inequalities for every
    occurrence against every distinct energy point.  The test returns True only
    if the occurrence-specific Phase-I slack is at most ``slack_tol``.
    """
    slack = exact_slack_occ(
        states, vertices_per_state, masks, prices, weights,
        monotone=monotone, dt=dt, eta=eta, tol=0.0,
    )
    return bool(
        slack["success"]
        and slack["slack"] is not None
        and slack["slack"] <= slack_tol
    )


def capped_simplex_vertices(
    n: int,
    qmax: float,
    capped_indices: Sequence[int],
    level_mw: float,
) -> list[np.ndarray]:
    """Vertices of {q>=0, sum(q)<=qmax, sum_{i in C} q_i <= level_mw}.

    For 0 < level_mw < qmax the vertices are the zero bid, level_mw e_i
    for i in C, qmax e_j for j not in C, and level_mw e_i +
    (qmax-level_mw) e_j for i in C, j not in C.  This includes the fractional
    cap-active bids that filtering the unrestricted simplex misses.
    """
    capped = sorted(set(int(i) for i in capped_indices))
    uncapped = [i for i in range(n) if i not in set(capped)]
    level = float(min(max(level_mw, 0.0), qmax))
    out: list[np.ndarray] = [np.zeros(n)]
    if level > 1e-12:
        for i in capped:
            v = np.zeros(n)
            v[i] = level
            out.append(v)
    if qmax - level > 1e-12:
        for j in uncapped:
            v = np.zeros(n)
            v[j] = qmax
            out.append(v)
        for i in capped:
            for j in uncapped:
                v = np.zeros(n)
                v[i] = level
                v[j] = qmax - level
                out.append(v)
    else:
        # Nonbinding cap: every simplex vertex is feasible, including the
        # uncapped bands.  The 0 < L < Q branch above omits them at L=Q.
        for j in uncapped:
            v = np.zeros(n)
            v[j] = qmax
            out.append(v)
    unique: list[np.ndarray] = []
    for v in out:
        if not any(np.allclose(v, r, atol=1e-9) for r in unique):
            unique.append(v)
    return unique


def normal_cone_slack(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    *,
    monotone: bool = True,
    dt: float = 1.0,
    eta: float = 1.0,
) -> dict:
    """Exact normal-cone test using only target post-energy support points.

    For a concave value V, a supergradient g at the target gives

        J(q) - J(q*) <= (c - (dt/eta) M^T W g) . (q - q*).

    The maximum of the right-hand side over the constrained polytope is a
    linear program.  The inverse feasibility problem is linear in V and g at
    the target occurrences only; the alternative bids enter solely through the
    linearized normal-cone inequality.  This is the correct separation test;
    it does not evaluate V at the adversary's post-energy.
    """
    n_scen = len(prices)
    target_energy: list[list[float]] = []
    target_occ: list[list[int]] = []
    raw: list[float] = []
    for i, state in enumerate(states):
        e = energies(np.asarray(state["q"], dtype=float), float(state["energy"]), masks, dt, eta)
        target_energy.append([float(x) for x in e])
        target_occ.append([])
        for value in e:
            target_occ[i].append(len(raw))
            raw.append(float(value))
    distinct = np.array(sorted(set(round(x, 9) for x in raw)), dtype=float)
    point_index = {round(float(x), 9): j for j, x in enumerate(distinct)}
    occ_point = np.array([point_index[round(x, 9)] for x in raw], dtype=int)
    n_points = len(distinct)
    n_occ = len(raw)
    n_vars = n_points + n_occ + 1
    t_index = n_vars - 1
    rows: list[dict[int, float]] = []
    rhs: list[float] = []
    # Supporting hyperplanes among target post-energy points.
    for o, e_o in enumerate(raw):
        for p, e_p in enumerate(distinct):
            if p == occ_point[o]:
                continue
            rows.append({
                p: 1.0,
                int(occ_point[o]): -1.0,
                n_points + o: -(e_p - e_o),
                t_index: -1.0,
            })
            rhs.append(0.0)
    # Normal-cone inequalities at every constrained vertex.
    for i, state in enumerate(states):
        qr = np.asarray(state["q"], dtype=float)
        for q in vertices_per_state[i]:
            q = np.asarray(q, dtype=float)
            row: dict[int, float] = {t_index: -1.0}
            for s in range(n_scen):
                coeff = weights[s] * float(
                    energies(q, float(state["energy"]), masks, dt, eta)[s]
                    - target_energy[i][s]
                )
                if abs(coeff) > 1e-15:
                    row[n_points + target_occ[i][s]] = (
                        row.get(n_points + target_occ[i][s], 0.0) + coeff
                    )
            rows.append(row)
            rhs.append(-float(np.dot(state["c"], q - qr)))
    from scipy.sparse import csr_matrix
    data: list[float] = []
    row_idx: list[int] = []
    col_idx: list[int] = []
    for i, row in enumerate(rows):
        for j, value in row.items():
            if abs(value) > 1e-15:
                row_idx.append(i)
                col_idx.append(j)
                data.append(value)
    matrix = csr_matrix((data, (row_idx, col_idx)), shape=(len(rows), n_vars))
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_points
    bounds.extend([(0.0 if monotone else None, None)] * n_occ)
    bounds.append((0.0, None))
    objective = np.zeros(n_vars)
    objective[t_index] = 1.0
    res = linprog(
        objective,
        A_ub=matrix,
        b_ub=np.array(rhs),
        bounds=bounds,
        method="highs",
    )
    payload = dict(
        success=bool(res.success),
        slack=float(res.x[t_index]) if res.success else None,
        message=str(res.message),
    )
    if res.success:
        payload["v_values"] = res.x[:n_points].tolist()
        payload["g_values"] = res.x[n_points : n_points + n_occ].tolist()
        payload["points"] = distinct.tolist()
        payload["target_energy"] = target_energy
    return payload


def exact_slack_occ(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    *,
    monotone: bool = False,
    dt: float = 1.0,
    eta: float = 1.0,
    tol: float = 0.0,
    return_solution: bool = False,
) -> dict:
    """Occurrence-specific Phase-I slack.

    Minimizes t subject to all supporting-hyperplane and normal-cone
    inequalities with a uniform slack t.  t=0 is exact representability;
    t>0 quantifies the violation in the same occurrence-specific system used by
    ``feasible_exact_occ``.
    """
    n_scen = len(prices)
    occurrence_energy: list[float] = []
    target_occ: list[list[int]] = []
    for i, state in enumerate(states):
        target = energies(np.asarray(state["q"], dtype=float), float(state["energy"]), masks, dt, eta)
        target_occ.append([])
        for value in target:
            target_occ[i].append(len(occurrence_energy))
            occurrence_energy.append(float(value))
        for q in vertices_per_state[i]:
            e = energies(np.asarray(q, dtype=float), float(state["energy"]), masks, dt, eta)
            for value in e:
                occurrence_energy.append(float(value))

    distinct = np.array(sorted(set(round(x, 9) for x in occurrence_energy)), dtype=float)
    point_index = {round(float(x), 9): j for j, x in enumerate(distinct)}
    occ_point = np.array([point_index[round(x, 9)] for x in occurrence_energy], dtype=int)
    n_points = len(distinct)
    n_occ = len(occurrence_energy)
    n_vars = n_points + n_occ + 1
    t_index = n_vars - 1

    rows: list[dict[int, float]] = []
    rhs: list[float] = []
    for o, e_o in enumerate(occurrence_energy):
        for p, e_p in enumerate(distinct):
            if p == occ_point[o]:
                continue
            rows.append({p: 1.0, int(occ_point[o]): -1.0, n_points + o: -(e_p - e_o), t_index: -1.0})
            rhs.append(0.0)
    for i, state in enumerate(states):
        qr = np.asarray(state["q"], dtype=float)
        for q in vertices_per_state[i]:
            q = np.asarray(q, dtype=float)
            row: dict[int, float] = {}
            for s in range(n_scen):
                coeff = -(dt / eta) * weights[s] * float(masks[s] @ (q - qr))
                o = target_occ[i][s]
                row[n_points + o] = row.get(n_points + o, 0.0) + coeff
            row[t_index] = -1.0
            rows.append(row)
            rhs.append(-float(np.dot(state["c"], q - qr)) + tol)

    from scipy.sparse import csr_matrix
    data: list[float] = []
    row_idx: list[int] = []
    col_idx: list[int] = []
    for i, row in enumerate(rows):
        for j, value in row.items():
            if abs(value) > 1e-15:
                row_idx.append(i)
                col_idx.append(j)
                data.append(value)
    matrix = csr_matrix((data, (row_idx, col_idx)), shape=(len(rows), n_vars))
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_points
    bounds.extend([(0.0 if monotone else None, None)] * n_occ)
    bounds.append((0.0, None))
    c = np.zeros(n_vars)
    c[t_index] = 1.0
    res = linprog(c, A_ub=matrix, b_ub=np.array(rhs), bounds=bounds, method="highs")
    payload = dict(
        success=bool(res.success),
        slack=float(res.x[t_index]) if res.success else None,
        message=str(res.message),
    )
    if return_solution and res.success:
        payload["v_values"] = res.x[:n_points].tolist()
        payload["g_values"] = res.x[n_points : n_points + n_occ].tolist()
        payload["points"] = distinct.tolist()
        payload["target_g"] = [
            [float(res.x[n_points + target_occ[i][s]]) for s in range(n_scen)]
            for i in range(len(states))
        ]
    return payload


def exact_slack(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    *,
    monotone: bool = False,
    dt: float = 1.0,
    eta: float = 1.0,
) -> dict:
    """Minimum uniform normal-cone violation over common concave V.

    Minimizes t subject to
        (c - (dt/eta) M^T W g_i) . (q - q_i) <= t
    for every state and unshielded vertex q, plus concavity.  t=0 is exact
    representability; t>0 quantifies the KKT violation.
    """
    points, target_idx, _alt_idx = _point_set(states, vertices_per_state, masks)
    p = len(points)
    n_vars = 2 * p + 1
    t_index = n_vars - 1
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    conc_rows, conc_rhs = _concavity_rows(points)
    for row in conc_rows:
        full = np.zeros(n_vars)
        full[: 2 * p] = row
        a_ub.append(full)
    b_ub.extend(conc_rhs)
    for i, state in enumerate(states):
        qr = np.asarray(state["q"], dtype=float)
        for q in vertices_per_state[i]:
            q = np.asarray(q, dtype=float)
            row = np.zeros(n_vars)
            for s in range(len(prices)):
                coeff = -(dt / eta) * weights[s] * float(masks[s] @ (q - qr))
                row[p + target_idx[i][s]] += coeff
            row[t_index] = -1.0
            a_ub.append(row)
            b_ub.append(-float(np.dot(state["c"], q - qr)))
    c = np.zeros(n_vars)
    c[t_index] = 1.0
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_vars
    bounds[t_index] = (0.0, None)
    for j in range(p, 2 * p):
        bounds[j] = (0.0, None) if monotone else (None, None)
    res = linprog(c, A_ub=np.array(a_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
    return dict(
        success=bool(res.success),
        slack=float(res.x[t_index]) if res.success else None,
        message=str(res.message),
    )


def max_regret_occ(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    *,
    monotone: bool = False,
    dt: float = 1.0,
    eta: float = 1.0,
) -> dict:
    """Occurrence-specific minimum worst-case objective regret.

    For a common concave value with one supergradient per state-scenario
    occurrence, minimize the maximum linearized regret over the alternative
    vertices.  The linearization is an upper bound on the true regret for any
    concave value, so the LP value is an upper bound on the true minimax
    regret; a direct alternative gives a lower bound.  When they coincide the
    bound is tight.
    """
    n_scen = len(prices)
    occurrence_energy: list[float] = []
    target_occ: list[list[int]] = []
    for i, state in enumerate(states):
        target = energies(np.asarray(state["q"], dtype=float), float(state["energy"]), masks, dt, eta)
        target_occ.append([])
        for value in target:
            target_occ[i].append(len(occurrence_energy))
            occurrence_energy.append(float(value))
        for q in vertices_per_state[i]:
            e = energies(np.asarray(q, dtype=float), float(state["energy"]), masks, dt, eta)
            for value in e:
                occurrence_energy.append(float(value))

    distinct = np.array(sorted(set(round(x, 9) for x in occurrence_energy)), dtype=float)
    point_index = {round(float(x), 9): j for j, x in enumerate(distinct)}
    occ_point = np.array([point_index[round(x, 9)] for x in occurrence_energy], dtype=int)
    n_points = len(distinct)
    n_occ = len(occurrence_energy)
    n_vars = n_points + n_occ + 1
    t_index = n_vars - 1

    rows: list[dict[int, float]] = []
    rhs: list[float] = []
    for o, e_o in enumerate(occurrence_energy):
        for p, e_p in enumerate(distinct):
            if p == occ_point[o]:
                continue
            rows.append(
                {
                    p: 1.0,
                    int(occ_point[o]): -1.0,
                    n_points + o: -(e_p - e_o),
                }
            )
            rhs.append(0.0)
    for i, state in enumerate(states):
        qr = np.asarray(state["q"], dtype=float)
        for q in vertices_per_state[i]:
            q = np.asarray(q, dtype=float)
            row: dict[int, float] = {t_index: -1.0}
            for s in range(n_scen):
                # d(post-energy) = -(dt/eta) * M_s . (q - qr)
                coeff = -(dt / eta) * weights[s] * float(masks[s] @ (q - qr))
                if abs(coeff) > 1e-15:
                    o = target_occ[i][s]
                    row[n_points + o] = row.get(n_points + o, 0.0) + coeff
            rows.append(row)
            rhs.append(-float(np.dot(state["c"], q - qr)))

    from scipy.sparse import csr_matrix
    data: list[float] = []
    row_idx: list[int] = []
    col_idx: list[int] = []
    for i, row in enumerate(rows):
        for j, value in row.items():
            if abs(value) > 1e-15:
                row_idx.append(i)
                col_idx.append(j)
                data.append(value)
    matrix = csr_matrix((data, (row_idx, col_idx)), shape=(len(rows), n_vars))
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_points
    bounds.extend([(0.0 if monotone else None, None)] * n_occ)
    bounds.append((0.0, None))
    objective = np.zeros(n_vars)
    objective[t_index] = 1.0
    res = linprog(
        objective,
        A_ub=matrix,
        b_ub=np.array(rhs),
        bounds=bounds,
        method="highs",
    )
    return dict(
        success=bool(res.success),
        max_regret=float(res.x[t_index]) if res.success else None,
        message=str(res.message),
    )


def best_max_regret(
    states: Sequence[dict],
    vertices_per_state: Sequence[Sequence[np.ndarray]],
    masks: np.ndarray,
    prices: np.ndarray,
    weights: np.ndarray,
    *,
    monotone: bool = False,
    g_bounds: tuple[float | None, float | None] | None = None,
    tol: float = 0.0,
) -> dict:
    """Minimum over common concave V of the maximum per-state objective regret."""
    points, target_idx, alt_idx = _point_set(states, vertices_per_state, masks)
    p = len(points)
    n_states = len(states)
    n_vars = 2 * p + n_states + 1
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []

    for i, state in enumerate(states):
        qr = np.asarray(state["q"], dtype=float)
        for k, q in enumerate(vertices_per_state[i]):
            q = np.asarray(q, dtype=float)
            row = np.zeros(n_vars)
            for s in range(len(prices)):
                row[alt_idx[i][k][s]] += weights[s]
                row[target_idx[i][s]] -= weights[s]
            row[2 * p + i] = -1.0
            a_ub.append(row)
            b_ub.append(-float(np.dot(state["c"], q - qr)) + tol)
        row = np.zeros(n_vars)
        row[2 * p + i] = 1.0
        row[-1] = -1.0
        a_ub.append(row)
        b_ub.append(0.0)

    conc_rows, conc_rhs = _concavity_rows(points)
    for row in conc_rows:
        full = np.zeros(n_vars)
        full[: 2 * p] = row
        a_ub.append(full)
    b_ub.extend(conc_rhs)

    c = np.zeros(n_vars)
    c[-1] = 1.0
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_vars
    bounds[-1] = (0.0, None)
    for i in range(n_states):
        bounds[2 * p + i] = (0.0, None)
    for index in range(p, 2 * p):
        if monotone:
            lo = 0.0 if g_bounds is None else max(0.0, g_bounds[0] or 0.0)
            hi = None if g_bounds is None else g_bounds[1]
            bounds[index] = (lo, hi)
        elif g_bounds is not None:
            bounds[index] = g_bounds

    res = linprog(
        c,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        return {"success": False, "message": res.message, "best_max_regret": None}
    return {
        "success": True,
        "best_max_regret": float(res.x[-1]),
        "state_regrets": [float(x) for x in res.x[2 * p : 2 * p + n_states]],
        "points": points.tolist(),
        "v_values": [float(x) for x in res.x[:p]],
        "slopes": [float(x) for x in res.x[p : 2 * p]],
    }


def absolute_cap_rows(
    n: int,
    cap_bands: Sequence[int],
    cap: float,
) -> tuple[np.ndarray, float]:
    row = np.zeros(n)
    for b in cap_bands:
        row[b] = 1.0
    return row, float(cap)


def prefix_rows(n: int, energy: float, reserves: Sequence[float]) -> tuple[list[np.ndarray], list[float]]:
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    prefix = np.zeros(n)
    for k, reserve in enumerate(reserves):
        if k == n - 1:
            break
        prefix[k] = 1.0
        rows.append(prefix.copy())
        rhs.append(float(max(0.0, energy - reserve)))
    return rows, rhs


def random_price_grid(rng: np.random.Generator, n: int, low: float = 20.0, high: float = 900.0) -> np.ndarray:
    return np.sort(rng.uniform(low, high, n))


def random_scenarios(rng: np.random.Generator, n_scen: int, low: float, high: float) -> np.ndarray:
    return np.sort(rng.uniform(low, high, n_scen))


def dirichlet_weights(rng: np.random.Generator, n_scen: int) -> np.ndarray:
    return rng.dirichlet(np.ones(n_scen))


def build_masks(prices: np.ndarray, bands: np.ndarray) -> np.ndarray:
    return (prices[:, None] >= bands[None, :]).astype(float)
