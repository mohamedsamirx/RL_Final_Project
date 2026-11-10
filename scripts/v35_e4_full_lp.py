"""V35 E4: does the adaptive-cap gap survive charging and CVaR?

Reduced full LP: three discharge bands, three charge bands, three scenarios,
two states.  Decisions are d_b (discharge) and c_b (charge).  The post-energy is

    E'_s = E - (dt/eta_d) M^d_s d + eta_c dt M^c_s c.

The target is generated under the shield with a linear continuation V0.  The
inverse test asks whether one common concave V makes the target optimal in the
unshielded problem.  Because the unshielded action set is a 2B-dimensional
polytope, the diagnostic uses the finite candidate set of all 0/qmax discharge
and charge patterns plus the target.  A gap over this subset is a genuine
certificate; feasibility over the subset is only a diagnostic (a larger set
could still break it).

Two target regimes:
  - mean: beta_cvar = 0;
  - CVaR: beta_cvar > 0, with a linear V0 and CVaR epigraph.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from v35_common import _concavity_rows, build_masks

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def post_energy(
    q: np.ndarray,
    energy: float,
    masks_d: np.ndarray,
    masks_c: np.ndarray,
    *,
    dt: float = 1.0,
    eta_d: float = 0.95,
    eta_c: float = 0.95,
) -> np.ndarray:
    b = masks_d.shape[1]
    d = q[:b]
    c = q[b:]
    return energy - (dt / eta_d) * (masks_d @ d) + (eta_c * dt) * (masks_c @ c)


def effective_coeff(
    prices: np.ndarray,
    masks_d: np.ndarray,
    masks_c: np.ndarray,
    weights: np.ndarray,
    slope: float,
    *,
    dt: float = 1.0,
    eta_d: float = 0.95,
    eta_c: float = 0.95,
) -> np.ndarray:
    b = masks_d.shape[1]
    cash_d = (weights[:, None] * masks_d * prices[:, None]).sum(axis=0)
    cash_c = (weights[:, None] * masks_c * prices[:, None]).sum(axis=0)
    out = np.zeros(2 * b)
    out[:b] = cash_d - slope * (dt / eta_d) * (masks_d.T @ weights)
    out[b:] = -cash_c + slope * (eta_c * dt) * (masks_c.T @ weights)
    return out


def target_mean(
    energy: float,
    effective: np.ndarray,
    shield_rows: list[np.ndarray],
    shield_rhs: list[float],
    masks_d: np.ndarray,
    masks_c: np.ndarray,
    qmax: float,
    cap_energy: float,
    *,
    dt: float = 1.0,
    eta_d: float = 0.95,
    eta_c: float = 0.95,
) -> np.ndarray:
    b = masks_d.shape[1]
    n = 2 * b
    rows = [np.asarray(row, dtype=float) for row in shield_rows]
    rhs = [float(x) for x in shield_rhs]
    # power sums
    row = np.zeros(n)
    row[:b] = 1.0
    rows.append(row)
    rhs.append(qmax)
    row = np.zeros(n)
    row[b:] = 1.0
    rows.append(row)
    rhs.append(qmax)
    # energy capacity and nonnegativity in every scenario
    for s in range(len(masks_d)):
        row = np.zeros(n)
        row[:b] = -(dt / eta_d) * masks_d[s]
        row[b:] = eta_c * dt * masks_c[s]
        rows.append(row.copy())
        rhs.append(cap_energy - energy)
        rows.append(-row.copy())
        rhs.append(energy)
    res = linprog(
        -effective,
        A_ub=np.array(rows),
        b_ub=np.array(rhs),
        bounds=[(0.0, qmax)] * n,
        method="highs",
    )
    if not res.success:
        return np.zeros(n)
    q = np.maximum(res.x, 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def target_cvar(
    energy: float,
    prices: np.ndarray,
    masks_d: np.ndarray,
    masks_c: np.ndarray,
    weights: np.ndarray,
    slope: float,
    shield_rows: list[np.ndarray],
    shield_rhs: list[float],
    qmax: float,
    cap_energy: float,
    beta: float,
    alpha: float,
    *,
    dt: float = 1.0,
    eta_d: float = 0.95,
    eta_c: float = 0.95,
    charge_max: float | None = None,
) -> np.ndarray:
    b = masks_d.shape[1]
    n_scen = len(prices)
    n = 2 * b
    n_vars = n + n_scen + 1 + n_scen
    z0 = n
    zeta = n + n_scen
    u0 = zeta + 1
    c_obj = np.zeros(n_vars)
    for s in range(n_scen):
        c_obj[:b] += weights[s] * masks_d[s] * prices[s]
        c_obj[b:n] -= weights[s] * masks_c[s] * prices[s]
        c_obj[z0 + s] = weights[s]
    c_obj[zeta] = -beta
    c_obj[u0:] = -beta / (alpha * n_scen)

    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for row, val in zip(shield_rows, shield_rhs):
        full = np.zeros(n_vars)
        full[:n] = row
        rows.append(full)
        rhs.append(float(val))
    row = np.zeros(n_vars)
    row[:b] = 1.0
    rows.append(row)
    rhs.append(qmax)
    row = np.zeros(n_vars)
    row[b:n] = 1.0
    rows.append(row)
    rhs.append(qmax)
    for s in range(n_scen):
        row = np.zeros(n_vars)
        row[:b] = -(dt / eta_d) * masks_d[s]
        row[b:n] = eta_c * dt * masks_c[s]
        rows.append(row.copy())
        rhs.append(cap_energy - energy)
        rows.append(-row.copy())
        rhs.append(energy)
    # z_s <= slope * (E - M_d d + eta_c dt M_c c)
    for s in range(n_scen):
        row = np.zeros(n_vars)
        row[:b] = slope * (dt / eta_d) * masks_d[s]
        row[b:n] = -slope * eta_c * dt * masks_c[s]
        row[z0 + s] = 1.0
        rows.append(row)
        rhs.append(slope * energy)
    # u_s >= -(cash_s + z_s) - zeta  <=>  -cash_s - z_s - zeta - u_s <= 0
    for s in range(n_scen):
        row = np.zeros(n_vars)
        row[:b] = -masks_d[s] * prices[s]
        row[b:n] = masks_c[s] * prices[s]
        row[z0 + s] = -1.0
        row[zeta] = -1.0
        row[u0 + s] = -1.0
        rows.append(row)
        rhs.append(0.0)
    res = linprog(
        -c_obj,
        A_ub=np.array(rows),
        b_ub=np.array(rhs),
        bounds=[(0.0, qmax)] * n
        + [(None, None)] * n_scen
        + [(None, None)]
        + [(0.0, None)] * n_scen,
        method="highs",
    )
    if not res.success:
        return np.zeros(n)
    q = np.maximum(res.x[:n], 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def candidate_actions(b: int, qmax: float) -> list[np.ndarray]:
    out = []
    for d_bits in itertools.product([0.0, qmax], repeat=b):
        d = np.array(d_bits)
        if d.sum() > qmax + 1e-9:
            continue
        for c_bits in itertools.product([0.0, qmax], repeat=b):
            c = np.array(c_bits)
            if c.sum() > qmax + 1e-9:
                continue
            out.append(np.concatenate([d, c]))
    return out


def feasible_actions(
    states: list[dict],
    actions: list[list[np.ndarray]],
    coeff: np.ndarray,
    post,
    *,
    monotone: bool = True,
) -> tuple[bool, float | None]:
    """Common concave V over the finite candidate actions, mean objective."""
    keys: dict[float, int] = {}
    raw: list[float] = []
    target_idx: list[list[int]] = []
    alt_idx: list[list[list[int]]] = []
    weights = np.asarray(
        [1.0 / len(post(states[0]["q"], states[0]["energy"]))]
        * len(post(states[0]["q"], states[0]["energy"]))
    )

    def index(v: float) -> int:
        key = round(float(v), 7)
        if key not in keys:
            keys[key] = len(raw)
            raw.append(key)
        return keys[key]

    for state in states:
        target_idx.append([index(v) for v in post(state["q"], state["energy"])])
        alt = [
            [index(v) for v in post(q, state["energy"])] for q in actions[len(alt_idx)]
        ]
        alt_idx.append(alt)
    points = np.array(sorted(raw), dtype=float)
    remap = {round(float(p), 7): j for j, p in enumerate(points)}
    target_idx = [[remap[round(raw[k], 7)] for k in row] for row in target_idx]
    alt_idx = [
        [[remap[round(raw[k], 7)] for k in row] for row in alt] for alt in alt_idx
    ]
    p = len(points)
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for i, state in enumerate(states):
        qr = state["q"]
        for k, q in enumerate(actions[i]):
            row = np.zeros(2 * p)
            for s in range(len(weights)):
                row[alt_idx[i][k][s]] += weights[s]
                row[target_idx[i][s]] -= weights[s]
            a_ub.append(row)
            b_ub.append(-float(np.dot(coeff, q - qr)))
    conc_rows, conc_rhs = _concavity_rows(points)
    a_ub.extend(conc_rows)
    b_ub.extend(conc_rhs)
    bounds = [(None, None)] * (2 * p)
    for j in range(p, 2 * p):
        bounds[j] = (0.0, None) if monotone else (None, None)
    res = linprog(
        np.zeros(2 * p),
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=bounds,
        method="highs",
    )
    return bool(res.success), None


def regret_actions(
    states: list[dict],
    actions: list[list[np.ndarray]],
    coeff: np.ndarray,
    post,
    *,
    monotone: bool = True,
) -> float | None:
    """Minimum maximum regret over the finite candidate actions."""
    keys: dict[float, int] = {}
    raw: list[float] = []

    def index(v: float) -> int:
        key = round(float(v), 7)
        if key not in keys:
            keys[key] = len(raw)
            raw.append(key)
        return keys[key]

    n_scen = len(post(states[0]["q"], states[0]["energy"]))
    weights = np.ones(n_scen) / n_scen
    target_idx: list[list[int]] = []
    alt_idx: list[list[list[int]]] = []
    for i, state in enumerate(states):
        target_idx.append([index(v) for v in post(state["q"], state["energy"])])
        alt_idx.append(
            [[index(v) for v in post(q, state["energy"])] for q in actions[i]]
        )
    points = np.array(sorted(raw), dtype=float)
    remap = {round(float(p), 7): j for j, p in enumerate(points)}
    target_idx = [[remap[round(raw[k], 7)] for k in row] for row in target_idx]
    alt_idx = [
        [[remap[round(raw[k], 7)] for k in row] for row in alt] for alt in alt_idx
    ]
    p = len(points)
    n_states = len(states)
    n_vars = 2 * p + n_states + 1
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for i, state in enumerate(states):
        qr = state["q"]
        for k, q in enumerate(actions[i]):
            row = np.zeros(n_vars)
            for s in range(n_scen):
                row[alt_idx[i][k][s]] += weights[s]
                row[target_idx[i][s]] -= weights[s]
            row[2 * p + i] = -1.0
            a_ub.append(row)
            b_ub.append(-float(np.dot(coeff, q - qr)))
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
    bounds = [(None, None)] * n_vars
    bounds[-1] = (0.0, None)
    for i in range(n_states):
        bounds[2 * p + i] = (0.0, None)
    for j in range(p, 2 * p):
        bounds[j] = (0.0, None) if monotone else (None, None)
    res = linprog(
        c, A_ub=np.array(a_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs"
    )
    return float(res.x[-1]) if res.success else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261119)
    B, S = 3, 3
    qmax, cap_energy = 5.0, 20.0
    eta_d = eta_c = 0.95
    rows_out = []

    for family in ("standard", "charge_active"):
        for trial in range(args.trials):
            bands = np.sort(rng.uniform(50.0, 500.0, B))
            if family == "charge_active":
                prices = np.array(
                    [-40.0, 0.5 * (bands[0] + bands[-1]), bands[-1] + 250.0]
                )
                slope = float(rng.uniform(250.0, 700.0))
            else:
                prices = np.sort(
                    rng.uniform(max(20.0, bands[0] - 30.0), bands[-1] + 300.0, S)
                )
                slope = float(rng.uniform(0.0, 1.2 * float(np.max(bands))))
            weights = rng.dirichlet(np.ones(S))
            masks_d = build_masks(prices, bands)
            masks_c = (prices[:, None] <= bands[None, :]).astype(float)
            energies = [6.0, 15.0]
            effective = effective_coeff(
                prices, masks_d, masks_c, weights, slope, eta_d=eta_d, eta_c=eta_c
            )
            cash_d = (weights[:, None] * masks_d * prices[:, None]).sum(axis=0)
            cash_c = (weights[:, None] * masks_c * prices[:, None]).sum(axis=0)
            cash_coeff = np.concatenate([cash_d, -cash_c])
            # Adaptive cap on all but the top discharge band, active only at high E.
            cap = float(rng.uniform(0.0, 3.0))
            cap_row = np.zeros(2 * B)
            cap_row[: B - 1] = 1.0
            targets = []
            for energy in energies:
                shield_rows = [cap_row] if energy > 10.0 else []
                shield_rhs = [cap] if energy > 10.0 else []
                targets.append(
                    target_mean(
                        energy,
                        effective,
                        shield_rows,
                        shield_rhs,
                        masks_d,
                        masks_c,
                        qmax,
                        cap_energy,
                        eta_d=eta_d,
                        eta_c=eta_c,
                    )
                )
            if all(np.allclose(targets[0], q) for q in targets[1:]):
                continue
            if all(np.max(q) < 1e-8 for q in targets):
                continue

            states = [
                dict(energy=float(e), q=np.asarray(q))
                for e, q in zip(energies, targets)
            ]
            base_actions = candidate_actions(B, qmax)
            actions = []
            for state in states:
                e = state["energy"]
                keep = []
                for q in base_actions:
                    ep = post_energy(q, e, masks_d, masks_c, eta_d=eta_d, eta_c=eta_c)
                    if np.any(ep < -1e-8) or np.any(ep > cap_energy + 1e-8):
                        continue
                    if q[:B].sum() > qmax + 1e-9 or q[B:].sum() > qmax + 1e-9:
                        continue
                    keep.append(q)
                if not any(np.allclose(state["q"], q) for q in keep):
                    keep.append(state["q"])
                actions.append(keep)
            def post(q, e):
                return post_energy(q, e, masks_d, masks_c, eta_d=eta_d, eta_c=eta_c)
            feasible_mean, _ = feasible_actions(
                states,
                actions,
                cash_coeff,
                post,
                monotone=True,
            )
            regret = None
            if not feasible_mean:
                regret = regret_actions(
                    states, actions, cash_coeff, post, monotone=True
                )
            gap = bool((not feasible_mean) and regret is not None and regret > 1e-3)
            rows_out.append(
                dict(
                    family=family,
                    trial=trial,
                    gap=gap,
                    regret=regret,
                    charge_total=[float(np.sum(q[B:])) for q in targets],
                    bands=bands.tolist(),
                    prices=prices.tolist(),
                    weights=weights.tolist(),
                    cap=cap,
                    slope=slope,
                    targets=[q.tolist() for q in targets],
                )
            )

    frame = pd.DataFrame(rows_out)
    frame.to_csv(OUT / "v35_e4_full_lp.csv", index=False)
    summary = (
        frame.groupby("family")
        .agg(
            cells=("gap", "size"),
            gaps=("gap", "sum"),
            gap_fraction=("gap", "mean"),
            median_regret=("regret", "median"),
        )
        .reset_index()
    )
    payload = dict(
        trials=args.trials,
        summary=summary.to_dict("records"),
        cells=len(frame),
        gaps=int(frame.gap.sum()) if len(frame) else 0,
        gap_fraction=float(frame.gap.mean()) if len(frame) else None,
        note=(
            "Reduced full LP with charging and a 0/qmax candidate set. The "
            "inverse test is a sufficient certificate over the candidate set; "
            "feasibility over the subset is only a diagnostic."
        ),
    )
    (OUT / "v35_e4_full_lp.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
