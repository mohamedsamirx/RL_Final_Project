"""V35 E9: full CVaR inverse test for the adaptive-cap shield.

The E4 inverse test was mean-objective.  This script tests the actual CVaR
objective.  For a target generated under CVaR and the shield, the target's CVaR
is a constant C_i.  The inverse LP asks whether there is one concave V and CVaR
epigraph variables such that every unshielded candidate q has

    CVaR_alpha(loss(q)) <= C_i,

where loss_s(q) = -cash_s(q) - V(e_s(q)).  The CVaR epigraph is

    zeta + 1/(alpha S) sum_s u_s <= C_i,
    u_s >= loss_s(q) - zeta,  u_s >= 0.

This is linear in V, zeta and u, so the test is an LP.  Infeasibility is a
genuine CVaR representability gap; feasibility is a diagnostic over the finite
candidate set (a larger set could still break it).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from v35_common import _concavity_rows, build_masks
from v35_e4_full_lp import (
    candidate_actions,
    post_energy,
    target_cvar,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v35"


def cvar_loss(losses: np.ndarray, alpha: float) -> float:
    losses = np.sort(np.asarray(losses, dtype=float))[::-1]
    count = max(1, int(np.ceil(alpha * len(losses))))
    return float(losses[:count].mean())


def cvarr_inverse(
    states: list[dict],
    actions: list[list[np.ndarray]],
    cash_by_scenario: np.ndarray,
    post,
    target_cvar_values: list[float],
    alpha: float,
    *,
    monotone: bool = True,
) -> tuple[bool, str]:
    """Is there one concave V making every candidate's CVaR <= the target CVaR?"""
    n_scen = cash_by_scenario.shape[0]

    keys: dict[float, int] = {}
    raw: list[float] = []

    def index(v: float) -> int:
        key = round(float(v), 7)
        if key not in keys:
            keys[key] = len(raw)
            raw.append(key)
        return keys[key]

    target_idx: list[list[int]] = []
    alt_idx: list[list[list[int]]] = []
    for i, state in enumerate(states):
        target_idx.append([index(v) for v in post(state["q"], state["energy"])])
        alt_idx.append([[index(v) for v in post(q, state["energy"])] for q in actions[i]])
    points = np.array(sorted(raw), dtype=float)
    remap = {round(float(p), 7): j for j, p in enumerate(points)}
    target_idx = [[remap[round(raw[k], 7)] for k in row] for row in target_idx]
    alt_idx = [[[remap[round(raw[k], 7)] for k in row] for row in alt] for alt in alt_idx]

    p = len(points)
    n_states = len(states)
    n_candidates = [len(a) for a in actions]
    # Variables: V(p), g(p), then for each state-candidate: zeta, u_s...
    offsets = []
    n_vars = 2 * p
    for i in range(n_states):
        for _ in range(n_candidates[i]):
            offsets.append(n_vars)
            n_vars += 1 + n_scen
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []

    # Concavity.
    conc_rows, conc_rhs = _concavity_rows(points)
    for row in conc_rows:
        full = np.zeros(n_vars)
        full[: 2 * p] = row
        a_ub.append(full)
    b_ub.extend(conc_rhs)

    # CVaR epigraph for every candidate.
    for i, state in enumerate(states):
        for k, q in enumerate(actions[i]):
            base = offsets[sum(n_candidates[:i]) + k]
            zeta = base
            u = base + 1
            # zeta + 1/(alpha S) sum u <= C_i
            row = np.zeros(n_vars)
            row[zeta] = 1.0
            row[u : u + n_scen] = 1.0 / (alpha * n_scen)
            a_ub.append(row)
            b_ub.append(float(target_cvar_values[i]))
            # u_s >= -cash_s(q) - V(e_s(q)) - zeta
            for s in range(n_scen):
                row = np.zeros(n_vars)
                row[u + s] = 1.0
                row[zeta] = 1.0
                row[alt_idx[i][k][s]] += 1.0
                a_ub.append(row)
                b_ub.append(-float(cash_by_scenario[s] @ q))

    c = np.zeros(n_vars)
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_vars
    for j in range(p, 2 * p):
        bounds[j] = (0.0, None) if monotone else (None, None)
    for base in offsets:
        bounds[base] = (None, None)
        for s in range(n_scen):
            bounds[base + 1 + s] = (0.0, None)

    res = linprog(
        c,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=bounds,
        method="highs",
    )
    return bool(res.success), str(res.message)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261121)
    B, S = 3, 3
    qmax, cap_energy = 5.0, 20.0
    eta_d = eta_c = 0.95
    alpha = 0.2
    beta = 0.5
    rows = []

    for family in ("directed", "random", "cvar_discharge_only"):
        for trial in range(80):
            if family == "directed":
                bands = np.array([50.0, 150.0, 500.0])
                prices = np.array([-100.0, 200.0, 700.0])
                slope = 100.0
                cap = 0.0
            elif family == "cvar_discharge_only":
                bands = np.array([50.0, 150.0, 500.0])
                prices = np.array([50.0, 200.0, 700.0])
                slope = 100.0
                cap = 0.0
            else:
                bands = np.sort(rng.uniform(50.0, 500.0, B))
                prices = np.sort(rng.uniform(max(20.0, bands[0] - 30.0), bands[-1] + 300.0, S))
                slope = float(rng.uniform(0.0, 1.2 * float(np.max(bands))))
                cap = float(rng.uniform(0.0, 3.0))
            weights = rng.dirichlet(np.ones(S)) if family == "random" else np.ones(S) / S
            masks_d = build_masks(prices, bands)
            masks_c = (prices[:, None] <= bands[None, :]).astype(float)
            energies = [6.0, 15.0]
            cap_row = np.zeros(2 * B)
            cap_row[: B - 1] = 1.0
            targets = []
            target_cvars = []
            cash_by_scenario = np.zeros((S, 2 * B))
            for s in range(S):
                cash_by_scenario[s, :B] = masks_d[s] * prices[s]
                cash_by_scenario[s, B:] = -masks_c[s] * prices[s]
            for energy in energies:
                shield_rows = [cap_row] if energy > 10.0 else []
                shield_rhs = [cap] if energy > 10.0 else []
                q = target_cvar(
                    energy, prices, masks_d, masks_c, weights, slope,
                    shield_rows, shield_rhs, qmax, cap_energy,
                    beta, alpha, eta_d=eta_d, eta_c=eta_c,
                    charge_max=0.0 if family == "cvar_discharge_only" else None,
                )
                targets.append(q)
                eprime = post_energy(q, energy, masks_d, masks_c, eta_d=eta_d, eta_c=eta_c)
                revenue = cash_by_scenario @ q + slope * eprime
                target_cvars.append(cvar_loss(-revenue, alpha))
            if all(np.allclose(targets[0], q) for q in targets[1:]):
                continue
            if all(np.max(q) < 1e-8 for q in targets):
                continue
            states = [dict(energy=float(e), q=q) for e, q in zip(energies, targets)]
            base_actions = candidate_actions(B, qmax)

            def post(q, e):
                return post_energy(q, e, masks_d, masks_c, eta_d=eta_d, eta_c=eta_c)

            actions = []
            for state in states:
                keep = []
                for q in base_actions:
                    ep = post(q, state["energy"])
                    if np.any(ep < -1e-8) or np.any(ep > cap_energy + 1e-8):
                        continue
                    if q[:B].sum() > qmax + 1e-9 or q[B:].sum() > qmax + 1e-9:
                        continue
                    keep.append(q)
                if not any(np.allclose(state["q"], q) for q in keep):
                    keep.append(state["q"])
                actions.append(keep)

            feasible_cvar, message = cvarr_inverse(
                states, actions, cash_by_scenario, post, target_cvars, alpha, monotone=True
            )
            rows.append(
                dict(
                    family=family,
                    trial=trial,
                    feasible_cvar=feasible_cvar,
                    message=message,
                    target_cvar=target_cvars,
                    targets=[q.tolist() for q in targets],
                    bands=bands.tolist(),
                    prices=prices.tolist(),
                    weights=weights.tolist(),
                    cap=cap,
                    slope=slope,
                )
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e9_cvar_inverse.csv", index=False)
    summary = (
        frame.groupby("family")
        .agg(cells=("feasible_cvar", "size"), infeasible=("feasible_cvar", lambda x: int((~x).sum())))
        .reset_index()
    )
    summary["gap_fraction"] = summary["infeasible"] / summary["cells"]
    summary.to_csv(OUT / "v35_e9_cvar_inverse_summary.csv", index=False)
    payload = dict(
        alpha=alpha,
        beta=beta,
        summary=summary.to_dict("records"),
        note=(
            "Full CVaR inverse LP: CVaR epigraph for every candidate action. "
            "Infeasibility is a genuine CVaR representability gap; feasibility "
            "is a diagnostic over the finite candidate set."
        ),
    )
    (OUT / "v35_e9_cvar_inverse.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
