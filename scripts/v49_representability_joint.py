"""V49.3: controlled joint three-state full CVaR/charging inverse test.

V49.2 compared a **three-state** reduced risk-neutral discharge-only inverse
problem against a **single-state** full charging/CVaR problem. That is not a
controlled comparison. This script fixes the design:

* the same event and time;
* the same three inventory levels E = {16.05, 16.10, 16.20};
* the complete V46 bid at each E, including charging;
* one common nondecreasing concave V across all three states;
* the same 52-scenario mean-CVaR objective and energy feasibility;
* a damped fixed-point search for a CVaR subgradient;
* slope-bound sensitivity: max supergradient in {150, 500, 1000, 5000,
  10000, unrestricted};
* forward-LP verification of every positive certificate.

A run counts as a fixed-weight certificate only if the weights actually used
in the inverse LP are members of the CVaR subdifferential at the resulting
payoff. Runs that do not reach such a point are reported as unconverged.

Outcomes:
* joint representability fails: individual bids can be rationalized one at a
  time, but the inventory-dependent policy has no common V;
* joint representability succeeds: the richer model resolves the gap for this
  target family;
* success only with very large slopes: theoretically representable but not by
  an economically realistic value class.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from solar_bidding.model import DT
from solar_bidding.scenario_lp import (
    DEFAULT_P_C_GRID,
    extract_trailing_scenarios,
    solve_hypograph_continuation_scenario_lp_bid,
)
from v19_evaluation import get_market_cap_for_timestamp
from v25_common import _controller_bid, battery, hand_cuts, load_event
from v46_reserve_sweep import BASE, RULE, rule_reserve
from v49_inverse_common import (
    ALPHA,
    cvar_projection,
    cvar_subgradient_valid,
    cvar_weights,
    objective_from_payoffs,
    supporting_lines,
    value_at,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v49"
GRID_D = np.array([85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0])
GRID_C = np.asarray(DEFAULT_P_C_GRID, dtype=float)
ENERGIES = [16.05, 16.10, 16.20]
EVENTS = [
    ("v27_val_2024_02_cluster", 516),
    ("v27_val_2024_11_long", 2216),
    ("v27_val_2025_04_short", 1073),
]
SLOPE_CAPS = [150.0, 500.0, 1000.0, 5000.0, 10000.0, None]
BETA = 0.05


def rule_controller() -> dict:
    return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))


def extract_q(bid) -> tuple[np.ndarray, np.ndarray]:
    qd = np.zeros(len(GRID_D))
    qc = np.zeros(len(GRID_C))
    for band in bid.generation_bands:
        idx = int(np.argmin(np.abs(GRID_D - float(band.price_aud_mwh))))
        if abs(float(band.price_aud_mwh) - GRID_D[idx]) > 1e-3:
            raise ValueError(f"unexpected discharge price {band.price_aud_mwh}")
        qd[idx] += float(band.mw)
    for band in bid.consumption_bands:
        idx = int(np.argmin(np.abs(GRID_C - float(band.price_aud_mwh))))
        if abs(float(band.price_aud_mwh) - GRID_C[idx]) > 1e-3:
            raise ValueError(f"unexpected charge price {band.price_aud_mwh}")
        qc[idx] += float(band.mw)
    return qd, qc


def active_constraints(qd, qc, avail_d, avail_c, post, post_grad, tol=1e-6):
    n = len(qd) + len(qc)
    rows, labels = [], []
    for i, value in enumerate(qd):
        if value <= tol:
            row = np.zeros(n); row[i] = -1.0
            rows.append(row); labels.append(f"qd_lower_{i}")
        if value >= avail_d - tol:
            row = np.zeros(n); row[i] = 1.0
            rows.append(row); labels.append(f"qd_upper_{i}")
    for j, value in enumerate(qc):
        idx = len(qd) + j
        if value <= tol:
            row = np.zeros(n); row[idx] = -1.0
            rows.append(row); labels.append(f"qc_lower_{j}")
        if value >= avail_c - tol:
            row = np.zeros(n); row[idx] = 1.0
            rows.append(row); labels.append(f"qc_upper_{j}")
    if abs(qd.sum() - avail_d) <= 1e-5:
        row = np.zeros(n); row[:len(qd)] = 1.0
        rows.append(row); labels.append("power_d")
    if abs(qc.sum() - avail_c) <= 1e-5:
        row = np.zeros(n); row[len(qd):] = 1.0
        rows.append(row); labels.append("power_c")
    for s in range(len(post)):
        if post[s] <= 1e-5:
            rows.append(-post_grad[s].copy()); labels.append(f"energy_lower_{s}")
        if post[s] >= 20.0 - 1e-5:
            rows.append(post_grad[s].copy()); labels.append(f"energy_upper_{s}")
    return rows, labels


def build_state(event, t, energy, frame, cash_grad, post_grad, slopes, intercepts, bat):
    cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
    bid = _controller_bid(rule_controller(), frame, t, energy, bat, cap)
    qd, qc = extract_q(bid)
    q = np.concatenate([qd, qc])
    avail_d = min(bat.power_mw, energy * bat.eta_discharge / DT)
    avail_c = min(bat.power_mw, (bat.capacity_mwh - energy) / (bat.eta_charge * DT))
    post = float(energy) + post_grad @ q
    v_hand = np.min(
        slopes[:, None] * post[None, :] + intercepts[:, None], axis=0
    )
    payoff = cash_grad @ q + v_hand
    active, labels = active_constraints(
        qd, qc, avail_d, avail_c, post, post_grad
    )
    return dict(
        energy=float(energy),
        q=q,
        qd=qd,
        qc=qc,
        post=post,
        w=cvar_weights(payoff),
        active=np.asarray(active) if active else np.zeros((0, len(q))),
        labels=labels,
        cap=cap,
    )


def initial_v(label: str) -> tuple[np.ndarray, np.ndarray]:
    if label == "hand":
        return hand_cuts(110.0, 40.0, capacity=20.0)
    if label == "zero":
        return np.array([0.0]), np.array([0.0])
    if label == "constant_100":
        return np.array([0.0]), np.array([100.0])
    if label.startswith("linear_"):
        slope = float(label.replace("linear_", ""))
        return np.array([slope]), np.array([0.0])
    raise ValueError(label)


def solve_event(
    event: str, t: int, slope_cap: float | None, init_label: str = "hand",
    cvar_mode: str = "damped", damping: float = 0.2,
) -> dict:
    frame, start, steps, terminal, spec = load_event(event)
    bat = battery()
    scenarios = extract_trailing_scenarios(frame, t, num_scenarios=48)
    S = len(scenarios)
    d_mask = (scenarios[:, None] >= GRID_D[None, :]).astype(float)
    c_mask = (scenarios[:, None] <= GRID_C[None, :]).astype(float)
    cash_d = np.where(
        d_mask > 0, (scenarios[:, None] - bat.degradation_aud_mwh) * DT, 0.0
    )
    cash_c = np.where(
        c_mask > 0, (-scenarios[:, None] - bat.degradation_aud_mwh) * DT, 0.0
    )
    post_grad = np.concatenate(
        [-(DT / bat.eta_discharge) * d_mask, (bat.eta_charge * DT) * c_mask],
        axis=1,
    )
    cash_grad = np.concatenate([cash_d, cash_c], axis=1)
    slopes, intercepts = initial_v(init_label)
    states = [
        build_state(
            event, t, energy, frame, cash_grad, post_grad, slopes, intercepts, bat
        )
        for energy in ENERGIES
    ]

    all_posts = np.concatenate([state["post"] for state in states])
    points = sorted(set(round(float(x), 9) for x in all_posts))
    pidx = {x: j for j, x in enumerate(points)}
    P = len(points)
    n_occ = len(states) * S
    J = sum(len(state["active"]) for state in states)
    n = P + n_occ + J + 1
    iV = 0
    ig = P
    il = P + n_occ
    it = P + n_occ + J
    mean_cash = cash_grad.mean(axis=0)
    v_mean = post_grad / S

    def solve_lp(weights: list[np.ndarray]):
        rows, rhs = [], []
        # Common V supporting hyperplanes across all states/occurrences.
        for i, state in enumerate(states):
            for s in range(S):
                o = pidx[round(float(state["post"][s]), 9)]
                go = ig + i * S + s
                for p in range(P):
                    if p == o:
                        continue
                    row = np.zeros(n)
                    row[p] = 1.0
                    row[o] -= 1.0
                    row[go] = -(points[p] - points[o])
                    row[it] = -1.0
                    rows.append(row)
                    rhs.append(0.0)
        # Gradient residuals for each state/band.
        lam_start = il
        for i, state in enumerate(states):
            J_i = len(state["active"])
            A = state["active"] if J_i else np.zeros((0, len(state["q"])))
            w = weights[i]
            cvar_cash = (w[:, None] * cash_grad).sum(axis=0)
            v_cvar = w[:, None] * post_grad
            for k in range(len(state["q"])):
                grad = np.zeros(n)
                for s in range(S):
                    grad[ig + i * S + s] = (
                        v_mean[s, k] + BETA * v_cvar[s, k]
                    )
                for j in range(J_i):
                    grad[lam_start + j] = -A[j, k]
                base = float(mean_cash[k] + BETA * cvar_cash[k])
                row = grad.copy(); row[it] = -1.0
                rows.append(row); rhs.append(-base)
                row = -grad; row[it] = -1.0
                rows.append(row); rhs.append(base)
            lam_start += J_i
        objective = np.zeros(n); objective[it] = 1.0
        upper = np.inf if slope_cap is None else float(slope_cap)
        bounds = (
            [(None, None)] * P
            + [(0.0, upper)] * n_occ
            + [(0.0, None)] * J
            + [(0.0, None)]
        )
        return linprog(
            objective,
            A_ub=csr_matrix(np.asarray(rows)),
            b_ub=np.asarray(rhs),
            bounds=bounds,
            method="highs",
        )

    weights = [state["w"] for state in states]
    res = None
    cvar_valid = False
    selection_fixed = False
    iterations = 0
    weights_used = [np.asarray(w, dtype=float) for w in weights]
    for iterations in range(1, 101):
        weights_used = [np.asarray(w, dtype=float) for w in weights]
        res = solve_lp(weights_used)
        if not res.success:
            break
        V = res.x[:P]
        new_weights = []
        membership = []
        selection_equal = []
        for i, state in enumerate(states):
            V_inv = np.interp(state["post"], points, V)
            payoff = cash_grad @ state["q"] + V_inv
            w_new = cvar_weights(payoff)
            membership.append(
                cvar_subgradient_valid(weights_used[i], payoff)
            )
            selection_equal.append(
                bool(
                    np.allclose(
                        weights_used[i], w_new, atol=1e-9, rtol=0.0
                    )
                )
            )
            if cvar_mode == "projection":
                w_next = cvar_projection(weights_used[i], payoff)
                if w_next is None:
                    w_next = w_new
            elif cvar_mode == "raw":
                w_next = w_new
            elif cvar_mode == "damped":
                w_next = damping * weights_used[i] + (1.0 - damping) * w_new
            else:
                raise ValueError(cvar_mode)
            new_weights.append(w_next)
        cvar_valid = all(membership)
        selection_fixed = all(selection_equal)
        if cvar_valid:
            break
        weights = new_weights

    slack = float(res.x[it]) if res.success else None
    feasible = bool(res.success and slack is not None and slack <= 1e-4)
    status = (
        "joint_representable"
        if feasible and cvar_valid
        else "joint_nonrepresentable"
        if res.success and slack is not None and slack > 1e-4 and cvar_valid
        else "joint_unconverged_subgradient"
        if res.success
        else "infeasible"
    )
    max_g = (
        float(np.max(res.x[ig : ig + n_occ]))
        if res.success and n_occ
        else None
    )
    result = dict(
        event=event,
        t=int(t),
        slope_cap=slope_cap,
        init_label=init_label,
        states=[
            dict(
                energy=state["energy"],
                qd=state["qd"].tolist(),
                qc=state["qc"].tolist(),
                q_sum_d=float(state["qd"].sum()),
                q_sum_c=float(state["qc"].sum()),
                post=state["post"].tolist(),
                active=state["labels"],
            )
            for state in states
        ],
        n_scenarios=S,
        n_points=P,
        n_active=J,
        success=bool(res.success),
        slack=slack,
        status=status,
        cvar_consistent=bool(cvar_valid),
        cvar_weights_valid=bool(cvar_valid),
        cvar_selection_fixed=bool(selection_fixed),
        cvar_fixed_point=bool(selection_fixed),
        cvar_converged=bool(cvar_valid),
        cvar_iterations=int(iterations),
        max_supergradient=max_g,
        message=str(res.message),
        points=points if res.success else None,
        v_values=res.x[:P].tolist() if res.success else None,
        g_values_by_state=(
            [
                res.x[ig + i * S : ig + (i + 1) * S].tolist()
                for i in range(len(states))
            ]
            if res.success
            else None
        ),
    )
    return result


def forward_check(result: dict) -> list[dict]:
    """Reconstruct V from the certificate and run the unshielded forward LP.

    The reconstructed V uses the inverse solution's own supporting
    hyperplanes ``V(E) <= V(E_s) + g_s (E - E_s)``.  No flat left extension is
    added.  Optimality is judged by objective regret as well as bid equality,
    because an LP can have multiple optimal bids.
    """
    if result["status"] != "joint_representable":
        return []
    points = np.asarray(result["points"], dtype=float)
    V = np.asarray(result["v_values"], dtype=float)
    slopes: list[float] = []
    intercepts: list[float] = []
    for i, state in enumerate(result["states"]):
        s, b = supporting_lines(
            points,
            V,
            np.asarray(state["post"], dtype=float),
            np.asarray(result["g_values_by_state"][i], dtype=float),
        )
        slopes.extend(float(x) for x in s)
        intercepts.extend(float(x) for x in b)
    event, t = result["event"], result["t"]
    frame, start, steps, terminal, spec = load_event(event)
    bat = battery()
    scenarios = extract_trailing_scenarios(frame, t, num_scenarios=48)
    S = len(scenarios)
    d_mask = (scenarios[:, None] >= GRID_D[None, :]).astype(float)
    c_mask = (scenarios[:, None] <= GRID_C[None, :]).astype(float)
    cash_d = np.where(
        d_mask > 0, (scenarios[:, None] - bat.degradation_aud_mwh) * DT, 0.0
    )
    cash_c = np.where(
        c_mask > 0, (-scenarios[:, None] - bat.degradation_aud_mwh) * DT, 0.0
    )
    cash_grad = np.concatenate([cash_d, cash_c], axis=1)
    out = []
    for state in result["states"]:
        energy = state["energy"]
        cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
        diagnostics = []
        bid = solve_hypograph_continuation_scenario_lp_bid(
            frame,
            t,
            energy,
            bat,
            cap,
            slopes=np.asarray(slopes),
            intercepts=np.asarray(intercepts),
            beta_cvar=BETA,
            reserve_mwh=0.0,
            p_d_grid=GRID_D,
            p_c_grid=GRID_C,
            diagnostics_sink=diagnostics,
        )
        qd, qc = extract_q(bid)
        target_q = np.asarray(state["qd"] + state["qc"])
        q = np.concatenate([qd, qc])
        post = np.asarray(state["post"], dtype=float)
        v_target = value_at(post, slopes, intercepts)
        target_objective = objective_from_payoffs(
            cash_grad @ target_q + v_target, BETA, ALPHA
        )
        forward_objective = (
            float(diagnostics[0]["lp_profit_aud"]) if diagnostics else None
        )
        objective_regret = (
            forward_objective - target_objective
            if forward_objective is not None
            else None
        )
        out.append(
            dict(
                energy=energy,
                forward_max_abs_q_difference=float(np.max(np.abs(q - target_q))),
                forward_match=bool(np.max(np.abs(q - target_q)) <= 1e-4),
                objective_match=bool(
                    objective_regret is not None
                    and abs(objective_regret) <= 1e-4
                ),
                target_objective_aud=float(target_objective),
                forward_objective_aud=forward_objective,
                objective_regret_aud=objective_regret,
                target_q=target_q.tolist(),
                forward_q=q.tolist(),
            )
        )
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for event, t in EVENTS:
        for cap in SLOPE_CAPS:
            result = solve_event(event, t, cap)
            result["forward_check"] = forward_check(result)
            rows.append(result)
            print(
                f"{event:38s} t={t:4d} cap={cap!s:>6} "
                f"slack={result['slack']!s:>10} status={result['status']:24s} "
                f"max_g={result['max_supergradient']!s:>10} "
                f"forward={sum(x['forward_match'] for x in result['forward_check'])}"
            )
    flat = []
    for result in rows:
        flat.append(
            dict(
                event=result["event"],
                t=result["t"],
                slope_cap="" if result["slope_cap"] is None else result["slope_cap"],
                slack=result["slack"],
                status=result["status"],
                cvar_consistent=result["cvar_consistent"],
                cvar_converged=result["cvar_converged"],
                cvar_selection_fixed=result["cvar_selection_fixed"],
                cvar_iterations=result["cvar_iterations"],
                max_supergradient=result["max_supergradient"],
                forward_matches=sum(
                    x["forward_match"] for x in result["forward_check"]
                ),
                forward_objective_matches=sum(
                    x["objective_match"] for x in result["forward_check"]
                ),
            )
        )
    frame = pd.DataFrame(flat)
    frame.to_csv(OUT / "v49_representability_joint.csv", index=False)
    payload = dict(
        method="joint three-state full 10-band CVaR/charging inverse test",
        energies=ENERGIES,
        events=[dict(event=e, t=t) for e, t in EVENTS],
        slope_caps=SLOPE_CAPS,
        rows=rows,
        summary=flat,
        n_tests=len(rows),
        n_joint_representable=sum(
            result["status"] == "joint_representable" for result in rows
        ),
        n_joint_nonrepresentable=sum(
            result["status"] == "joint_nonrepresentable" for result in rows
        ),
        n_unconverged=sum(
            result["status"] == "joint_unconverged_subgradient"
            for result in rows
        ),
        n_converged=int(
            sum(result["cvar_converged"] for result in rows)
        ),
        conclusion=(
            "This is the controlled version of V49.2: the reduced and full "
            "tests use the same three energies and the same target family. "
            "Joint success means one common V rationalizes all three V46 bids "
            "in the full charging/CVaR model; failure means individual bids "
            "may be rationalizable but the inventory-dependent policy is not. "
            "A run is a valid fixed-weight certificate only when the CVaR "
            "weights used in the inverse LP are members of the CVaR "
            "subdifferential at the resulting payoff; nonconverged runs are "
            "reported separately and are not counted as impossibility "
            "certificates."
        ),
        caveats=(
            "The CVaR subgradient is fixed-point iterated but not enumerated "
            "over all worst sets. A converged run certifies nonrepresentability "
            "for the weights used; it does not exhaust the full CVaR "
            "subdifferential. Forward-LP verification is run for every "
            "joint-representable certificate. The events are reused V27 "
            "validation events."
        ),
    )
    (OUT / "v49_representability_joint.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print("\nSummary:")
    print(frame.to_string(index=False))
    print(json.dumps({
        "n_tests": payload["n_tests"],
        "n_joint_representable": payload["n_joint_representable"],
        "n_joint_nonrepresentable": payload["n_joint_nonrepresentable"],
        "n_unconverged": payload["n_unconverged"],
        "n_converged": payload["n_converged"],
    }, indent=2))


if __name__ == "__main__":
    main()
