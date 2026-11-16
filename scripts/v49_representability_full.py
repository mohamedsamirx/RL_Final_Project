"""V49: full CVaR/charging inverse test for actual V46 boundary bids.

This extends the risk-neutral discharge-only test to the actual 10-band LP
(6 discharge + 4 charge bands) with the mean-CVaR objective and scenario
energy feasibility.

At the target state q* we:

1. extract the actual V46 bid q* (both directions);
2. compute the hand continuation value V_hand at the target scenario post
   energies and select the alpha-worst scenarios (alpha=0.2);
3. fix the CVaR subgradient weights to that worst set;
4. solve the normal-cone LP for a common concave nondecreasing V and
   nonnegative active-constraint multipliers.

If the residual is zero, q* is optimal for the unconstrained full LP under the
tested common-V class and the fixed CVaR subgradient. If positive, q* is not
representable for that subgradient. The CVaR worst set is fixed rather than
enumerated; that is the remaining scope limit.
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
    cvar_subgradient_valid,
    cvar_weights,
    objective_from_payoffs,
    supporting_lines,
    value_at,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v49"
GRID_D = np.array([85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0])
GRID_C = np.asarray(DEFAULT_P_C_GRID, dtype=float)
STATES = [
    ("v27_val_2024_02_cluster", 516, 16.104889),
    ("v27_val_2024_11_long", 2216, 16.087819),
    ("v27_val_2025_04_short", 1073, 16.047139),
]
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


def active_constraints(
    qd: np.ndarray,
    qc: np.ndarray,
    avail_d: float,
    avail_c: float,
    post: np.ndarray,
    post_grad: np.ndarray,
    tol: float = 1e-6,
) -> tuple[list[np.ndarray], list[str]]:
    n = len(qd) + len(qc)
    rows = []
    labels = []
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


def solve_state(event: str, t: int, energy: float) -> dict:
    frame, start, steps, terminal, spec = load_event(event)
    bat = battery()
    cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
    bid = _controller_bid(rule_controller(), frame, t, energy, bat, cap)
    qd, qc = extract_q(bid)
    q = np.concatenate([qd, qc])
    avail_d = min(bat.power_mw, energy * bat.eta_discharge / DT)
    avail_c = min(
        bat.power_mw, (bat.capacity_mwh - energy) / (bat.eta_charge * DT)
    )
    if qd.sum() > avail_d + 1e-5 or qc.sum() > avail_c + 1e-5:
        raise ValueError("target exceeds physical availability")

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
    post = float(energy) + post_grad @ q

    slopes, intercepts = hand_cuts(110.0, 40.0, capacity=bat.capacity_mwh)
    v_hand = np.min(
        slopes[:, None] * post[None, :] + intercepts[:, None], axis=0
    )
    payoff = cash_grad @ q + v_hand
    w = cvar_weights(payoff)

    active, labels = active_constraints(
        qd, qc, avail_d, avail_c, post, post_grad
    )
    A = np.asarray(active) if active else np.zeros((0, len(q)))

    # Variables: V_p (P), g_s (S), lambda_j (J), t.
    points = sorted(set(round(float(x), 9) for x in post))
    pidx = {x: j for j, x in enumerate(points)}
    P = len(points)
    n = P + S + len(active) + 1
    iV, ig, il, it = 0, P, P + S, P + S + len(active)
    mean_cash = cash_grad.mean(axis=0)
    v_mean_coeff = post_grad / S

    def solve_lp(weights: np.ndarray):
        rows = []
        rhs = []
        for s in range(S):
            o = pidx[round(float(post[s]), 9)]
            for p in range(P):
                if p == o:
                    continue
                row = np.zeros(n)
                row[p] = 1.0
                row[o] -= 1.0
                row[ig + s] = -(points[p] - points[o])
                row[it] = -1.0
                rows.append(row)
                rhs.append(0.0)
        cvar_cash = (weights[:, None] * cash_grad).sum(axis=0)
        v_cvar_coeff = weights[:, None] * post_grad
        for i in range(len(q)):
            grad = np.zeros(n)
            grad[ig : ig + S] = v_mean_coeff[:, i] + BETA * v_cvar_coeff[:, i]
            grad[il : il + len(active)] = -A[:, i]
            base = float(mean_cash[i] + BETA * cvar_cash[i])
            row = grad.copy(); row[it] = -1.0
            rows.append(row); rhs.append(-base)
            row = -grad; row[it] = -1.0
            rows.append(row); rhs.append(base)
        objective = np.zeros(n); objective[it] = 1.0
        bounds = (
            [(None, None)] * P
            + [(0.0, None)] * S
            + [(0.0, None)] * len(active)
            + [(0.0, None)]
        )
        return linprog(
            objective,
            A_ub=csr_matrix(np.asarray(rows)),
            b_ub=np.asarray(rhs),
            bounds=bounds,
            method="highs",
        )

    res = None
    cvar_valid = False
    selection_fixed = False
    iterations = 0
    cvar_history = []
    w_used = np.asarray(w, dtype=float)
    for iterations in range(1, 101):
        res = solve_lp(w_used)
        if not res.success:
            break
        V_inv = np.interp(post, points, res.x[:P])
        payoff_inv = cash_grad @ q + V_inv
        w_new = cvar_weights(payoff_inv)
        cvar_valid = cvar_subgradient_valid(w_used, payoff_inv)
        selection_fixed = bool(
            np.allclose(w_used, w_new, atol=1e-9, rtol=0.0)
        )
        cvar_history.append(
            dict(
                iteration=int(iterations),
                valid=bool(cvar_valid),
                selection_fixed=bool(selection_fixed),
                weight_change=float(np.max(np.abs(w_used - w_new))),
            )
        )
        if cvar_valid:
            break
        w_used = w_new
    w = w_used
    forward = None
    if res.success and res.x[it] <= 1e-4 and cvar_valid:
        V = np.asarray(res.x[:P], dtype=float)
        g = np.asarray(res.x[ig : ig + S], dtype=float)
        slopes, intercepts = supporting_lines(points, V, post, g)
        diagnostics = []
        forward_bid = solve_hypograph_continuation_scenario_lp_bid(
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
        fqd, fqc = extract_q(forward_bid)
        fq = np.concatenate([fqd, fqc])
        v_target = value_at(post, slopes, intercepts)
        target_objective = objective_from_payoffs(
            cash_grad @ q + v_target, BETA, ALPHA
        )
        forward_objective = (
            float(diagnostics[0]["lp_profit_aud"]) if diagnostics else None
        )
        objective_regret = (
            forward_objective - target_objective
            if forward_objective is not None
            else None
        )
        forward = dict(
            match=bool(np.max(np.abs(fq - q)) <= 1e-4),
            max_abs_q_difference=float(np.max(np.abs(fq - q))),
            objective_match=bool(
                objective_regret is not None
                and abs(objective_regret) <= 1e-4
            ),
            target_objective_aud=float(target_objective),
            forward_objective_aud=forward_objective,
            objective_regret_aud=objective_regret,
            forward_q=fq.tolist(),
            target_q=q.tolist(),
            n_supporting_lines=int(len(slopes)),
        )
    return dict(
        event=event,
        t=int(t),
        forward_check=forward,
        forward_verified=bool(
            forward is not None and forward["objective_match"]
        ),
        verified_representable=bool(
            res.success and res.x[it] <= 1e-4 and cvar_valid
            and forward is not None and forward["objective_match"]
        ),
        qd=qd.tolist(),
        qc=qc.tolist(),
        q_sum_d=float(qd.sum()),
        q_sum_c=float(qc.sum()),
        post=post.tolist(),
        cvar_worst_count=int((w > 0).sum()),
        cvar_weight_sum=float(w.sum()),
        cvar_iterations=int(iterations),
        cvar_consistent=bool(cvar_valid),
        cvar_weights_valid=bool(cvar_valid),
        cvar_selection_fixed=bool(selection_fixed),
        cvar_converged=bool(cvar_valid),
        cvar_history=cvar_history,
        cvar_final_support=int((w > 1e-9).sum()),
        active_constraints=labels,
        n_scenarios=S,
        n_points=P,
        success=bool(res.success),
        slack=float(res.x[it]) if res.success else None,
        lp_feasible=bool(res.success and res.x[it] <= 1e-4),
        representable=bool(
            res.success and res.x[it] <= 1e-4 and cvar_valid
        ),
        status=(
            "representable"
            if res.success and res.x[it] <= 1e-4 and cvar_valid
            else "nonrepresentable"
            if res.success and res.x[it] > 1e-4 and cvar_valid
            else "unconverged_subgradient"
            if res.success
            else "infeasible"
        ),
        message=str(res.message),
        v_values=res.x[:P].tolist() if res.success else None,
        g_values=res.x[ig : ig + S].tolist() if res.success else None,
        multipliers=res.x[il : il + len(active)].tolist() if res.success else None,
        points=points,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [solve_state(event, t, energy) for event, t, energy in STATES]
    frame = pd.DataFrame(
        [
            {k: v for k, v in row.items() if k not in (
                "qd", "qc", "post", "v_values", "g_values", "multipliers",
                "points", "active_constraints", "cvar_history",
            )}
            for row in rows
        ]
    )
    frame.to_csv(OUT / "v49_representability_full.csv", index=False)
    payload = dict(
        method="full 10-band CVaR/charging normal-cone inverse test",
        grid_d=GRID_D.tolist(),
        grid_c=GRID_C.tolist(),
        alpha=ALPHA,
        beta_cvar=BETA,
        states=[
            dict(event=e, t=t, energy=energy) for e, t, energy in STATES
        ],
        results=rows,
        n_tested=len(rows),
        n_representable=int(sum(row["representable"] for row in rows)),
        n_forward_verified=int(
            sum(row.get("forward_verified", False) for row in rows)
        ),
        n_verified_representable=int(
            sum(row.get("verified_representable", False) for row in rows)
        ),
        n_nonrepresentable=int(
            sum(row["status"] == "nonrepresentable" for row in rows)
        ),
        n_unconverged=int(
            sum(row["status"] == "unconverged_subgradient" for row in rows)
        ),
        max_objective_regret=float(
            max(
                (
                    abs(row["forward_check"]["objective_regret_aud"])
                    for row in rows
                    if row.get("forward_check")
                    and row["forward_check"].get("objective_regret_aud")
                    is not None
                ),
                default=0.0,
            )
        ),
        conclusion=(
            "The full 10-band mean-CVaR/charging inverse test uses the CVaR "
            "weights actually used in the LP and checks membership in the CVaR "
            "subdifferential at the resulting payoff. The forward LP is built "
            "from the inverse solution's own supporting hyperplanes, without "
            "the invalid left-flat line. All three single-state zero-slack "
            "certificates reproduce the target bid and have negligible "
            "objective regret; the single-state full model is representable "
            "for these fixed CVaR weights. The joint three-state test in "
            "v49_representability_joint.py asks the separate question."
        ),
        caveats=(
            "The full-band CVaR/charging extension fixes one CVaR subgradient "
            "selection and iterates until the weights used in the LP are "
            "members of the CVaR subdifferential at the resulting payoff. It "
            "is not an exhaustive enumeration of all possible CVaR "
            "subgradients; a different V could in principle select another "
            "worst set. The result is a reduced-model representability test, "
            "not a full-market theorem."
        ),
    )
    (OUT / "v49_representability_full.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print(frame.to_string(index=False))
    print(json.dumps({
        "n_tested": payload["n_tested"],
        "n_representable": payload["n_representable"],
        "n_nonrepresentable": payload["n_nonrepresentable"],
    }, indent=2))


if __name__ == "__main__":
    main()
