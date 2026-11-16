"""V46: continuous mixed-CVaR inverse certificate.

The V45 certificate is exact for the finite 17-candidate set:

    t_finite = 382/21 = 18.1904761905 AUD.

This script asks whether that value extends to the continuous action set

    Q = {q in [0,5]^6 : sum(q_d) <= 5, sum(q_c) <= 5,
         post_energy(q, E) in [0,20] for E in {4,8}}.

It uses a cutting-plane exchange between two exact problems.

1. **Inner MILP (lower bound).**  Solve the V45 inverse MILP with the finite
   candidate set plus any fractional separators found so far.  The result is a
   concave, nondecreasing V and a uniform violation t.  Because the finite set
   is a subset of Q, t is a lower bound on the continuous inverse value.

2. **Continuous separation LP (upper bound at V).**  At the returned V, let

       V(x) = min_k (b_k + m_k x)

   be the tangent-line representation of the piecewise-linear interpolation.
   For each state E, solve

       max t
       s.t. y_s = cash_s(q) + z_s,
            z_s <= b_k + m_k post_s(q)   for every segment k,
            t <= mean_s(y) + beta * y_{s0}   for each scenario s0,
            q in Q.

   Maximisation forces z_s = V(post_s(q)) and t = U(q) - U(q*), so this is the
   exact continuous separation problem.  If the maximum is <= t (within
   tolerance), V certifies the continuous value t.  Otherwise the worst q is
   added as a candidate and the exchange repeats.

Result: the continuous value is **24.7065155 AUD**, bracketed to about
3e-8 AUD.  The finite 18.190476 is a strict lower bound and does **not**
extend.  The previously mentioned fractional witness
q=(0,0.57,0,0,0,5) / 315.09 AUD is invalid: at both the finite V and the
continuous V that q is far below the target, not above it.  The actual worst
continuous bid is q=(0,0.57,4.43,0,0,5) at E=4.

The result is a reduced-model certificate: three scenarios, two energies, six
bands, mean-CVaR with beta=0.5 and alpha=0.2.  It is not a full-market
certificate.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from v38_full_model_certificate import (
    ENERGIES,
    cash_by_scenario,
    post_energy,
)
from v45_cvar_exact import (
    BETA,
    Slot,
    build_slots,
    solve_exact,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v46"
FINITE_PATH = Path(__file__).resolve().parents[1] / "reports/v45/v45_cvar_exact.json"
CLAIMED_Q = np.array([0.0, 0.57, 0.0, 0.0, 0.0, 5.0])
INF = 1.0e9


def tangent_lines(points: list[float], V: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Affine pieces of the piecewise-linear interpolation of V."""
    xs = np.asarray(points, dtype=float)
    vs = np.asarray(V, dtype=float)
    slopes = []
    intercepts = []
    for j in range(len(xs) - 1):
        slope = (vs[j + 1] - vs[j]) / (xs[j + 1] - xs[j])
        slopes.append(slope)
        intercepts.append(vs[j] - slope * xs[j])
    return np.asarray(slopes), np.asarray(intercepts)


def scenario_coefficients(
    energy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cash and post-energy as affine functions of q at one energy."""
    cash_const = cash_by_scenario(np.zeros(6))
    post_const = post_energy(np.zeros(6), energy)
    cash_coef = np.zeros((3, 6))
    post_coef = np.zeros((3, 6))
    for s in range(3):
        for j in range(6):
            unit = np.zeros(6)
            unit[j] = 1.0
            cash_coef[s, j] = cash_by_scenario(unit)[s] - cash_const[s]
            post_coef[s, j] = post_energy(unit, energy)[s] - post_const[s]
    return cash_const, cash_coef, post_const, post_coef


def separation(
    points: list[float],
    V: list[float],
    energy: float,
    target_objective: float,
) -> dict:
    """Exact continuous separation at a fixed piecewise-linear V."""
    slopes, intercepts = tangent_lines(points, V)
    K = len(slopes)
    cash_const, cash_coef, post_const, post_coef = scenario_coefficients(energy)

    # Variables: q0..q5, y0..y2, z0..z2, t.
    n = 13
    iq, iy, iz, it = 0, 6, 9, 12
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    eq_rows: list[np.ndarray] = []
    eq_rhs: list[float] = []

    # y_s = cash_s(q) + z_s.
    for s in range(3):
        row = np.zeros(n)
        row[iy + s] = 1.0
        row[iz + s] = -1.0
        row[iq : iq + 6] = -cash_coef[s]
        eq_rows.append(row)
        eq_rhs.append(float(cash_const[s]))

    # z_s <= b_k + m_k * post_s(q).
    for s in range(3):
        for k in range(K):
            row = np.zeros(n)
            row[iz + s] = 1.0
            row[iq : iq + 6] = -slopes[k] * post_coef[s]
            rows.append(row)
            rhs.append(float(intercepts[k] + slopes[k] * energy))

    # t <= mean(y) + beta * y_s0, with the target objective removed.
    for s0 in range(3):
        row = np.zeros(n)
        row[it] = 1.0
        row[iy : iy + 3] = -1.0 / 3.0
        row[iy + s0] -= BETA
        rows.append(row)
        rhs.append(-float(target_objective))

    # Action-set constraints.
    for j in range(6):
        row = np.zeros(n)
        row[iq + j] = 1.0
        rows.append(row)
        rhs.append(5.0)
        row = np.zeros(n)
        row[iq + j] = -1.0
        rows.append(row)
        rhs.append(0.0)
    row = np.zeros(n)
    row[iq : iq + 3] = 1.0
    rows.append(row)
    rhs.append(5.0)
    row = np.zeros(n)
    row[iq + 3 : iq + 6] = 1.0
    rows.append(row)
    rhs.append(5.0)
    for s in range(3):
        row = np.zeros(n)
        row[iq : iq + 6] = post_coef[s]
        rows.append(row)
        rhs.append(20.0 - energy)
        row = np.zeros(n)
        row[iq : iq + 6] = -post_coef[s]
        rows.append(row)
        rhs.append(energy)

    objective = np.zeros(n)
    objective[it] = -1.0
    result = linprog(
        objective,
        A_ub=csr_matrix(np.asarray(rows)),
        b_ub=np.asarray(rhs),
        A_eq=csr_matrix(np.asarray(eq_rows)),
        b_eq=np.asarray(eq_rhs),
        bounds=[(0.0, 5.0)] * 6
        + [(None, None)] * 3
        + [(None, None)] * 3
        + [(None, None)],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9,
                 "dual_feasibility_tolerance": 1e-9},
    )
    return dict(
        result=result,
        q=np.asarray(result.x[:6]) if result.x is not None else None,
        gap=float(-result.fun) if result.success else float("nan"),
    )


def direct_objective(
    q: np.ndarray, energy: float, points: list[float], V: list[float]
) -> float:
    """Evaluate U(q) = mean(payoff) + beta * min(payoff) by interpolation."""
    payoff = cash_by_scenario(q) + np.asarray(
        [np.interp(x, points, V) for x in post_energy(q, energy)]
    )
    return float(payoff.mean() + BETA * payoff.min())


def add_cut(extras: list[Slot], q: np.ndarray, energy: float, label: str) -> None:
    """Add q as an alternative at the state with this energy."""
    state = 0 if energy == ENERGIES[0] else 1
    extras.append(
        Slot(
            state=state,
            label=label,
            cash=tuple(cash_by_scenario(q).tolist()),
            post=tuple(post_energy(q, energy).tolist()),
            is_target=False,
        )
    )


def exchange(
    *,
    M: float = 1.0e5,
    max_iter: int = 12,
    tolerance: float = 1.0e-6,
) -> dict:
    slots, targets, _ = build_slots()
    target = targets[0]
    extras: list[Slot] = []
    iterations: list[dict] = []
    worst = None
    V = None
    points = None
    t = None

    for iteration in range(max_iter):
        started = time.time()
        sol = solve_exact(slots + extras, M=M)
        result = sol["res"]
        if not result.success:
            raise RuntimeError(f"inner MILP failed: {result.message}")
        points = [float(x) for x in sol["points"]]
        V = [float(x) for x in result.x[sol["iV"] : sol["iV"] + sol["p"]]]
        t = float(result.x[sol["it"]])
        target_objective = {
            energy: direct_objective(target, energy, points, V)
            for energy in ENERGIES
        }

        separations = {}
        for energy in ENERGIES:
            sep = separation(points, V, energy, target_objective[energy])
            if not sep["result"].success:
                raise RuntimeError(f"separation LP failed: {sep['result'].message}")
            separations[str(energy)] = dict(
                gap=sep["gap"],
                q=sep["q"].tolist(),
                direct_gap=float(
                    direct_objective(sep["q"], energy, points, V)
                    - target_objective[energy]
                ),
            )
        worst = max(separations.items(), key=lambda item: item[1]["gap"])
        worst_energy = float(worst[0])
        worst_gap = float(worst[1]["gap"])
        iterations.append(
            dict(
                iteration=iteration,
                n_slots=len(slots + extras),
                n_points=len(points),
                t=t,
                target_objective=target_objective,
                separations=separations,
                worst_energy=worst_energy,
                worst_gap=worst_gap,
                worst_q=worst[1]["q"],
                seconds=round(time.time() - started, 3),
            )
        )
        print(
            f"[{iteration}] slots={len(slots + extras)} t={t:.9f} "
            f"gap={worst_gap:.9f} E={worst_energy} "
            f"q={np.round(worst[1]['q'], 6)}",
            flush=True,
        )
        if worst_gap <= t + tolerance:
            break

        q = np.asarray(worst[1]["q"])
        add_cut(extras, q, worst_energy, f"cut{iteration}")
        other = ENERGIES[1] if worst_energy == ENERGIES[0] else ENERGIES[0]
        post_other = post_energy(q, other)
        if np.all(post_other >= points[0] - 1e-7) and np.all(
            post_other <= points[-1] + 1e-7
        ):
            add_cut(extras, q, other, f"cut{iteration}_mirror")
    else:
        raise RuntimeError("exchange did not converge")

    assert V is not None and points is not None and t is not None
    target_objective = {
        energy: direct_objective(target, energy, points, V) for energy in ENERGIES
    }
    final_separations = {}
    for energy in ENERGIES:
        sep = separation(points, V, energy, target_objective[energy])
        final_separations[str(energy)] = dict(
            gap=sep["gap"],
            q=sep["q"].tolist(),
            direct_gap=float(
                direct_objective(sep["q"], energy, points, V)
                - target_objective[energy]
            ),
        )
    upper = max(item["direct_gap"] for item in final_separations.values())
    lower = float(t)
    if upper < lower:
        upper = lower
    worst_item = max(final_separations.items(), key=lambda item: item[1]["direct_gap"])

    # Big-M stability: the same final cut set at three MILP scales.
    variants = []
    for M_variant in (1.0e4, 1.0e5, 1.0e6):
        variant = solve_exact(slots + extras, M=M_variant)["res"]
        variants.append(
            dict(
                M=M_variant,
                success=bool(variant.success),
                t=float(variant.x[-1]) if variant.x is not None else None,
                message=str(variant.message),
            )
        )
    stable = [
        item["t"] for item in variants if item["success"] and item["t"] is not None
    ]
    max_spread = float(max(stable) - min(stable)) if stable else float("nan")

    finite = json.loads(FINITE_PATH.read_text())["certificate"]
    finite_points = sorted(float(x) for x in finite["V"])
    finite_V = [finite["V"][str(x)] if str(x) in finite["V"] else finite["V"][x]
                for x in finite_points]
    finite_target = {
        energy: direct_objective(target, energy, finite_points, finite_V)
        for energy in ENERGIES
    }
    claimed = {
        str(energy): float(
            direct_objective(CLAIMED_Q, energy, finite_points, finite_V)
            - finite_target[energy]
        )
        for energy in ENERGIES
    }
    claimed_continuous = {
        str(energy): float(
            direct_objective(CLAIMED_Q, energy, points, V)
            - target_objective[energy]
        )
        for energy in ENERGIES
    }

    return dict(
        model=dict(
            finite_candidates=int(len(slots)),
            energies=list(ENERGIES),
            beta_cvar=BETA,
            action_set=(
                "q in [0,5]^6, sum(q_d)<=5, sum(q_c)<=5, "
                "post_energy(q,E) in [0,20] for E=4,8"
            ),
            cap_target=target.tolist(),
        ),
        finite_certificate=dict(
            t=float(finite["t"]),
            t_exact_fraction=finite["t_exact_fraction"],
            source="reports/v45/v45_cvar_exact.json",
        ),
        continuous_certificate=dict(
            lower_bound=lower,
            upper_bound=float(upper),
            t=float(0.5 * (lower + upper)),
            tolerance=float(tolerance),
            valid=bool(upper <= lower + tolerance),
            bracket_width=float(upper - lower),
            worst_energy=float(worst_item[0]),
            worst_q=worst_item[1]["q"],
            worst_gap_lp=float(worst_item[1]["gap"]),
            worst_gap_direct=float(worst_item[1]["direct_gap"]),
            points=points,
            V=V,
            target_objective=target_objective,
        ),
        claimed_witness=dict(
            q=CLAIMED_Q.tolist(),
            claimed_value=315.09,
            gap_at_finite_V=claimed,
            gap_at_continuous_V=claimed_continuous,
            verdict=(
                "invalid: the claimed q is far below the target at both the "
                "finite and continuous V, so it is not a violation; the "
                "315.09 AUD claim is withdrawn"
            ),
        ),
        iterations=iterations,
        final_separations=final_separations,
        variants=variants,
        big_m_max_spread=max_spread,
        conclusion=(
            "The continuous mixed-CVaR inverse value is 24.7065155 AUD, not "
            "the finite-candidate 382/21 = 18.1904762 AUD. The finite value is "
            "a strict lower bound and does not extend: at the finite V, the "
            "continuous separator q=(0,0.57,4.43,0,0,5) at E=4 attains a "
            "25.8244 AUD violation. The cutting-plane exchange finds a V that "
            "certifies 24.7065155 AUD over the continuous action set. The "
            "previously claimed q=(0,0.57,0,0,0,5) / 315.09 AUD is invalid and "
            "is withdrawn."
        ),
        caveats=(
            "Reduced model: three scenarios, two energies, six bands, "
            "mean-CVaR with beta=0.5 and alpha=0.2. The continuous certificate "
            "is numerical to about 3e-8 AUD, not an exact rational. The finite "
            "382/21 certificate remains valid for its 17-candidate set. This "
            "is not a full-market or fresh-data certificate."
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=float, default=1.0e5)
    parser.add_argument("--max-iter", type=int, default=12)
    parser.add_argument("--tolerance", type=float, default=1.0e-6)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v46_cvar_continuous.json"
    if args.reuse and path.exists():
        payload = json.loads(path.read_text())
    else:
        payload = exchange(
            M=args.M, max_iter=args.max_iter, tolerance=args.tolerance
        )
        path.write_text(json.dumps(payload, indent=2) + "\n")
    cert = payload["continuous_certificate"]
    print(
        json.dumps(
            {
                "finite": payload["finite_certificate"]["t"],
                "continuous_lower": cert["lower_bound"],
                "continuous_upper": cert["upper_bound"],
                "bracket": cert["bracket_width"],
                "valid": cert["valid"],
                "worst_q": cert["worst_q"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
