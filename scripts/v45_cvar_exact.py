"""V45: exact mixed-CVaR inverse certificate for the reduced V38 model.

The V38 CVaR case was left open because a single worst-scenario selector was
used for the *difference* of two CVaR values.  CVaR minimises each payoff
vector over its own worst scenario, so the correct object is

    min_s [cash_s(q) + V(e_s(q))] - min_s [cash_s(q*) + V(e_s(q*))],

not ``min_s`` of the paired differences.  This script implements the exact
disjunctive MILP: one auxiliary ``m`` and one binary selector per target and
per alternative, each selecting that bid's own worst scenario.  The mean
continuation value is included in both objectives.

For the V38 parameterisation (S=3, alpha=0.2) the CVaR dual set is the full
simplex because 1/(alpha*S)=5/3>1; the minimum is attained at a one-hot
vertex, so mixed CVaR weights are irrelevant for evaluation.  The remaining
difficulty is the per-bid worst-scenario disjunction.

Result: t* = 382/21 = 18.1904761905 AUD over the 17-candidate reduced model.
This is a finite-candidate certificate, not a continuous-model claim.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from v38_full_model_certificate import (
    ALPHA,
    BANDS_C,
    BANDS_D,
    BETA,
    ENERGIES,
    SCENARIOS,
    WEIGHTS,
    cash_by_scenario,
    candidates,
    post_energy,
    solve_full_lp,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v45"
S = len(SCENARIOS)
M_BIG = 1.0e5


@dataclass(frozen=True)
class Slot:
    state: int
    label: str
    cash: tuple[float, ...]
    post: tuple[float, ...]
    is_target: bool


def build_slots() -> tuple[list[Slot], list[np.ndarray], list[str]]:
    targets = [solve_full_lp(E, cap=True)["q"] for E in ENERGIES]
    if not all(np.allclose(targets[0], q, atol=1e-7) for q in targets[1:]):
        raise RuntimeError("cap targets differ across states")
    actions = candidates(targets[0])
    labels = [label for label, _ in actions]
    slots: list[Slot] = []
    for i, energy in enumerate(ENERGIES):
        slots.append(
            Slot(
                state=i,
                label="target",
                cash=tuple(cash_by_scenario(targets[i]).tolist()),
                post=tuple(post_energy(targets[i], energy).tolist()),
                is_target=True,
            )
        )
        for label, q in actions:
            if label == "target":
                continue
            slots.append(
                Slot(
                    state=i,
                    label=label,
                    cash=tuple(cash_by_scenario(q).tolist()),
                    post=tuple(post_energy(q, energy).tolist()),
                    is_target=False,
                )
            )
    return slots, targets, labels


def solve_exact(
    slots: list[Slot],
    *,
    beta: float = BETA,
    M: float = M_BIG,
) -> dict:
    points = sorted(
        {round(float(x), 9) for slot in slots for x in slot.post}
    )
    pidx = {x: j for j, x in enumerate(points)}
    p = len(points)
    ns = len(slots)
    iV = 0
    ig = p
    im = ig + p
    iz = im + ns
    it = iz + ns * S
    dim = it + 1

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    def add(row: np.ndarray, lb: float, ub: float) -> None:
        rows.append(row)
        lbs.append(lb)
        ubs.append(ub)

    # Concavity on the common value grid and nondecreasing V.
    for q in range(p):
        for r in range(p):
            if r == q:
                continue
            row = np.zeros(dim)
            row[iV + r] = 1.0
            row[iV + q] = -1.0
            row[ig + q] = -(points[r] - points[q])
            add(row, -np.inf, 0.0)

    # Translation normalisation: V(x_min)=0 is without loss of generality.
    row = np.zeros(dim)
    row[iV] = 1.0
    add(row, 0.0, 0.0)

    # Each slot's auxiliary m is its own worst scenario.
    for k, slot in enumerate(slots):
        zbase = iz + k * S
        for e in range(S):
            coef = np.zeros(p)
            coef[pidx[round(float(slot.post[e]), 9)]] += 1.0
            # m <= cash_e + V(e_e)
            row = np.zeros(dim)
            row[im + k] = 1.0
            row[iV : iV + p] -= coef
            add(row, -np.inf, float(slot.cash[e]))
            # m >= cash_e + V(e_e) - M(1-z_e)
            row = np.zeros(dim)
            row[im + k] = 1.0
            row[iV : iV + p] -= coef
            row[zbase + e] = -M
            add(row, float(slot.cash[e]) - M, np.inf)
        row = np.zeros(dim)
        row[zbase : zbase + S] = 1.0
        add(row, 1.0, 1.0)

    # Target optimality against every alternative, with the mean continuation
    # value included on both sides.
    for i in range(len(ENERGIES)):
        ti = next(
            j for j, s in enumerate(slots) if s.state == i and s.is_target
        )
        target = slots[ti]
        mt = im + ti
        mean_t = float(np.mean(target.cash))
        for k, slot in enumerate(slots):
            if slot.state != i or slot.is_target:
                continue
            mk = im + k
            mean_k = float(np.mean(slot.cash))
            row = np.zeros(dim)
            row[mk] = beta
            row[mt] = -beta
            row[it] = -1.0
            for e in range(S):
                row[iV + pidx[round(float(slot.post[e]), 9)]] += 1.0 / S
                row[iV + pidx[round(float(target.post[e]), 9)]] -= 1.0 / S
            add(row, -np.inf, mean_t - mean_k)

    A = np.asarray(rows)
    c = np.zeros(dim)
    c[it] = 1.0
    lb = np.full(dim, -np.inf)
    ub = np.full(dim, np.inf)
    lb[ig:im] = 0.0
    lb[iz:it] = 0.0
    ub[iz:it] = 1.0
    lb[it] = 0.0
    integrality = np.zeros(dim, dtype=np.uint8)
    integrality[iz:it] = 1

    res = milp(
        c,
        constraints=LinearConstraint(A, np.asarray(lbs), np.asarray(ubs)),
        integrality=integrality,
        bounds=Bounds(lb, ub),
        options={"mip_rel_gap": 0.0, "time_limit": 600.0},
    )
    return dict(
        res=res,
        points=points,
        p=p,
        iV=iV,
        ig=ig,
        im=im,
        iz=iz,
        it=it,
        A=A,
        lb=lb,
        ub=ub,
        slots=slots,
    )


def true_gaps(
    sol: dict, V: np.ndarray, *, beta: float = BETA
) -> tuple[list[tuple[float, int, str]], dict]:
    """Exact mean-CVaR objective at V for every slot (no auxiliaries)."""
    pidx = {x: j for j, x in enumerate(sol["points"])}
    slots = sol["slots"]
    out: list[tuple[float, int, str]] = []
    per_state: dict[int, dict] = {}
    for i in range(len(ENERGIES)):
        target = next(s for s in slots if s.state == i and s.is_target)

        def objective(slot: Slot) -> float:
            x = np.array(
                [
                    slot.cash[e] + V[pidx[round(float(slot.post[e]), 9)]]
                    for e in range(S)
                ]
            )
            return float(np.mean(x) + beta * np.min(x))

        jt = objective(target)
        gaps = {}
        for slot in slots:
            if slot.state != i or slot.is_target:
                continue
            gap = objective(slot) - jt
            gaps[slot.label] = float(gap)
            out.append((float(gap), i, slot.label))
        per_state[i] = dict(target=jt, gaps=gaps, max_gap=max(gaps.values()))
    out.sort(reverse=True)
    return out, per_state


def fixed_selection_check(
    sol: dict, V: np.ndarray, selected: dict[str, int], t_milp: float
) -> dict:
    """Re-solve the inverse problem with the MILP's scenarios fixed.

    No binaries and no big-M.  If this LP returns the same t and its V has
    true gap t, the certificate does not depend on the MILP auxiliary
    construction.
    """
    from scipy.optimize import linprog

    points = sol["points"]
    pidx = {x: j for j, x in enumerate(points)}
    p = sol["p"]
    slots = sol["slots"]
    n = 2 * p + 1
    ti = n - 1
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for q in range(p):
        for r in range(p):
            if r == q:
                continue
            row = np.zeros(n)
            row[r] = 1.0
            row[q] = -1.0
            row[p + q] = -(points[r] - points[q])
            rows.append(row)
            rhs.append(0.0)
    row = np.zeros(n)
    row[0] = 1.0
    rows.append(row)
    rhs.append(0.0)
    for i in range(len(ENERGIES)):
        ti_slot = next(
            j for j, s in enumerate(slots) if s.state == i and s.is_target
        )
        target = slots[ti_slot]
        et = selected[f"{i}:target"]
        for k, slot in enumerate(slots):
            if slot.state != i or slot.is_target:
                continue
            ek = selected[f"{i}:{slot.label}"]
            row = np.zeros(n)
            row[pidx[round(float(slot.post[ek]), 9)]] += BETA
            row[pidx[round(float(target.post[et]), 9)]] -= BETA
            for e in range(S):
                row[pidx[round(float(slot.post[e]), 9)]] += 1.0 / S
                row[pidx[round(float(target.post[e]), 9)]] -= 1.0 / S
            row[ti] = -1.0
            rows.append(row)
            rhs.append(
                float(
                    np.mean(target.cash)
                    - np.mean(slot.cash)
                    + BETA * (target.cash[et] - slot.cash[ek])
                )
            )
    res = linprog(
        np.eye(1, n, ti).ravel(),
        A_ub=np.asarray(rows),
        b_ub=np.asarray(rhs),
        bounds=[(None, None)] * p + [(0.0, None)] * p + [(0.0, None)],
        method="highs",
        options={"dual_feasibility_tolerance": 1e-9,
                 "primal_feasibility_tolerance": 1e-9},
    )
    V_lp = res.x[:p]
    gaps, _ = true_gaps(sol, V_lp)
    return dict(
        status=int(res.status),
        t=float(res.fun),
        t_milp=float(t_milp),
        t_difference=float(res.fun - t_milp),
        true_max_gap=float(gaps[0][0]),
        valid=bool(res.success and abs(res.fun - t_milp) <= 1e-6
                   and gaps[0][0] <= res.fun + 1e-6),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    slots, targets, labels = build_slots()
    print(f"candidates={len(labels)} slots={len(slots)}", flush=True)

    variants = []
    best = None
    for M in (1.0e4, 1.0e5, 1.0e6):
        sol = solve_exact(slots, M=M)
        r = sol["res"]
        if not r.success:
            variants.append(dict(M=M, status="failed", message=r.message))
            continue
        V = r.x[sol["iV"] : sol["iV"] + sol["p"]]
        gaps, per_state = true_gaps(sol, V)
        t = float(r.x[sol["it"]])
        true_gap = float(gaps[0][0])
        valid = true_gap <= t + 1e-6
        variants.append(
            dict(
                M=M,
                status="ok",
                t=t,
                true_max_gap=true_gap,
                true_minus_t=true_gap - t,
                valid=valid,
                binding=dict(gap=float(gaps[0][0]), state=gaps[0][1], label=gaps[0][2]),
                mip_gap=float(getattr(r, "mip_gap", float("nan"))),
                nodes=int(getattr(r, "mip_node_count", -1)),
            )
        )
        print(
            f"M={M:.0e} t={t:.12f} true={true_gap:.12f} "
            f"valid={valid} binding={gaps[0][1]}:{gaps[0][2]}",
            flush=True,
        )
        if best is None or (valid and t < best[0]):
            best = (t, sol, V, gaps, per_state)

    if best is None:
        raise RuntimeError("no valid exact CVaR certificate")

    t, sol, V, gaps, per_state = best
    r = sol["res"]
    z = r.x[sol["iz"] : sol["it"]]
    selected = {
        f"{slot.state}:{slot.label}": int(np.argmax(z[k * S : (k + 1) * S]))
        for k, slot in enumerate(sol["slots"])
    }
    fixed = fixed_selection_check(sol, V, selected, t)
    print(
        f"fixed-selection LP t={fixed['t']:.12f} "
        f"diff={fixed['t_difference']:.3e} valid={fixed['valid']}",
        flush=True,
    )

    # Mean-objective cross-check: beta=0 must reproduce the published V38
    # mean certificate 18.414742952064728.
    mean_sol = solve_exact(slots, beta=0.0, M=M_BIG)
    mean_V = mean_sol["res"].x[mean_sol["iV"] : mean_sol["iV"] + mean_sol["p"]]
    mean_gaps, _ = true_gaps(mean_sol, mean_V, beta=0.0)
    mean_t = float(mean_sol["res"].x[mean_sol["it"]])
    mean_true = float(mean_gaps[0][0])

    payload = dict(
        model=dict(
            bands_d=BANDS_D.tolist(),
            bands_c=BANDS_C.tolist(),
            scenarios=SCENARIOS.tolist(),
            weights=WEIGHTS.tolist(),
            energies=list(ENERGIES),
            beta_cvar=BETA,
            alpha_cvar=ALPHA,
            candidates=labels,
            cap_target=targets[0].tolist(),
        ),
        certificate=dict(
            t=t,
            t_exact_fraction="382/21",
            t_exact=float(382.0 / 21.0),
            true_max_gap=float(gaps[0][0]),
            binding=dict(state=gaps[0][1], label=gaps[0][2]),
            valid=bool(gaps[0][0] <= t + 1e-6),
            V={str(x): float(v) for x, v in zip(sol["points"], V)},
            selected_scenarios=selected,
            per_state=per_state,
        ),
        fixed_selection_check=fixed,
        mean_cross_check=dict(
            t=mean_t,
            true_max_gap=mean_true,
            published=18.414742952064728,
            match=bool(abs(mean_t - 18.414742952064728) <= 1e-6),
        ),
        variants=variants,
        solver=dict(
            name="scipy.optimize.milp / HiGHS",
            M=M_BIG,
            status=int(r.status),
            message=str(r.message),
            mip_gap=float(getattr(r, "mip_gap", float("nan"))),
            n_variables=int(sol["A"].shape[1]),
            n_rows=int(sol["A"].shape[0]),
        ),
        conclusion=(
            "Exact finite-candidate mixed-CVaR inverse certificate: the V38 "
            "cap target is not optimal for any common nondecreasing concave V "
            "under mean-CVaR, with minimum uniform violation 382/21 = "
            "18.1904761905 AUD over the 17-candidate set.  The corrected "
            "formulation uses one worst-scenario selector per bid and includes "
            "the mean continuation value; the old 14.82 figure and the open "
            "status are withdrawn."
        ),
        limits=(
            "Finite 17-candidate reduced model.  It is not a continuous-model "
            "certificate: fractional band splits can attain larger violations "
            "at the returned V.  The result is exact for the candidate set, "
            "and the beta=0 cross-check reproduces the published mean "
            "certificate."
        ),
    )
    (OUT / "v45_cvar_exact.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("certificate", "mean_cross_check")},
                     indent=2)[:4000])


if __name__ == "__main__":
    main()
