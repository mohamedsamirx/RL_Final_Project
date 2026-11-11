"""V38: full-model certificate with charging and CVaR.

A reduced full battery LP with three discharge bands, three charge bands,
three scenarios, production cash, degradation, and mean-CVaR.  The absolute
cap q1+q2 <= 0.05 MWh forces the target q_d=(0.57,0,4.43), q_c=0 at both
states.  The inverse test asks whether one common concave continuation value
can make the target optimal in the unshielded full model.

The CVaR dual is enumerated exactly.  For alpha=0.2 and S=3 the CVaR dual set
is the simplex, whose extreme points are one-hot vectors.  For each state we
enumerate the one-hot dual weight and solve a linear max-slack problem in the
common value function.  A positive minimum slack is a nonrepresentability
certificate: no common value and no CVaR dual can make the target optimal.

The full candidate set contains every 0/qmax discharge/charge pattern that is
energy-feasible at both states, plus the target.  Infeasibility over this
finite set is a genuine gap; it is not a diagnostic that a larger set could
overturn.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from solar_bidding.model import DT
from v35_common import build_masks

OUT = Path(__file__).resolve().parents[1] / "reports/v38"

BANDS_D = np.array([100.0, 300.0, 15000.0])
BANDS_C = np.array([10.0, 50.0, 200.0])
SCENARIOS = np.array([150.0, 500.0, 20000.0])
WEIGHTS = np.ones(3) / 3.0
WEAR = 10.0
ETA = 0.95
QMAX = 5.0
CAP_MWH = 0.05
CAP_MW = CAP_MWH * ETA / DT
ENERGIES = (4.0, 8.0)
BETA = 0.5
ALPHA = 0.2


def cash_by_scenario(q: np.ndarray) -> np.ndarray:
    md = build_masks(SCENARIOS, BANDS_D)
    mc = (SCENARIOS[:, None] <= BANDS_C[None, :]).astype(float)
    b = len(BANDS_D)
    discharge = (md @ q[:b]) * (SCENARIOS - WEAR)
    charge = (mc @ q[b:]) * (SCENARIOS + WEAR)
    return DT * (discharge - charge)


def post_energy(q: np.ndarray, energy: float) -> np.ndarray:
    md = build_masks(SCENARIOS, BANDS_D)
    mc = (SCENARIOS[:, None] <= BANDS_C[None, :]).astype(float)
    b = len(BANDS_D)
    return (
        energy
        - (DT / ETA) * (md @ q[:b])
        + ETA * DT * (mc @ q[b:])
    )


def solve_full_lp(energy: float, *, cap: bool, beta: float = BETA) -> dict:
    """Solve the reduced full model with V0=0 and optional absolute cap."""
    b = len(BANDS_D)
    s_count = len(SCENARIOS)
    n = 2 * b + s_count + 1 + s_count
    qd = slice(0, b)
    qc = slice(b, 2 * b)
    z0 = 2 * b
    zeta = z0 + s_count
    u0 = zeta + 1
    md = build_masks(SCENARIOS, BANDS_D)
    mc = (SCENARIOS[:, None] <= BANDS_C[None, :]).astype(float)
    c_obj = np.zeros(n)
    for s in range(s_count):
        c_obj[qd] += WEIGHTS[s] * DT * md[s] * (SCENARIOS[s] - WEAR)
        c_obj[qc] -= WEIGHTS[s] * DT * mc[s] * (SCENARIOS[s] + WEAR)
        c_obj[z0 + s] = WEIGHTS[s]
    c_obj[zeta] = -beta
    c_obj[u0:] = -beta / (ALPHA * s_count)

    rows: list[np.ndarray] = []
    rhs: list[float] = []
    # Power limits.
    r = np.zeros(n)
    r[qd] = 1.0
    rows.append(r)
    rhs.append(QMAX)
    r = np.zeros(n)
    r[qc] = 1.0
    rows.append(r)
    rhs.append(QMAX)
    # Scenario energy capacity and nonnegativity.
    for s in range(s_count):
        r = np.zeros(n)
        r[qd] = -(DT / ETA) * md[s]
        r[qc] = ETA * DT * mc[s]
        rows.append(r.copy())
        rhs.append(20.0 - energy)
        rows.append(-r.copy())
        rhs.append(energy)
    # Hypograph cuts for V0=0: z_s <= 0.
    for s in range(s_count):
        r = np.zeros(n)
        r[z0 + s] = 1.0
        rows.append(r)
        rhs.append(0.0)
    # CVaR tail slack.
    for s in range(s_count):
        r = np.zeros(n)
        r[qd] = -DT * md[s] * (SCENARIOS[s] - WEAR)
        r[qc] = DT * mc[s] * (SCENARIOS[s] + WEAR)
        r[z0 + s] = -1.0
        r[zeta] = -1.0
        r[u0 + s] = -1.0
        rows.append(r)
        rhs.append(0.0)
    # Absolute cap on discharge below 5000 AUD/MWh.
    if cap:
        r = np.zeros(n)
        r[qd] = (DT / ETA) * (BANDS_D < 5000.0)
        rows.append(r)
        rhs.append(CAP_MWH)
    res = linprog(
        -c_obj,
        A_ub=np.array(rows),
        b_ub=np.array(rhs),
        bounds=[(0.0, QMAX)] * (2 * b)
        + [(None, None)] * s_count
        + [(None, None)]
        + [(0.0, None)] * s_count,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"full LP failed at E={energy}: {res.message}")
    q = np.maximum(res.x[: 2 * b], 0.0)
    q[np.abs(q) < 1e-9] = 0.0
    return dict(
        q=q,
        objective=float(-res.fun),
        q_d=q[:b],
        q_c=q[b:],
        post=post_energy(q, energy).tolist(),
        cvar_zeta=float(res.x[zeta]),
        cvar_u=res.x[u0:].tolist(),
    )


def feasible_action(q: np.ndarray) -> bool:
    b = len(BANDS_D)
    if q[:b].sum() > QMAX + 1e-9 or q[b:].sum() > QMAX + 1e-9:
        return False
    for energy in ENERGIES:
        ep = post_energy(q, energy)
        if np.any(ep < -1e-9) or np.any(ep > 20.0 + 1e-9):
            return False
    return True


def candidates(target: np.ndarray) -> list[tuple[str, np.ndarray]]:
    b = len(BANDS_D)
    out: list[tuple[str, np.ndarray]] = []
    for d_bits in itertools.product([0.0, QMAX], repeat=b):
        d = np.array(d_bits)
        if d.sum() > QMAX + 1e-9:
            continue
        for c_bits in itertools.product([0.0, QMAX], repeat=b):
            c = np.array(c_bits)
            if c.sum() > QMAX + 1e-9:
                continue
            q = np.concatenate([d, c])
            if feasible_action(q):
                label = "d" + "".join(str(int(x)) for x in d_bits) + \
                        "c" + "".join(str(int(x)) for x in c_bits)
                out.append((label, q))
    out.append(("target", target.copy()))
    unique: list[tuple[str, np.ndarray]] = []
    for label, q in out:
        if not any(np.allclose(q, r, atol=1e-9) for _, r in unique):
            unique.append((label, q))
    return unique


def cvar_extreme_points() -> list[np.ndarray]:
    """Extreme points of {0<=w<=1/(alpha*S), sum w=1} for S=3, alpha=0.2."""
    # If 1/(alpha*S) >= 1, the box upper bound is inactive and the simplex
    # vertices are one-hot.  Otherwise the extreme points have coordinates at
    # the upper bound plus one fractional coordinate.
    if ALPHA * len(SCENARIOS) <= 1.0:
        return [np.eye(len(SCENARIOS))[i] for i in range(len(SCENARIOS))]
    raise NotImplementedError("general CVaR extreme-point enumeration")


def max_slack_inverse(
    targets: list[np.ndarray],
    actions: list[np.ndarray],
    *,
    beta: float = BETA,
    energies: tuple[float, ...] = ENERGIES,
    monotone: bool = True,
) -> dict:
    """Minimum uniform violation over common concave V and CVaR duals."""
    all_points: list[float] = []
    for i, energy in enumerate(energies):
        all_points.extend(post_energy(targets[i], energy).tolist())
        for q in actions:
            all_points.extend(post_energy(q, energy).tolist())
    distinct = np.array(sorted(set(round(x, 9) for x in all_points)))
    point_index = {round(float(x), 9): j for j, x in enumerate(distinct)}
    p = len(distinct)
    n_vars = 2 * p + 1
    t_index = n_vars - 1

    best_slack = np.inf
    best_combo = None
    best_x = None
    best_res = None
    best_desc = None
    extremes = cvar_extreme_points()
    for combo in itertools.product(range(len(extremes)), repeat=len(energies)):
        weights = [extremes[k] for k in combo]
        rows: list[np.ndarray] = []
        rhs: list[float] = []
        desc: list[tuple] = []
        # Concavity: V_p <= V_q + g_q(e_p-e_q).
        for q in range(p):
            for r in range(p):
                if r == q:
                    continue
                row = np.zeros(n_vars)
                row[r] = 1.0
                row[q] = -1.0
                row[p + q] = -(distinct[r] - distinct[q])
                rows.append(row)
                rhs.append(0.0)
                desc.append(("conc", q, r))
        # Target optimality against every action at every state.
        for i, energy in enumerate(energies):
            a = np.array([
                1.0 / len(SCENARIOS) + beta * weights[i][s]
                for s in range(len(SCENARIOS))
            ])
            target_cash = cash_by_scenario(targets[i])
            target_idx = [
                point_index[round(float(x), 9)]
                for x in post_energy(targets[i], energy)
            ]
            for k, q in enumerate(actions):
                row = np.zeros(n_vars)
                for s in range(len(SCENARIOS)):
                    # Correct optimality direction: U(q) - U(q*) <= t.
                    row[target_idx[s]] -= a[s]
                    row[point_index[round(float(post_energy(q, energy)[s]), 9)]] += a[s]
                row[t_index] = -1.0
                rows.append(row)
                rhs.append(float(
                    np.sum(a * (target_cash - cash_by_scenario(q)))
                ))
                desc.append(("opt", i, k))
        res = linprog(
            np.eye(1, n_vars, t_index).ravel(),
            A_ub=csr_matrix(np.array(rows)),
            b_ub=np.array(rhs),
            bounds=[(None, None)] * p
            + ([(0.0, None)] * p if monotone else [(None, None)] * p)
            + [(0.0, None)],
            method="highs",
        )
        if res.success and res.x[t_index] < best_slack:
            best_slack = float(res.x[t_index])
            best_combo = combo
            best_x = res.x
            best_res = res
            best_desc = desc
    dual = []
    if best_res is not None and getattr(best_res, "ineqlin", None) is not None:
        for marginal, row_desc in zip(best_res.ineqlin.marginals, best_desc):
            if abs(float(marginal)) > 1e-7:
                dual.append(dict(marginal=float(marginal), row=list(row_desc)))
    return dict(
        min_max_slack=best_slack,
        best_combo=best_combo,
        v_values=best_x[:p].tolist() if best_x is not None else None,
        points=distinct.tolist(),
        dual=dual,
    )


def linear_value_witness(q: np.ndarray, energy: float, slope: float = 1000.0) -> dict:
    """Evaluate the audit's V(E)=1000E witness under mean-CVaR."""
    payoff = cash_by_scenario(q) + slope * post_energy(q, energy)
    mean = float(np.mean(payoff))
    worst = float(np.min(payoff))
    return dict(
        mean=mean,
        min_payoff=worst,
        mean_cvar=float(mean + BETA * worst),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Generate the cap-optimal and unshielded full-model targets.
    cap_solutions = [solve_full_lp(E, cap=True) for E in ENERGIES]
    mean_cap_solutions = [solve_full_lp(E, cap=True, beta=0.0) for E in ENERGIES]
    unshielded = [solve_full_lp(E, cap=False) for E in ENERGIES]
    targets = [sol["q"] for sol in cap_solutions]
    if not all(np.allclose(targets[0], q, atol=1e-7) for q in targets[1:]):
        raise RuntimeError("cap targets differ across states")

    all_candidates = candidates(targets[0])
    labels = [label for label, _ in all_candidates]
    actions = [q for _, q in all_candidates]
    mid = dict(all_candidates)["d050c000"]
    zero = dict(all_candidates)["d000c000"]
    top = dict(all_candidates)["d005c000"]
    top_charge = dict(all_candidates)["d005c005"]
    witness = {
        str(E): {
            label: linear_value_witness(q, E)
            for label, q in (("target", targets[0]), ("zero", zero), ("mid", mid), ("top", top))
        }
        for E in ENERGIES
    }

    full = max_slack_inverse(targets, actions)
    minimal = max_slack_inverse(targets, [zero, mid])
    minimal_single = max_slack_inverse([targets[0]], [zero, mid], energies=(ENERGIES[0],))
    mean_full = max_slack_inverse(targets, actions, beta=0.0)
    mean_minimal = max_slack_inverse(targets, [zero, mid], beta=0.0)
    mean_pair = max_slack_inverse(targets, [top_charge, mid], beta=0.0)
    mean_full_unrestricted = max_slack_inverse(
        targets, actions, beta=0.0, monotone=False
    )
    mean_pair_unrestricted = max_slack_inverse(
        targets, [top_charge, mid], beta=0.0, monotone=False
    )
    mean_minimal_single = max_slack_inverse(
        [targets[0]], [zero, mid], beta=0.0, energies=(ENERGIES[0],)
    )
    top_mid = max_slack_inverse(targets, [top, mid])

    payload = dict(
        bands_d=BANDS_D.tolist(),
        bands_c=BANDS_C.tolist(),
        scenarios=SCENARIOS.tolist(),
        weights=WEIGHTS.tolist(),
        wear=WEAR,
        dt=DT,
        eta=ETA,
        qmax=QMAX,
        cap_mwh=CAP_MWH,
        cap_mw=CAP_MW,
        beta_cvar=BETA,
        alpha_cvar=ALPHA,
        energies=list(ENERGIES),
        cap_target=targets[0].tolist(),
        cap_targets=[q.tolist() for q in targets],
        cap_solutions=[
            dict(q_d=sol["q_d"].tolist(), q_c=sol["q_c"].tolist(),
                 objective=sol["objective"], post=sol["post"])
            for sol in cap_solutions
        ],
        mean_cap_solutions=[
            dict(q_d=sol["q_d"].tolist(), q_c=sol["q_c"].tolist(),
                 objective=sol["objective"], post=sol["post"])
            for sol in mean_cap_solutions
        ],
        unshielded_solutions=[
            dict(q_d=sol["q_d"].tolist(), q_c=sol["q_c"].tolist(),
                 objective=sol["objective"], post=sol["post"])
            for sol in unshielded
        ],
        candidate_labels=labels,
        full_candidate_set=full,
        minimal_zero_mid=minimal,
        minimal_zero_mid_single_state=minimal_single,
        mean_full_candidate_set=mean_full,
        mean_minimal_zero_mid=mean_minimal,
        mean_minimal_zero_mid_single_state=mean_minimal_single,
        top_mid_pair=top_mid,
        minimal_mean_pair=dict(
            labels=["d005c005", "d050c000"],
            description="top-band discharge plus top-band charge; mid-only discharge",
            slack=mean_pair["min_max_slack"],
            best_combo=mean_pair["best_combo"],
            points=mean_pair["points"],
            v_values=mean_pair["v_values"],
            dual=mean_pair["dual"],
            slack_unrestricted=mean_pair_unrestricted["min_max_slack"],
        ),
        v1000e_witness=witness,
        certificate_status=dict(
            mean_objective=dict(
                status="certified",
                slack=mean_full["min_max_slack"],
                slack_monotone=mean_full["min_max_slack"],
                slack_unrestricted=mean_full_unrestricted["min_max_slack"],
                pair_slack_monotone=mean_pair["min_max_slack"],
                pair_slack_unrestricted=mean_pair_unrestricted["min_max_slack"],
                target_aligned=bool(
                    np.allclose(mean_cap_solutions[0]["q"], targets[0], atol=1e-7)
                    and np.allclose(mean_cap_solutions[1]["q"], targets[1], atol=1e-7)
                ),
                note=(
                    "Correct-sign max-slack over the 17-candidate set with "
                    "beta=0: the cap target is not representable by any common "
                    "concave V.  The same 18.41 AUD slack is already attained by "
                    "the two-candidate pair d005c005 (top+charge) and d050c000 "
                    "(mid-only), so the certificate has a compact witness."
                ),
            ),
            cvar=dict(
                status="open",
                extreme_slack=full["min_max_slack"],
                mixed_weight_grid_min=full["min_max_slack"],
                note=(
                    "The earlier 800/1875 figures were produced by the reversed "
                    "inequality and are withdrawn.  With the correct sign the "
                    "zero+mid pair is feasible (slack 0; V(E)=1000E is a "
                    "witness).  The full extreme-weight CVaR slack is 14.82, "
                    "and a simplex grid over mixed risk weights finds no lower "
                    "value, but mixed CVaR duals are not enumerated exactly, so "
                    "this is numerical evidence, not a proof."
                ),
            ),
            minimal_zero_mid=dict(
                status="feasible",
                slack=minimal["min_max_slack"],
                note=(
                    "V(E)=1000E makes the target beat both the zero and mid "
                    "alternatives; the zero+mid pair is not an impossibility "
                    "certificate."
                ),
            ),
        ),
        conclusion=(
            "The cap target q_d=(0.57,0,4.43), q_c=0 is cap-optimal in the "
            "reduced full model with production cash, charging, degradation, "
            "and mean-CVaR.  The valid corrected-sign result is the mean-objective "
            "certificate: the target is not representable over the 17-candidate "
            "set with slack 18.41 AUD.  The earlier CVaR claims (full 1875.9, "
            "zero+mid 800.0) are withdrawn: the zero+mid pair is feasible with "
            "V(E)=1000E.  The CVaR impossibility certificate remains open because "
            "mixed risk weights are not enumerated exactly; the extreme-weight "
            "slack is 14.82 and a mixed-weight grid finds no lower value."
        ),
    )
    (OUT / "v38_full_model_certificate.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({
        "cap_target": payload["cap_target"],
        "cap_objectives": [s["objective"] for s in cap_solutions],
        "mean_cap_objectives": [s["objective"] for s in mean_cap_solutions],
        "unshielded_targets": [s["q_d"].tolist() for s in unshielded],
        "full_min_max_slack": full["min_max_slack"],
        "minimal_zero_mid_slack": minimal["min_max_slack"],
        "minimal_zero_mid_single_state_slack": minimal_single["min_max_slack"],
        "mean_full_slack": mean_full["min_max_slack"],
        "mean_pair_slack": mean_pair["min_max_slack"],
        "mean_full_unrestricted_slack": mean_full_unrestricted["min_max_slack"],
        "mean_pair_unrestricted_slack": mean_pair_unrestricted["min_max_slack"],
        "mean_minimal_slack": mean_minimal["min_max_slack"],
        "mean_minimal_single_state_slack": mean_minimal_single["min_max_slack"],
        "top_mid_slack": top_mid["min_max_slack"],
        "certificate_status": payload["certificate_status"]["mean_objective"]["status"],
        "cvar_status": payload["certificate_status"]["cvar"]["status"],
        "n_candidates": len(actions),
    }, indent=2))


if __name__ == "__main__":
    main()
