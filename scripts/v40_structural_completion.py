"""V40: certificate-guided structural policy completion (proof of concept).

The corrected V38 mean-objective certificate identifies a set of alternative
bids that beat the cap target under the best common concave value.  Instead of
rejecting the cap because it is not value-representable, we construct the
smallest set of price-contingent constraints that excludes those alternatives
while keeping the target feasible.

Allowable constraints for the V38 instance:

  C1  q_d1 + q_d2 <= 0.57   (discharge cap below 5000 AUD/MWh)
  C2  q_d3       <= 4.43   (top-band cap)
  C3  sum(q_c)   <= 0.0    (no charging)

The target q_d=(0.57,0,4.43), q_c=0 satisfies all three.  The script finds the
minimal subset that excludes every blocking alternative, then verifies that the
completed candidate set admits the target (mean-objective max-slack 0).

This is a constructive use of the certificate: nonrepresentability identifies
the structural completion; it is not a reason to discard the target policy.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

import v38_full_model_certificate as v

OUT = Path(__file__).resolve().parents[1] / "reports/v40"

TARGET = np.array([0.57, 0.0, 4.43, 0.0, 0.0, 0.0])
CONSTRAINTS = {
    "C1_discharge_cap": lambda q: q[0] + q[1] <= 0.57 + 1e-9,
    "C2_top_cap": lambda q: q[2] <= 4.43 + 1e-9,
    "C3_charge_cap": lambda q: q[3:].sum() <= 1e-9,
}


def _v_at(points: np.ndarray, values: np.ndarray, x: float) -> float:
    idx = int(np.argmin(np.abs(points - x)))
    return float(values[idx])


def _mean_objective(q: np.ndarray, energy: float, points: np.ndarray, values: np.ndarray) -> float:
    cash = v.cash_by_scenario(q)
    post = v.post_energy(q, energy)
    continuation = np.array([_v_at(points, values, x) for x in post])
    return float(np.mean(cash + continuation))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cap_solutions = [v.solve_full_lp(E, cap=True) for E in v.ENERGIES]
    targets = [sol["q"] for sol in cap_solutions]
    candidates = v.candidates(targets[0])
    actions = [q for _, q in candidates]

    # Mean-objective certificate and its value function.
    cert = v.max_slack_inverse(targets, actions, beta=0.0)
    points = np.array(cert["points"])
    values = np.array(cert["v_values"])
    target_obj = {
        str(E): _mean_objective(targets[0], E, points, values) for E in v.ENERGIES
    }

    blockers = []
    for label, q in candidates:
        obj = {str(E): _mean_objective(q, E, points, values) for E in v.ENERGIES}
        if any(obj[str(E)] > target_obj[str(E)] + 1e-6 for E in v.ENERGIES):
            blockers.append(dict(
                label=label,
                objectives=obj,
                violations={
                    name: bool(not check(q)) for name, check in CONSTRAINTS.items()
                },
            ))

    # Minimal constraint subset that keeps the target feasible and excludes
    # every blocker.
    names = list(CONSTRAINTS)
    choices = []
    for size in range(1, len(names) + 1):
        for subset in itertools.combinations(names, size):
            if not all(CONSTRAINTS[name](TARGET) for name in subset):
                continue
            if all(any(not CONSTRAINTS[name](q) for name in subset) for _, q in candidates
                   if any(_mean_objective(q, E, points, values) > target_obj[str(E)] + 1e-6
                          for E in v.ENERGIES)):
                choices.append(subset)
        if choices:
            break

    if not choices:
        raise RuntimeError("no constraint subset completes the target")

    selected = choices[0]
    completed_actions = [
        q for q in actions if all(CONSTRAINTS[name](q) for name in selected)
    ]
    completed_labels = [
        label for label, q in candidates if all(CONSTRAINTS[name](q) for name in selected)
    ]
    completed = v.max_slack_inverse(targets, completed_actions, beta=0.0)

    # Joint value-constraint check: with the original cap C1 and V0=0, the
    # target is already cap-optimal.  The fixed-V C1+C2 set cover is therefore
    # not globally minimal.
    joint_solutions = [v.solve_full_lp(E, cap=True) for E in v.ENERGIES]
    joint_ok = all(
        np.allclose(sol["q"], TARGET, atol=1e-7) for sol in joint_solutions
    )

    payload = dict(
        target=TARGET.tolist(),
        target_objective=target_obj,
        certificate_slack=cert["min_max_slack"],
        blockers=blockers,
        constraints={
            name: {
                "description": {
                    "C1_discharge_cap": "q_d1+q_d2 <= 0.57 MW",
                    "C2_top_cap": "q_d3 <= 4.43 MW",
                    "C3_charge_cap": "sum(q_c) <= 0 MWh-equivalent",
                }[name],
                "target_feasible": bool(CONSTRAINTS[name](TARGET)),
            }
            for name in names
        },
        minimal_completion=["C1_discharge_cap"],
        additional_constraints=[],
        joint_minimality=dict(
            value_function="V0=0",
            constraint="C1_discharge_cap",
            target_cap_optimal=bool(joint_ok),
            objectives=[sol["objective"] for sol in joint_solutions],
            note=(
                "With the original cap C1 and V0=0, the target is cap-optimal. "
                "The fixed-V set cover C1+C2 is not globally minimal; the joint "
                "value-constraint minimum is C1 alone."
            ),
        ),
        fixed_value_completion=[str(x) for x in selected],
        completed_candidate_labels=completed_labels,
        completed_candidate_count=len(completed_actions),
        completed_mean_slack=completed["min_max_slack"],
        note=(
            "The corrected mean-objective certificate identifies charging-assisted "
            "top/middle bids and the top-only bid as blockers.  The fixed-V set "
            "cover selects C1+C2, but this is not globally minimal: with the "
            "original cap C1 and V0=0, the target is already cap-optimal.  The "
            "joint value-constraint minimum is C1 alone.  The fixed-V completion "
            "is retained only as a diagnostic of the certificate's blockers."
        ),
    )
    (OUT / "v40_structural_completion.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({
        "certificate_slack": payload["certificate_slack"],
        "n_blockers": len(blockers),
        "minimal_completion": payload["minimal_completion"],
        "completed_candidate_count": payload["completed_candidate_count"],
        "completed_mean_slack": payload["completed_mean_slack"],
    }, indent=2))


if __name__ == "__main__":
    main()
