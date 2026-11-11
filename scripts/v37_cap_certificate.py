"""V37: a minimal production-consistent absolute-cap separation certificate.

A three-band, three-scenario, two-state instance distilled from the V36
20-band event.  All quantities are in the production units of the battery LP:
MW decisions, MWh energy, AUD/MWh prices, 5-minute dispatch, 0.95 discharge
efficiency, and the production cash coefficient

    c_b = dt * E[1{pi >= p_b} (pi - wear)].

The cap q1+q2 <= 0.57 MW (0.05 MWh below 5000 AUD/MWh) forces the same target
q=(0.57,0,4.43) at both states.  The target is cap-optimal for V0=0 because
c1 > c2 > c3.  No nondecreasing concave continuation value makes it optimal
without the cap: the exact occurrence-specific LP is infeasible, and the
alternative q=(5,0,0) at the high state gives a tight 79.99 AUD regret bound.

The analytic contradiction uses two alternatives and concavity:

  low state, q'=(0,0,5):
      V(4)-V(3.95) <= 15.4375.
  high state, q'=(0,5,0):
      D := V(7.95)-V(7.5614) >= 177.4583.
  concavity on 3.95 < 4 < 7.5614 < 7.95:
      D <= (0.3886/0.05) * 15.4375 = 119.9792.

177.4583 > 119.9792 is the contradiction, with a 57.48 AUD margin.  The
occurrence-specific max-regret LP gives 4.91 AUD, so the target is strictly
nonrepresentable but the reduced instance is not a large-regret certificate.
The V33 three-band certificate remains the sharper quantitative separation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from solar_bidding.model import DT
from v35_common import (
    build_masks,
    energies,
    exact_slack_occ,
    max_regret_occ,
    simplex_vertices,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v37"

BANDS = np.array([100.0, 300.0, 1000.0])
SCENARIOS = np.array([150.0, 500.0, 2000.0])
WEIGHTS = np.ones(3) / 3.0
WEAR = 0.0
ETA = 0.95
QMAX = 5.0
CAP_MWH = 0.05
CAP_MW = CAP_MWH * ETA / DT
ENERGIES = (4.0, 8.0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    masks = build_masks(SCENARIOS, BANDS)
    cash = DT * (
        WEIGHTS[:, None] * masks * (SCENARIOS[:, None] - WEAR)
    ).sum(axis=0)
    target = np.array([CAP_MW, 0.0, QMAX - CAP_MW])

    # The target must be optimal under the cap for V0=0.
    cap_rows = np.array([np.ones(3), np.array([1.0, 1.0, 0.0])])
    cap_rhs = np.array([QMAX, CAP_MW])
    cap_lp = linprog(
        -cash,
        A_ub=cap_rows,
        b_ub=cap_rhs,
        bounds=[(0.0, QMAX)] * 3,
        method="highs",
    )
    cap_target = np.maximum(cap_lp.x, 0.0)
    unshielded_lp = linprog(
        -cash,
        A_ub=np.ones((1, 3)),
        b_ub=np.array([QMAX]),
        bounds=[(0.0, QMAX)] * 3,
        method="highs",
    )
    unshielded_target = np.maximum(unshielded_lp.x, 0.0)

    states = [
        dict(energy=float(energy), q=target.copy(), c=cash)
        for energy in ENERGIES
    ]
    vertices = [simplex_vertices(3, QMAX)] * len(states)
    slack_monotone = exact_slack_occ(
        states, vertices, masks, SCENARIOS, WEIGHTS,
        monotone=True, dt=DT, eta=ETA,
    )
    slack_unrestricted = exact_slack_occ(
        states, vertices, masks, SCENARIOS, WEIGHTS,
        monotone=False, dt=DT, eta=ETA,
    )
    regret_monotone = max_regret_occ(
        states, vertices, masks, SCENARIOS, WEIGHTS,
        monotone=True, dt=DT, eta=ETA,
    )
    regret_unrestricted = max_regret_occ(
        states, vertices, masks, SCENARIOS, WEIGHTS,
        monotone=False, dt=DT, eta=ETA,
    )

    # Analytic quantities.
    a = float(CAP_MW)
    c = cash
    h = DT / ETA
    low_advantage = a * (c[0] - c[2])
    low_value_bound = 1.5 * low_advantage
    high_mid_advantage = 5.0 * c[1] - a * c[0] - (QMAX - a) * c[2]
    high_required_drop = 3.0 * high_mid_advantage
    high_low_advantage = (QMAX - a) * (c[0] - c[2])
    concavity_max_drop = ((QMAX - a) * h) / (a * h) * low_value_bound
    state0_post = energies(target, ENERGIES[0], masks, DT, ETA)
    state1_post = energies(target, ENERGIES[1], masks, DT, ETA)

    payload = dict(
        bands=BANDS.tolist(),
        scenarios=SCENARIOS.tolist(),
        weights=WEIGHTS.tolist(),
        wear=WEAR,
        dt=DT,
        eta=ETA,
        qmax=QMAX,
        cap_mwh=CAP_MWH,
        cap_mw=CAP_MW,
        target=target.tolist(),
        energies=list(ENERGIES),
        cash=c.tolist(),
        masks=masks.astype(int).tolist(),
        cap_lp=dict(
            success=bool(cap_lp.success),
            target=cap_target.tolist(),
            objective=float(-cap_lp.fun) if cap_lp.success else None,
            matches_target=bool(np.allclose(cap_target, target, atol=1e-8)),
        ),
        unshielded_lp=dict(
            success=bool(unshielded_lp.success),
            target=unshielded_target.tolist(),
            objective=float(-unshielded_lp.fun) if unshielded_lp.success else None,
        ),
        exact=dict(
            slack_monotone=slack_monotone["slack"],
            slack_unrestricted=slack_unrestricted["slack"],
            feasible_monotone_1e_4=bool(
                slack_monotone["slack"] is not None
                and slack_monotone["slack"] <= 1e-4
            ),
            feasible_unrestricted_1e_4=bool(
                slack_unrestricted["slack"] is not None
                and slack_unrestricted["slack"] <= 1e-4
            ),
        ),
        regret=dict(
            max_regret_monotone=regret_monotone["max_regret"],
            max_regret_unrestricted=regret_unrestricted["max_regret"],
            high_low_immediate_advantage=high_low_advantage,
        ),
        analytic=dict(
            low_alternative="q'=(0,0,5)",
            low_immediate_advantage=low_advantage,
            low_value_bound=low_value_bound,
            high_mid_alternative="q'=(0,5,0)",
            high_mid_immediate_advantage=high_mid_advantage,
            high_required_drop=high_required_drop,
            high_low_alternative="q'=(5,0,0)",
            high_low_immediate_advantage=high_low_advantage,
            concavity_max_drop=concavity_max_drop,
            contradiction_margin=high_required_drop - concavity_max_drop,
            state0_post=state0_post.tolist(),
            state1_post=state1_post.tolist(),
            intervals=dict(
                low=[float(ENERGIES[0] - h * a), float(ENERGIES[0])],
                high=[float(ENERGIES[1] - h * QMAX), float(ENERGIES[1] - h * a)],
            ),
        ),
        conclusion=(
            "A production-consistent absolute cap q1+q2<=0.57 MW forces a "
            "target that no nondecreasing concave continuation value can make "
            "unshielded optimal.  The exact occurrence LP is infeasible with "
            "slack 4.87, and the occurrence-specific max-regret LP gives 4.91 "
            "AUD per 5-minute interval.  The contradiction is the cap-forced "
            "split between the high-cash low band and the lower-cash top band."
        ),
    )
    (OUT / "v37_cap_certificate.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
