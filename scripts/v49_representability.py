"""V49: inverse representability of V46 boundary bids (Experiment F).

Question: can one common nondecreasing concave continuation value V generate
the V46 target discharge bids **without** the reserve relaxation, under the
same scenario distribution and a risk-neutral six-band discharge-only model?

This is the reduced test recommended in V38. It is not a full CVaR/charging
representability claim. The target q is the actual V46 bid at the state; the
normal-cone LP is the exact V42 test over the unconstrained simplex.

Outcome:
* slack <= 1e-4: a common concave V can make the target bid optimal; the
  reserve relaxation is not necessary within this class;
* slack > 1e-4: a positive impossibility certificate; the target behavior
  requires explicit structural flexibility within this value-function class.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.model import DT
from solar_bidding.scenario_lp import extract_trailing_scenarios
from v19_evaluation import get_market_cap_for_timestamp
from v25_common import _controller_bid, battery, load_event
from v35_common import normal_cone_slack, simplex_vertices
from v46_reserve_sweep import BASE, RULE, rule_reserve

OUT = Path(__file__).resolve().parents[1] / "reports/v49"
GRID6 = np.array([85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0])
ENERGIES = [16.05, 16.10, 16.20]
STATES = [
    ("v27_val_2024_02_cluster", 516),
    ("v27_val_2024_11_long", 2216),
    ("v27_val_2025_04_short", 1073),
]


def rule_controller() -> dict:
    return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))


def extract_q(bid) -> np.ndarray:
    q = np.zeros(len(GRID6))
    for band in bid.generation_bands:
        idx = int(np.argmin(np.abs(GRID6 - float(band.price_aud_mwh))))
        if abs(float(band.price_aud_mwh) - GRID6[idx]) > 1e-3:
            raise ValueError(f"unexpected generation band price {band.price_aud_mwh}")
        q[idx] += float(band.mw)
    return q


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bat = battery()
    rule = rule_controller()
    rows = []
    for event, t in STATES:
        frame, start, steps, terminal, spec = load_event(event)
        scenarios = extract_trailing_scenarios(frame, t, num_scenarios=48)
        weights = np.ones(len(scenarios)) / len(scenarios)
        masks = (scenarios[:, None] >= GRID6[None, :]).astype(float)
        cash = DT * (
            weights[:, None] * masks * (scenarios[:, None] - bat.degradation_aud_mwh)
        ).sum(axis=0)
        states = []
        q_targets = []
        for energy in ENERGIES:
            cap = get_market_cap_for_timestamp(
                pd.to_datetime(frame.timestamp.iloc[t])
            )
            bid = _controller_bid(rule, frame, t, energy, bat, cap)
            q = extract_q(bid)
            q = np.clip(q, 0.0, None)
            if q.sum() > 5.0 + 1e-6:
                q *= 5.0 / q.sum()
            q_targets.append(q)
            states.append(dict(energy=float(energy), q=q, c=cash))
        qmax = 5.0
        vertices = [simplex_vertices(len(GRID6), qmax) for _ in ENERGIES]
        result = normal_cone_slack(
            states,
            vertices,
            masks,
            scenarios,
            weights,
            monotone=True,
            dt=DT,
            eta=bat.eta_discharge,
        )
        rows.append(
            dict(
                event=event,
                t=int(t),
                energies=ENERGIES,
                target_q=[q.tolist() for q in q_targets],
                target_sum=[float(q.sum()) for q in q_targets],
                slack=float(result["slack"]) if result["slack"] is not None else None,
                representable=bool(
                    result["success"] and result["slack"] <= 1e-4
                ),
                success=bool(result["success"]),
                message=str(result["message"]),
                points=result.get("points"),
                v_values=result.get("v_values"),
                g_values=result.get("g_values"),
                target_energy=result.get("target_energy"),
            )
        )
        print(
            f"{event:38s} t={t:4d} slack={result['slack']!s:>12} "
            f"representable={rows[-1]['representable']}"
        )

    frame = pd.DataFrame(
        [
            {k: v for k, v in row.items() if k not in (
                "points", "v_values", "g_values", "target_energy",
                "target_q", "target_sum",
            )}
            for row in rows
        ]
    )
    frame.to_csv(OUT / "v49_representability.csv", index=False)
    payload = dict(
        method="risk-neutral six-band discharge-only normal-cone LP",
        grid=GRID6.tolist(),
        energies=ENERGIES,
        states=[dict(event=e, t=t) for e, t in STATES],
        results=rows,
        n_tested=len(rows),
        n_representable=int(sum(row["representable"] for row in rows)),
        n_nonrepresentable=int(sum(not row["representable"] for row in rows)),
        conclusion=(
            "A positive slack is an impossibility certificate within the "
            "risk-neutral six-band discharge-only common-V class: the actual "
            "V46 target bid cannot be generated without the reserve "
            "relaxation in that class. A zero slack means the target bid is "
            "representable by a different concave continuation value."
        ),
        caveats=(
            "Reduced model: discharge-only, risk-neutral mean objective, six "
            "price bands, the event's trailing scenario set. It is not a "
            "full CVaR/charging representability theorem. Representability is "
            "not economic value."
        ),
    )
    (OUT / "v49_representability.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print(json.dumps({
        "n_tested": payload["n_tested"],
        "n_representable": payload["n_representable"],
        "n_nonrepresentable": payload["n_nonrepresentable"],
    }, indent=2))


if __name__ == "__main__":
    main()
