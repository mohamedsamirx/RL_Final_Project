"""V49.3b: robustness of joint nonrepresentability over CVaR subgradients.

The joint test fixes a CVaR worst set by fixed-point iteration. This script
repeats the controlled three-state test from several initial continuation
values, each producing a different initial CVaR subgradient:

    hand (110/40), zero, constant 100, and linear slopes 50/100/150/500.

If every initialization remains joint-nonrepresentable, the conclusion is
robust across the tested subgradients. If any initialization is representable,
the joint claim is conditional and must be weakened.
"""

from __future__ import annotations

import json

import pandas as pd

from v49_representability_joint import EVENTS, OUT, solve_event

INITIALIZATIONS = [
    "hand",
    "zero",
    "constant_100",
    "linear_50",
    "linear_100",
    "linear_150",
    "linear_500",
]
SLOPE_CAPS = [150.0, 500.0, None]


def main() -> None:
    rows = []
    for event, t in EVENTS:
        for cap in SLOPE_CAPS:
            for init in INITIALIZATIONS:
                result = solve_event(event, t, cap, init)
                rows.append(result)
                print(
                    f"{event:38s} cap={cap!s:>6} init={init:12s} "
                    f"slack={result['slack']!s:>10} "
                    f"status={result['status']:24s} "
                    f"iters={result['cvar_iterations']}"
                )
    flat = [
        dict(
            event=result["event"],
            t=result["t"],
            slope_cap="" if result["slope_cap"] is None else result["slope_cap"],
            init_label=result["init_label"],
            slack=result["slack"],
            status=result["status"],
            cvar_consistent=result["cvar_consistent"],
            cvar_iterations=result["cvar_iterations"],
            max_supergradient=result["max_supergradient"],
        )
        for result in rows
    ]
    frame = pd.DataFrame(flat)
    frame.to_csv(OUT / "v49_representability_joint_robust.csv", index=False)
    payload = dict(
        method="joint three-state full CVaR/charging inverse test, multi-init",
        events=[dict(event=e, t=t) for e, t in EVENTS],
        initializations=INITIALIZATIONS,
        slope_caps=SLOPE_CAPS,
        n_tests=len(rows),
        n_joint_representable=sum(
            result["status"] == "joint_representable" for result in rows
        ),
        n_joint_nonrepresentable=sum(
            result["status"] == "joint_nonrepresentable" for result in rows
        ),
        n_inconsistent=sum(
            result["status"] == "inconsistent_subgradient" for result in rows
        ),
        rows=rows,
        summary=flat,
        conclusion=(
            "If every initialization is joint-nonrepresentable, the controlled "
            "negative result is robust across the tested CVaR subgradients. If "
            "a representable case appears, the joint claim is subgradient-"
            "dependent and must be weakened."
        ),
        caveats=(
            "Seven deterministic initializations are tested, not the full "
            "combinatorial set of CVaR extreme-point weights. The result is "
            "robustness evidence, not an exhaustive proof over all "
            "subgradients."
        ),
    )
    (OUT / "v49_representability_joint_robust.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print(frame.groupby(["slope_cap", "status"]).size().to_string())
    print(json.dumps({
        "n_tests": payload["n_tests"],
        "n_joint_representable": payload["n_joint_representable"],
        "n_joint_nonrepresentable": payload["n_joint_nonrepresentable"],
        "n_inconsistent": payload["n_inconsistent"],
    }, indent=2))


if __name__ == "__main__":
    main()
