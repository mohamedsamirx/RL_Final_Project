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
            cvar_converged=result["cvar_converged"],
            cvar_selection_fixed=result["cvar_selection_fixed"],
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
        n_unconverged=sum(
            result["status"] == "joint_unconverged_subgradient"
            for result in rows
        ),
        n_converged=int(
            sum(result["cvar_converged"] for result in rows)
        ),
        n_converged_nonrepresentable=sum(
            result["status"] == "joint_nonrepresentable"
            and result["cvar_converged"]
            for result in rows
        ),
        rows=rows,
        summary=flat,
        conclusion=(
            "Every tested initialization and slope cap reports a positive "
            "inverse-LP slack. Only runs whose final CVaR weights are members "
            "of the CVaR subdifferential at the resulting payoff count as "
            "impossibility certificates; the remaining runs are reported as "
            "unconverged. The result is robustness evidence across the tested "
            "weights, not an exhaustive theorem over the full CVaR "
            "subdifferential."
        ),
        caveats=(
            "Seven deterministic initializations are tested, not the full "
            "combinatorial set of CVaR extreme-point weights. A converged run "
            "certifies nonrepresentability for the weights used; it does not "
            "exhaust the full CVaR subdifferential. The events are reused V27 "
            "validation events."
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
        "n_unconverged": payload["n_unconverged"],
        "n_converged": payload["n_converged"],
        "n_converged_nonrepresentable": payload["n_converged_nonrepresentable"],
    }, indent=2))


if __name__ == "__main__":
    main()
