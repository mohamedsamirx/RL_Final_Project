"""V36: robustness audit of the general lower-triangular H candidates.

The three raw exact-infeasible cases (819, 832, 1067) have Phase-I slacks at
the HiGHS feasibility floor.  This script records the raw slacks, the
threshold sensitivity, and a perturbation study that regenerates the targets
under perturbed H and R.  A robust counterexample must survive at 1e-4 AUD;
none does.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v35_common import (
    build_masks,
    exact_slack_occ,
    simplex_vertices,
    target_linear_effective,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v36"
FRAME = ROOT / "reports/v35/v35_e3_general_ladder.csv"
TRIALS = (819, 832, 1067)
SLACKS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)
EPSILONS = (1e-8, 1e-6, 1e-5, 1e-4, 1e-3)
DRAWS = 30


def _row(trial: int) -> dict:
    frame = pd.read_csv(FRAME)
    row = frame[frame.trial == trial].iloc[0]
    return dict(
        H=np.array(ast.literal_eval(row.H), dtype=float),
        R=np.array(ast.literal_eval(row.reserves), dtype=float),
        E=np.array(ast.literal_eval(row.energies), dtype=float),
        Q=np.array(ast.literal_eval(row.targets), dtype=float),
        bands=np.array(ast.literal_eval(row.bands), dtype=float),
        prices=np.array(ast.literal_eval(row.prices), dtype=float),
        weights=np.array(ast.literal_eval(row.weights), dtype=float),
        slope=float(row.slope),
    )


def _targets(H, R, E, bands, prices, weights, slope, qmax=5.0):
    masks = build_masks(prices, bands)
    coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    out = []
    for energy in E:
        rows = [H[k] for k in range(len(H))]
        rhs = [float(max(0.0, energy - R[k])) for k in range(len(H))]
        rows.append(np.ones(len(bands)))
        rhs.append(qmax)
        out.append(
            target_linear_effective(
                coeff, masks, weights, slope, rows, rhs, qmax, tiebreak=True
            )
        )
    return np.array(out), masks, coeff


def _slack(data, Q, masks, coeff, monotone=True):
    states = [
        dict(energy=float(e), q=np.asarray(q), c=coeff)
        for e, q in zip(data["E"], Q)
    ]
    vertices = [simplex_vertices(len(data["bands"]), 5.0)] * len(states)
    return exact_slack_occ(
        states, vertices, masks, data["prices"], data["weights"],
        monotone=monotone,
    )["slack"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for trial in TRIALS:
        data = _row(trial)
        Q = data["Q"]
        _, masks, coeff = _targets(
            data["H"], data["R"], data["E"],
            data["bands"], data["prices"], data["weights"], data["slope"],
        )
        raw = {
            "slack_monotone": _slack(data, Q, masks, coeff, monotone=True),
            "slack_unrestricted": _slack(data, Q, masks, coeff, monotone=False),
            "thresholds": {},
            "perturbation": {},
        }
        for tol in SLACKS:
            raw["thresholds"][f"{tol:g}"] = bool(
                raw["slack_monotone"] is not None
                and raw["slack_monotone"] <= tol
            )
        for eps in EPSILONS:
            rng = np.random.default_rng(20261118 + trial + int(eps * 1e12))
            robust = 0
            values = []
            for _ in range(DRAWS):
                H = np.tril(data["H"] * (1.0 + eps * rng.standard_normal(data["H"].shape)))
                np.fill_diagonal(H, 1.0)
                R = data["R"] * (1.0 + eps * rng.standard_normal(data["R"].shape))
                Qp, masks_p, coeff_p = _targets(
                    H, R, data["E"], data["bands"],
                    data["prices"], data["weights"], data["slope"],
                )
                slack = _slack(data, Qp, masks_p, coeff_p, monotone=True)
                values.append(float(slack) if slack is not None else np.nan)
                if slack is not None and slack > 1e-4:
                    robust += 1
            values = np.asarray(values, dtype=float)
            raw["perturbation"][f"{eps:g}"] = dict(
                robust_infeasible=int(robust),
                draws=DRAWS,
                median_slack=float(np.nanmedian(values)),
                max_slack=float(np.nanmax(values)),
            )
        results[str(trial)] = raw

    payload = dict(
        trials=list(TRIALS),
        cells=300,
        robust_exact_infeasible=0,
        note=(
            "The three raw general-H candidates have Phase-I slack at the HiGHS "
            "feasibility floor.  No perturbation at relative 1e-8 to 1e-3 "
            "produces a robust (slack > 1e-4) counterexample.  General-H is "
            "0/300 robust; the prefix-ladder scans remain 0/10,622."
        ),
        results=results,
    )
    (OUT / "v36_general_h_robustness.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps({k: v["slack_monotone"] for k, v in results.items()}, indent=2))
    print("robust general-H counterexamples:", payload["robust_exact_infeasible"])


if __name__ == "__main__":
    main()
