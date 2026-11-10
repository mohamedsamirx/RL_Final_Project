"""V33: monotone adaptive shields vs the representability gap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from v32_realizable_gap import feasible
from v33_minimal_shielding import vertices_3

OUT = Path(__file__).resolve().parents[1] / "reports/v33"


def target(coeff, d, qmax=5.0):
    res = linprog(
        -coeff,
        A_ub=np.array([[1.0, 1.0, 0.0], np.ones(3)]),
        b_ub=np.array([d, qmax]),
        bounds=[(0, qmax)] * 3,
        method="highs",
    )
    q = np.maximum(res.x, 0.0) if res.success else np.zeros(3)
    q[np.abs(q) < 1e-9] = 0.0
    return q


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261114)
    bands = np.array([100.0, 300.0, 500.0])
    prices = np.array([150.0, 350.0, 650.0])
    qmax = 5.0
    q0 = [
        np.zeros(3),
        np.array([qmax, 0, 0]),
        np.array([0, qmax, 0]),
        np.array([0, 0, qmax]),
    ]
    rows = []
    for _ in range(3000):
        w1 = rng.uniform(0.15, 0.6)
        w2 = rng.uniform(0.15, 1.0 - w1 - 0.05)
        weights = np.array([w1, w2, 1.0 - w1 - w2])
        masks = (prices[:, None] >= bands[None, :]).astype(float)
        coeff = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
        e_low = rng.uniform(6.0, 10.0)
        e_high = rng.uniform(11.0, 18.0)
        d_low = rng.uniform(0.0, qmax)
        d_high = rng.uniform(0.0, qmax)
        # Monotone case requires d_high >= d_low; nonmonotone is the reverse.
        for mode, (dl, dh) in (
            ("monotone", (min(d_low, d_high), max(d_low, d_high))),
            ("nonmonotone", (max(d_low, d_high), min(d_low, d_high))),
        ):
            ql = target(coeff, dl)
            qh = target(coeff, dh)
            if np.allclose(ql, qh):
                continue
            states = [
                dict(energy=e_low, q=ql, c=coeff),
                dict(energy=e_high, q=qh, c=coeff),
            ]
            shield_vertices = [vertices_3(dl, qmax), vertices_3(dh, qmax)]
            shielded = feasible(states, shield_vertices, masks, prices, weights)
            unshielded = feasible(states, [q0, q0], masks, prices, weights)
            rows.append(
                dict(
                    mode=mode,
                    e_low=e_low,
                    e_high=e_high,
                    d_low=dl,
                    d_high=dh,
                    w1=w1,
                    w2=w2,
                    q_low=ql.tolist(),
                    q_high=qh.tolist(),
                    shielded=shielded,
                    unshielded=unshielded,
                    gap=bool(shielded and not unshielded),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v33_monotone_scan.csv", index=False)
    summary = (
        frame.groupby("mode")
        .agg(cells=("gap", "size"), gaps=("gap", "sum"), gap_fraction=("gap", "mean"))
        .reset_index()
    )
    summary.to_csv(OUT / "v33_monotone_scan_summary.csv", index=False)
    payload = dict(
        summary=summary.to_dict("records"),
        note=(
            "d(E) is the available discharge cap q1+q2<=d below the top band. "
            "Monotone requires d_high >= d_low; nonmonotone reverses it."
        ),
    )
    (OUT / "v33_monotone_scan.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
