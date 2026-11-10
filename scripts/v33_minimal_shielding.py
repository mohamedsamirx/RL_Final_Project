"""V33: minimal high-state cap that removes the three-band shield gap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from v32_realizable_gap import feasible

OUT = Path(__file__).resolve().parents[1] / "reports/v33"


def vertices_3(c: float, qmax: float) -> list[np.ndarray]:
    # q1+q2<=c, sum<=qmax, q>=0
    points = []
    for q1 in (0.0, c):
        for q2 in (0.0, c - q1):
            for q3 in (0.0, qmax - q1 - q2):
                q = np.array([q1, q2, q3])
                if q.min() >= -1e-9 and q.sum() <= qmax + 1e-9:
                    if not any(np.allclose(q, p) for p in points):
                        points.append(q)
    return points


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bands = np.array([100.0, 300.0, 500.0])
    prices = np.array([150.0, 350.0, 650.0])
    weights = np.ones(3) / 3.0
    masks = (prices[:, None] >= bands[None, :]).astype(float)
    c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    qmax = 5.0
    q0 = [
        np.zeros(3),
        np.array([qmax, 0, 0]),
        np.array([0, qmax, 0]),
        np.array([0, 0, qmax]),
    ]
    rows = []
    caps = sorted(set([*np.arange(0.0, 5.01, 0.25).tolist(), 4.9, 4.99, 4.999, 5.0]))
    for cap in caps:
        # low state: no shield, target q=(5,0,0)
        # high state: q1+q2<=cap, target from linear V0=0 under the shield
        res = linprog(
            -c,
            A_ub=np.array([[1.0, 1.0, 0.0], np.ones(3)]),
            b_ub=np.array([cap, qmax]),
            bounds=[(0, qmax)] * 3,
            method="highs",
        )
        qh = np.maximum(res.x, 0.0) if res.success else np.zeros(3)
        qh[np.abs(qh) < 1e-9] = 0.0
        qr_high = vertices_3(cap, qmax)
        states = [
            dict(energy=6.0, q=np.array([qmax, 0.0, 0.0]), c=c),
            dict(energy=15.0, q=qh, c=c),
        ]
        shielded = feasible(states, [q0, qr_high], masks, prices, weights)
        unshielded = feasible(states, [q0, q0], masks, prices, weights)
        rows.append(
            dict(
                cap=float(cap),
                q_high=qh.tolist(),
                shielded=bool(shielded),
                unshielded=bool(unshielded),
                gap=bool(shielded and not unshielded),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v33_minimal_shielding.csv", index=False)
    gaps = frame[frame.gap]
    payload = dict(
        rows=frame.to_dict("records"),
        max_gap_cap=float(gaps.cap.max()) if len(gaps) else None,
        min_nogap_cap=float(frame[~frame.gap].cap.min()) if len(frame) else None,
        note=(
            "Low state unshielded q=(5,0,0); high state q1+q2<=cap with target "
            "from V0=0. A gap is shielded-common-feasible and unshielded-infeasible."
        ),
    )
    (OUT / "v33_minimal_shielding.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
