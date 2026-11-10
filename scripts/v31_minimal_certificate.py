"""V31: minimal two-band, two-scenario, two-state nonrepresentability certificate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "reports/v31"


def main() -> None:
    p1, p2 = 150.0, 450.0
    prices = np.array([175.0, 650.0])
    weights = np.array([0.705595874023573, 0.294404125976427])
    bands = np.array([p1, p2])
    masks = (prices[:, None] >= bands[None, :]).astype(float)
    c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
    e1, e2 = 10.142309837152363, 6.377406424928427
    r1, r2 = 8.114843163196891, 3.4345427866720044
    q1 = np.array([0.0, 0.0])
    q2 = np.array([2.942863638256423, 0.0])
    qmax = 5.0

    # State 1, target q1=(0,0), compare with q=(0,5): this requires
    # g(10.142) >= c2*5 / (w2*5) = 650.
    g_high = float(c[1] * qmax / (weights[1] * qmax))
    # State 2, target q2=(2.943,0), compare with q=(0,5): this requires
    # g(3.434) <= -30.3 / 1.471 = -20.6.
    qa = q2[0]
    immediate_qr = c[0] * qa
    immediate_alt = c[1] * qmax
    e_qr = e2 - qa
    e_alt_s1 = e2
    e_alt_s2 = e2 - qmax
    # L = imm_alt-imm_qr + w1*g*(e_alt_s1-e_qr)+w2*g*(e_alt_s2-e_qr) <=0
    coefficient = (
        weights[0] * (e_alt_s1 - e_qr) + weights[1] * (e_alt_s2 - e_qr)
    )
    g_low = float(-(immediate_alt - immediate_qr) / coefficient)
    payload = dict(
        parameters=dict(
            p1=p1,
            p2=p2,
            prices=prices.tolist(),
            weights=weights.tolist(),
            energies=[e1, e2],
            reserves=[r1, r2],
            q1=q1.tolist(),
            q2=q2.tolist(),
            qmax=qmax,
        ),
        masks=masks.tolist(),
        immediate_coefficients=c.tolist(),
        certificate=dict(
            state1_requires_g_high_at_least=g_high,
            state2_requires_g_low_at_most=g_low,
            concavity_requires_g_low_at_least_g_high=True,
            contradiction=f"{g_low:.3f} < {g_high:.3f}",
        ),
        note=(
            "State 1 compares the zero bid with (0,5); state 2 compares the "
            "shielded bid (2.943,0) with (0,5). Concavity needs the marginal at "
            "the lower energy to be at least the marginal at the higher energy."
        ),
    )
    (OUT / "v31_minimal_certificate.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["certificate"], indent=2))


if __name__ == "__main__":
    main()
