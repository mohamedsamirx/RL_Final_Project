"""V33: phase scan of the three-band state-dependent shield gap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v32_realizable_gap import feasible

OUT = Path(__file__).resolve().parents[1] / "reports/v33"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bands = np.array([100.0, 300.0, 500.0])
    prices = np.array([150.0, 350.0, 650.0])
    qmax = 5.0
    q0 = [
        np.zeros(3),
        np.array([qmax, 0.0, 0.0]),
        np.array([0.0, qmax, 0.0]),
        np.array([0.0, 0.0, qmax]),
    ]
    q_high = [np.zeros(3), np.array([0.0, 0.0, qmax])]
    rows = []
    for w1 in (0.20, 0.30, 1 / 3, 0.40, 0.50):
        for w2 in (0.20, 0.30, 1 / 3, 0.40):
            if w1 + w2 >= 0.95:
                continue
            weights = np.array([w1, w2, 1.0 - w1 - w2])
            masks = (prices[:, None] >= bands[None, :]).astype(float)
            c = (weights[:, None] * masks * prices[:, None]).sum(axis=0)
            for e_low in np.arange(5.5, 10.01, 0.5):
                for e_high in np.arange(8.0, 20.01, 0.5):
                    states = [
                        dict(energy=float(e_low), q=np.array([qmax, 0.0, 0.0]), c=c),
                        dict(energy=float(e_high), q=np.array([0.0, 0.0, qmax]), c=c),
                    ]
                    shielded = feasible(
                        states, [q0, q_high], masks, prices, weights
                    )
                    unshielded = feasible(states, [q0, q0], masks, prices, weights)
                    rows.append(
                        dict(
                            mode="state_dependent",
                            w1=w1,
                            w2=w2,
                            w3=1.0 - w1 - w2,
                            e_low=float(e_low),
                            e_high=float(e_high),
                            shielded=shielded,
                            unshielded=unshielded,
                            gap=bool(shielded and not unshielded),
                        )
                    )
                    # Fixed shield: same high-band-only restriction at both states.
                    fixed_states = [
                        dict(energy=float(e_low), q=np.array([0.0, 0.0, qmax]), c=c),
                        dict(energy=float(e_high), q=np.array([0.0, 0.0, qmax]), c=c),
                    ]
                    fixed_shielded = feasible(
                        fixed_states, [q_high, q_high], masks, prices, weights
                    )
                    fixed_unshielded = feasible(
                        fixed_states, [q0, q0], masks, prices, weights
                    )
                    rows.append(
                        dict(
                            mode="fixed",
                            w1=w1,
                            w2=w2,
                            w3=1.0 - w1 - w2,
                            e_low=float(e_low),
                            e_high=float(e_high),
                            shielded=fixed_shielded,
                            unshielded=fixed_unshielded,
                            gap=bool(fixed_shielded and not fixed_unshielded),
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v33_gap_scan.csv", index=False)
    summary = (
        frame.groupby(["mode", "w1", "w2"])
        .agg(
            n=("gap", "size"),
            gaps=("gap", "sum"),
            gap_fraction=("gap", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "v33_gap_scan_summary.csv", index=False)
    payload = dict(
        cells=len(frame),
        state_dependent_gaps=int(frame[frame["mode"] == "state_dependent"].gap.sum()),
        fixed_gaps=int(frame[frame["mode"] == "fixed"].gap.sum()),
        summary=summary.to_dict("records"),
        note=(
            "State-dependent: low state unshielded, high state allows only the "
            "highest band. Fixed: both states allow only the highest band."
        ),
    )
    (OUT / "v33_gap_scan.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(
        "state-dependent gaps", payload["state_dependent_gaps"],
        "fixed gaps", payload["fixed_gaps"],
    )


if __name__ == "__main__":
    main()
