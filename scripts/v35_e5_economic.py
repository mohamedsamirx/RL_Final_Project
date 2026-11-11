"""V35 E5: economic valuation on frozen V27 events.

Controllers:
  - scalar reserve R=16 (the V26 tuned scalar);
  - fixed ladder 4/4/4/0 (the V27 independent-block winner);
  - no reserve (the unconstrained LP);
  - adaptive absolute caps of 0.05, 0.10, 0.15, 0.20 and 0.30 MWh on
    discharge offered below 5,000.  The cap is in MWh per 5-minute interval;
    the maximum lower-band discharge is 0.4386 MWh, so the earlier 1-6 MWh
    caps were non-binding.  This is the corrected unit convention.

The metric is ``incremental_battery_aud`` from the existing event runner, the
same battery-only revenue used in V26/V27.  The event panel is reused; this is
not a fresh holdout and no FWER claim is made.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from v25_common import evaluate_event

OUT = Path(__file__).resolve().parents[1] / "reports/v35"

EVENTS = [
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2025_06_long_highopp",
]

BASE = dict(kind="lp", value="hand", base_value=110.0, scarcity_value=40.0, beta_cvar=0.05)
CONTROLLERS = {
    "scalar_r16": dict(BASE, reserve_mwh=16.0),
    "fixed_4_4_4_0": dict(
        BASE,
        ladder=[[350.0, 4.0], [1500.0, 4.0], [5000.0, 4.0], [15000.0, 0.0]],
    ),
    "no_reserve": dict(BASE),
    "absolute_cap_0.05": dict(BASE, absolute_cap_mwh=0.05, absolute_cap_threshold=5000.0),
    "absolute_cap_0.10": dict(BASE, absolute_cap_mwh=0.10, absolute_cap_threshold=5000.0),
    "absolute_cap_0.15": dict(BASE, absolute_cap_mwh=0.15, absolute_cap_threshold=5000.0),
    "absolute_cap_0.20": dict(BASE, absolute_cap_mwh=0.20, absolute_cap_threshold=5000.0),
    "absolute_cap_0.30": dict(BASE, absolute_cap_mwh=0.30, absolute_cap_threshold=5000.0),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for event in EVENTS:
        for name, controller in CONTROLLERS.items():
            t0 = time.time()
            event_row, daily, intervals = evaluate_event(event, controller)
            rows.append(
                dict(
                    event=event,
                    controller=name,
                    revenue=float(event_row["incremental_battery_aud"]),
                    spike_revenue=float(event_row["spike_revenue_aud"]),
                    spike_capture=float(event_row["spike_capture_ratio"]),
                    cycles=float(event_row["cycles_efc"]),
                    final_energy=float(event_row["final_energy_mwh"]),
                    infeasible=int(event_row["infeasible_intervals"]),
                    seconds=round(time.time() - t0, 2),
                )
            )
            print(
                f"{event:38s} {name:18s} "
                f"{rows[-1]['revenue']:10.1f} AUD {rows[-1]['seconds']:5.1f}s"
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v35_e5_economic.csv", index=False)
    pivot = frame.pivot(index="event", columns="controller", values="revenue")
    scalar = pivot["scalar_r16"]
    gains = pivot.sub(scalar, axis=0)
    summary = pd.DataFrame(
        {
            "mean_revenue": pivot.mean(),
            "min_revenue": pivot.min(),
            "mean_gain_vs_scalar": gains.mean(),
            "min_gain_vs_scalar": gains.min(),
            "wins_vs_scalar": (gains > 0).sum(),
            "events": len(pivot),
        }
    )
    summary.to_csv(OUT / "v35_e5_summary.csv")
    payload = dict(
        events=EVENTS,
        controllers=list(CONTROLLERS),
        panel="reused V27 validation events; not a fresh holdout",
        summary=summary.reset_index().to_dict("records"),
        note=(
            "Adaptive absolute caps do not co-move with stored energy. "
            "The fixed ladder is the V27 winner. Reused panel; no FWER claim. "
            "Caps are MWh per 5-minute interval; the maximum lower-band "
            "discharge is 0.4386 MWh, so 1-6 MWh caps were non-binding."
        ),
    )
    (OUT / "v35_e5_economic.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("\n", summary.to_string())


if __name__ == "__main__":
    main()
