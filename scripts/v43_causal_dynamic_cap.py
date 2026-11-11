"""V43: causal dynamic absolute-cap rules on the reused V27 panel.

A first causal multi-period cap experiment.  The cap level is chosen at each
interval from trailing prices and current SOC only:

    cap_t = clip(a + b * SOC_t + c * spike_fraction_trailing + d * vol_trailing,
                 0.05, 0.40)  MWh per 5-minute interval.

No future prices or future SOC are used.  The event panel is reused; no FWER
claim.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import evaluate_event

OUT = Path(__file__).resolve().parents[1] / "reports/v43"
EVENTS = [
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2025_06_long_highopp",
]
BASE = dict(kind="lp", value="hand", base_value=110.0, scarcity_value=40.0, beta_cvar=0.05)
SPIKE = 5000.0


def _features(frame: pd.DataFrame, t: int, energy: float, bat) -> tuple[float, float, float]:
    soc = float(energy / bat.capacity_mwh)
    trail = frame.RRP.iloc[max(0, t - 288):t].to_numpy(dtype=float)
    if len(trail) == 0:
        return soc, 0.0, 0.0
    spike_fraction = float(np.mean(trail > SPIKE))
    vol = float(np.std(trail))
    return soc, spike_fraction, vol


def _clip(value: float) -> float:
    return float(min(0.40, max(0.05, value)))


def rule_soc(frame, t, energy, bat, controller):
    soc, _, _ = _features(frame, t, energy, bat)
    return _clip(0.05 + 0.20 * soc)


def rule_spike(frame, t, energy, bat, controller):
    _, spike, _ = _features(frame, t, energy, bat)
    return _clip(0.20 - 0.15 * min(1.0, spike * 10.0))


def rule_soc_spike(frame, t, energy, bat, controller):
    soc, spike, _ = _features(frame, t, energy, bat)
    return _clip(0.05 + 0.20 * soc - 0.10 * min(1.0, spike * 10.0))


def rule_vol(frame, t, energy, bat, controller):
    _, _, vol = _features(frame, t, energy, bat)
    return _clip(0.05 + 0.10 * min(1.0, vol / 50.0))


def rule_soc_vol(frame, t, energy, bat, controller):
    soc, _, vol = _features(frame, t, energy, bat)
    return _clip(0.05 + 0.20 * soc - 0.05 * min(1.0, vol / 50.0))


RULES = {
    "dyn_soc": rule_soc,
    "dyn_spike": rule_spike,
    "dyn_soc_spike": rule_soc_spike,
    "dyn_vol": rule_vol,
    "dyn_soc_vol": rule_soc_vol,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    controllers = {
        "scalar_r16": dict(BASE, reserve_mwh=16.0),
        "fixed_4_4_4_0": dict(
            BASE,
            ladder=[[350.0, 4.0], [1500.0, 4.0], [5000.0, 4.0], [15000.0, 0.0]],
        ),
        "fixed_cap_0.05": dict(BASE, absolute_cap_mwh=0.05, absolute_cap_threshold=5000.0),
    }
    for name, rule in RULES.items():
        controllers[name] = dict(
            BASE, absolute_cap_mwh=rule, absolute_cap_threshold=5000.0
        )
    rows = []
    for event in EVENTS:
        for name, controller in controllers.items():
            t0 = time.time()
            event_row, _, _ = evaluate_event(event, controller)
            rows.append(dict(
                event=event,
                controller=name,
                revenue=float(event_row["incremental_battery_aud"]),
                spike_revenue=float(event_row["spike_revenue_aud"]),
                spike_capture=float(event_row["spike_capture_ratio"]),
                cycles=float(event_row["cycles_efc"]),
                infeasible=int(event_row["infeasible_intervals"]),
                seconds=round(time.time() - t0, 2),
            ))
            print(
                f"{event:38s} {name:18s} "
                f"{rows[-1]['revenue']:10.1f} AUD {rows[-1]['seconds']:5.1f}s"
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v43_causal_dynamic_cap.csv", index=False)
    pivot = frame.pivot(index="event", columns="controller", values="revenue")
    scalar = pivot["scalar_r16"]
    summary = pd.DataFrame({
        "mean_revenue": pivot.mean(),
        "min_revenue": pivot.min(),
        "mean_gain_vs_scalar": pivot.sub(scalar, axis=0).mean(),
        "min_gain_vs_scalar": pivot.sub(scalar, axis=0).min(),
        "wins_vs_scalar": (pivot.sub(scalar, axis=0) > 0).sum(),
        "events": len(pivot),
    })
    summary.to_csv(OUT / "v43_causal_dynamic_cap_summary.csv")
    payload = dict(
        events=EVENTS,
        panel="reused V27 validation events; not a fresh holdout",
        rules=list(RULES),
        summary=summary.reset_index().to_dict("records"),
        note=(
            "Causal dynamic cap rules use only trailing prices and current SOC. "
            "They are a first multi-period target-generation experiment, not a "
            "trained RL controller. The panel is reused; no FWER claim."
        ),
    )
    (OUT / "v43_causal_dynamic_cap.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print("\n", summary.to_string())


if __name__ == "__main__":
    main()
