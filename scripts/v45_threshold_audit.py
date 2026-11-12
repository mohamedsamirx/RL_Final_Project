"""V45: day-level audit of the threshold-corrected reserve ladder.

The one-row ladder ``[(627, 16)]`` was the only candidate that beat the scalar
R=16 at event level (+2,198 AUD/event, no event-level loss).  This script asks
whether that gain survives at the day level.

It also documents a bid-equivalence fact: on the deployed six-band grid
``GRID6=(85,150,350,1500,5000,15000)`` the reserve row counts only bands priced
*below* the threshold, so any threshold in (350, 1500] produces the same bid.
The 627 row is therefore not a unique economic threshold; it is the V42
certified value inside that equivalence class.

Result: the event-level gain is concentrated in three days, with three losing
days and a day-level 95% bootstrap interval that includes zero.  No economic
improvement is certified.  The scalar R=16 remains the strongest baseline.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import evaluate_event

OUT = Path(__file__).resolve().parents[1] / "reports/v45"
EVENTS = [
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2025_06_long_highopp",
]
BASE = dict(kind="lp", value="hand", base_value=110.0, scarcity_value=40.0, beta_cvar=0.05)
CONTROLLERS = {
    "scalar_r16_t5000": dict(BASE, reserve_mwh=16.0),
    "r16_t627": dict(BASE, ladder=[[627.0421789801134, 16.0]]),
    "r16_t1500": dict(BASE, ladder=[[1500.0, 16.0]]),
    "r16_t351": dict(BASE, ladder=[[351.0, 16.0]]),
    "r20_t627": dict(BASE, ladder=[[627.0421789801134, 20.0]]),
}


def bootstrap_stats(delta: np.ndarray, event_means: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(delta)
    boots = np.array(
        [rng.choice(delta, size=n, replace=True).mean() for _ in range(20000)]
    )
    cluster = np.array(
        [
            rng.choice(event_means, size=len(event_means), replace=True).mean()
            for _ in range(20000)
        ]
    )
    q10, q05 = np.quantile(delta, [0.10, 0.05])
    return dict(
        days=n,
        mean_day_gain=float(delta.mean()),
        median_day_gain=float(np.median(delta)),
        min_day_gain=float(delta.min()),
        max_day_gain=float(delta.max()),
        share_days_positive=float((delta > 0).mean()),
        share_days_zero=float((delta == 0).mean()),
        share_days_negative=float((delta < 0).mean()),
        boot_mean_ci95=[
            float(np.quantile(boots, 0.025)),
            float(np.quantile(boots, 0.975)),
        ],
        cluster_event_ci95=[
            float(np.quantile(cluster, 0.025)),
            float(np.quantile(cluster, 0.975)),
        ],
        cvar90_day_gain=float(delta[delta <= q10].mean()),
        cvar95_day_gain=float(delta[delta <= q05].mean()),
        prob_day_loss=float((delta < 0).mean()),
        event_mean_gain=float(event_means.mean()),
        event_min_gain=float(event_means.min()),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    event_rows = []
    day_rows = []
    for event in EVENTS:
        for name, controller in CONTROLLERS.items():
            t0 = time.time()
            event_row, daily, _ = evaluate_event(event, controller)
            event_rows.append(
                dict(
                    event=event,
                    controller=name,
                    revenue=float(event_row["incremental_battery_aud"]),
                    spike_revenue=float(event_row["spike_revenue_aud"]),
                    spike_capture=float(event_row["spike_capture_ratio"]),
                    cycles=float(event_row["cycles_efc"]),
                    infeasible=int(event_row["infeasible_intervals"]),
                    seconds=round(time.time() - t0, 2),
                )
            )
            daily = daily.copy()
            daily["event"] = event
            daily["controller"] = name
            day_rows.append(
                daily[
                    [
                        "event",
                        "controller",
                        "date",
                        "operating_aud",
                        "terminal_adjustment_aud",
                        "total_aud",
                        "charge_mwh",
                        "discharge_mwh",
                        "spike_revenue_aud",
                        "infeasible",
                    ]
                ]
            )
            print(
                f"{event:38s} {name:18s} "
                f"{event_rows[-1]['revenue']:10.1f} AUD "
                f"{event_rows[-1]['seconds']:5.1f}s",
                flush=True,
            )

    events = pd.DataFrame(event_rows)
    days = pd.concat(day_rows, ignore_index=True)
    events.to_csv(OUT / "v45_threshold_events.csv", index=False)
    days.to_csv(OUT / "v45_threshold_days.csv", index=False)

    pivot = days.pivot_table(
        index=["event", "date"], columns="controller", values="total_aud"
    ).sort_index()
    base = pivot["scalar_r16_t5000"]
    gains = pivot.sub(base, axis=0)
    gains.to_csv(OUT / "v45_threshold_gains.csv")

    # Bid-equivalence regression check.
    equivalence = {}
    for name in ("r16_t351", "r16_t627", "r16_t1500"):
        diff = np.abs(
            events[events.controller == name].revenue.to_numpy()
            - events[events.controller == "r16_t627"].revenue.to_numpy()
        )
        equivalence[name] = dict(
            max_abs_event_difference=float(diff.max()),
            identical=bool(diff.max() <= 1e-9),
        )

    summary = {}
    for name in CONTROLLERS:
        if name == "scalar_r16_t5000":
            continue
        delta = gains[name].to_numpy(dtype=float)
        event_means = gains[name].groupby(level="event").mean().to_numpy()
        summary[name] = bootstrap_stats(delta, event_means, seed=20261111)

    payload = dict(
        panel="reused V27 validation events; 5 events, 35 day blocks; not a fresh holdout",
        controllers=list(CONTROLLERS),
        grid6=[85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0],
        threshold_equivalence=equivalence,
        summary=summary,
        conclusion=(
            "The one-row 627/16 ladder gains +2,198 AUD/event at event level "
            "with no event-level loss, but the gain is concentrated in three "
            "days.  At day level the mean is +314 AUD/day with a 95% iid "
            "bootstrap interval [-607, 1437] and an event-cluster interval "
            "[0, 634]; the worst day is -9,365 AUD and the day-level CVaR95 is "
            "-4,685 AUD.  No economic improvement over the scalar R=16 is "
            "certified.  Thresholds 351, 627, and 1500 are bid-equivalent on "
            "GRID6, so 627 is not a unique economic optimum; it is the V42 "
            "certificate value inside the equivalence class."
        ),
        caveats=(
            "Reused panel, five events, no FWER claim.  The event-level "
            "comparison is paired but the effective sample is five events.  "
            "The day-level bootstrap treats 35 correlated day blocks as "
            "independent; the cluster interval is the more conservative check.  "
            "The apparent option-decay rule (release reserve in the last 24h) "
            "is not causal because the event end is known ex post; it is not "
            "reported as an improvement."
        ),
    )
    (OUT / "v45_threshold_audit.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print("\n" + json.dumps(
        dict(threshold_equivalence=equivalence, summary=summary), indent=2
    ))


if __name__ == "__main__":
    main()
