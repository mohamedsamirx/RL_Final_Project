"""V46: systematic reserve sweep at the 5,000 AUD/MWh threshold.

The scalar R=16 is the strongest controller on the reused V27 panel.  This
script asks whether any *state-dependent* reserve rule beats it, using only
causal information (current SOC and trailing prices, never the current or
future clearing price).

Families
--------
constant      R in 0..20 MWh.
soc_linear    R(E) = clip(r0 + (r20-r0)*E/20, 0, 20).
soc_step      R = r_hi if E >= e_gate else r_lo.
trail_max     R = r_hi if max(RRP[t-L:t]) >= gate else r_lo.
trail_count   R = r_hi if #{RRP[t-L:t] >= gate} >= n else r_lo.
price_gate    R = r_hi if RRP[t-1] >= gate else r_lo.
soc_trail     R = r_hi if (E >= e_gate and trail max >= gate) else r_lo.
calm_release  R = r_lo if trail max < gate else r_hi.

Every candidate is evaluated on the five reused V27 validation events.  A
candidate is promoted only if it has a positive paired day-level lower
confidence bound and no event-level loss; otherwise the result is negative.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import evaluate_event

OUT = Path(__file__).resolve().parents[1] / "reports/v46"
EVENTS = [
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2025_06_long_highopp",
]
EVENTS_COMPLEMENT9 = [
    "v27_val_2024_01_long_moderate",
    "v27_val_2024_02_cluster",
    "v27_val_2024_08_highopp",
    "v27_val_2024_12_short",
    "v27_val_2025_02_short",
    "v27_val_2025_03_cluster",
    "v27_val_2025_04_short",
    "v27_val_2025_05_long",
    "v27_val_2025_10_single20k",
]
EVENTS_ALL14 = EVENTS + EVENTS_COMPLEMENT9
BASE = dict(kind="lp", value="hand", base_value=110.0, scarcity_value=40.0, beta_cvar=0.05)
THRESHOLD = 5000.0
RULE = dict(kind="soc_linear_floor", base=16.0, slope=-4.0, e_ref=16.0)


def rule_reserve(frame, t, energy, bat, controller) -> float:
    """Causal reserve rule.  Trailing prices exclude the current interval."""
    spec = controller["_rule"]
    kind = spec["kind"]
    if kind == "soc_linear":
        r0, r20 = spec["r0"], spec["r20"]
        value = r0 + (r20 - r0) * float(energy) / float(bat.capacity_mwh)
    elif kind == "soc_step":
        value = spec["r_hi"] if energy >= spec["e_gate"] else spec["r_lo"]
    elif kind in {"trail_max", "calm_release"}:
        lookback = int(spec["lookback"])
        history = frame.RRP.iloc[max(0, t - lookback):t].to_numpy(dtype=float)
        high = bool(len(history)) and float(np.max(history)) >= spec["gate"]
        if kind == "calm_release":
            value = spec["r_lo"] if not high else spec["r_hi"]
        else:
            value = spec["r_hi"] if high else spec["r_lo"]
    elif kind == "trail_count":
        lookback = int(spec["lookback"])
        history = frame.RRP.iloc[max(0, t - lookback):t].to_numpy(dtype=float)
        count = int(np.sum(history >= spec["gate"])) if len(history) else 0
        value = spec["r_hi"] if count >= int(spec["n"]) else spec["r_lo"]
    elif kind == "price_gate":
        price = float(frame.RRP.iloc[t - 1]) if t > 0 else 0.0
        value = spec["r_hi"] if price >= spec["gate"] else spec["r_lo"]
    elif kind == "soc_trail":
        lookback = int(spec["lookback"])
        history = frame.RRP.iloc[max(0, t - lookback):t].to_numpy(dtype=float)
        high = bool(len(history)) and float(np.max(history)) >= spec["gate"]
        active = high and energy >= spec["e_gate"]
        value = spec["r_hi"] if active else spec["r_lo"]
    elif kind == "soc_linear_floor":
        base = spec["base"]
        slope = spec["slope"]
        value = base + slope * max(0.0, float(energy) - spec["e_ref"])
    elif kind == "step_release":
        value = spec["r_low"] if energy >= spec["e_gate"] else spec["r_hi"]
    elif kind == "soc_release_gate":
        lookback = int(spec["lookback"])
        history = frame.RRP.iloc[max(0, t - lookback):t].to_numpy(dtype=float)
        recent_max = float(np.max(history)) if len(history) else 0.0
        if energy < spec["e_ref"] or recent_max >= spec["gate"]:
            value = spec["r_hi"]
        else:
            value = spec["base"] + spec["slope"] * (float(energy) - spec["e_ref"])
    else:
        raise ValueError(f"unknown rule {kind}")
    return float(np.clip(value, 0.0, float(bat.capacity_mwh)))


def candidates(phase: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if phase in {"constant", "all"}:
        for r in range(0, 21, 2):
            out[f"const_r{r}"] = dict(BASE, reserve_mwh=float(r))
    if phase in {"adaptive", "all"}:
        for r0 in (8, 12, 16):
            for r20 in (12, 16, 18, 20):
                if r0 == r20:
                    continue
                out[f"soclin_{r0}_{r20}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="soc_linear", r0=r0, r20=r20),
                )
        for e_gate in (12, 16, 18):
            for r_hi in (18, 20):
                out[f"socstep_{e_gate}_{r_hi}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="soc_step", e_gate=e_gate, r_hi=r_hi, r_lo=16),
                )
        for lookback in (12, 36):
            for gate in (350, 1000, 1500, 5000):
                for r_hi, r_lo in ((20, 16), (20, 12), (18, 16)):
                    out[f"trail_{lookback}_{gate}_{r_hi}_{r_lo}"] = dict(
                        BASE, reserve_mwh=rule_reserve,
                        _rule=dict(kind="trail_max", lookback=lookback,
                                   gate=gate, r_hi=r_hi, r_lo=r_lo),
                    )
                    out[f"calm_{lookback}_{gate}_{r_hi}_{r_lo}"] = dict(
                        BASE, reserve_mwh=rule_reserve,
                        _rule=dict(kind="calm_release", lookback=lookback,
                                   gate=gate, r_hi=r_hi, r_lo=r_lo),
                    )
        for lookback in (12, 36):
            for gate, n in ((1000, 1), (1000, 3), (5000, 1)):
                for r_hi, r_lo in ((20, 16), (20, 12)):
                    out[f"count_{lookback}_{gate}_{n}_{r_hi}_{r_lo}"] = dict(
                        BASE, reserve_mwh=rule_reserve,
                        _rule=dict(kind="trail_count", lookback=lookback,
                                   gate=gate, n=n, r_hi=r_hi, r_lo=r_lo),
                    )
        for gate in (1500, 5000):
            for r_hi, r_lo in ((20, 16), (20, 12), (18, 16)):
                out[f"price_{gate}_{r_hi}_{r_lo}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="price_gate", gate=gate,
                               r_hi=r_hi, r_lo=r_lo),
                )
        for e_gate in (16, 18):
            for gate in (1000, 5000):
                for r_hi, r_lo in ((20, 16), (20, 12)):
                    out[f"soctrail_{e_gate}_{gate}_{r_hi}_{r_lo}"] = dict(
                        BASE, reserve_mwh=rule_reserve,
                        _rule=dict(kind="soc_trail", e_gate=e_gate, gate=gate,
                                   lookback=36, r_hi=r_hi, r_lo=r_lo),
                    )
        for base in (16, 18, 20):
            for slope in (-1.0, -0.5, 0.5, 1.0):
                out[f"socfloor_{base}_{slope}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="soc_linear_floor", base=base,
                               slope=slope, e_ref=16.0),
                )
    if phase in {"focused", "all"}:
        for e_ref in (16, 17, 18, 19):
            for slope in (-0.25, -0.5, -0.75, -1.0, -1.25, -1.5, -2.0, -3.0):
                out[f"ref{e_ref}_slope{slope}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="soc_linear_floor", base=16.0,
                               slope=slope, e_ref=float(e_ref)),
                )
        for e_gate in (17, 18, 19, 20):
            for r_low in (8, 10, 12, 14):
                out[f"step_{e_gate}_{r_low}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="step_release", e_gate=float(e_gate),
                               r_low=float(r_low), r_hi=16.0),
                )
        for lookback in (12, 36):
            for gate in (350, 1000, 1500, 5000):
                for slope in (-0.5, -1.0, -1.5):
                    out[f"relgate_{lookback}_{gate}_{slope}"] = dict(
                        BASE, reserve_mwh=rule_reserve,
                        _rule=dict(kind="soc_release_gate", lookback=lookback,
                                   gate=float(gate), base=16.0,
                                   slope=slope, e_ref=16.0, r_hi=16.0),
                    )
                for e_ref in (18, 19):
                    out[f"relgate_late_{lookback}_{gate}_{e_ref}"] = dict(
                        BASE, reserve_mwh=rule_reserve,
                        _rule=dict(kind="soc_release_gate", lookback=lookback,
                                   gate=float(gate), base=16.0,
                                   slope=-1.0, e_ref=float(e_ref), r_hi=16.0),
                    )
    if phase in {"extended", "all"}:
        for e_ref in (16, 17, 18, 19):
            for slope in (-3.5, -4.0, -5.0, -6.0, -8.0, -10.0, -20.0):
                out[f"ext_ref{e_ref}_slope{slope}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="soc_linear_floor", base=16.0,
                               slope=slope, e_ref=float(e_ref)),
                )
        for e_gate in (18, 19, 20):
            for r_low in (0, 2, 4, 6):
                out[f"extstep_{e_gate}_{r_low}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="step_release", e_gate=float(e_gate),
                               r_low=float(r_low), r_hi=16.0),
                )
        for gate in (1500, 5000):
            for slope in (-2.0, -3.0, -4.0):
                out[f"extgate_{gate}_{slope}"] = dict(
                    BASE, reserve_mwh=rule_reserve,
                    _rule=dict(kind="soc_release_gate", lookback=36,
                               gate=float(gate), base=16.0, slope=slope,
                               e_ref=16.0, r_hi=16.0),
                )
    return out


def run_one(task: tuple[str, str, dict]) -> dict:
    event, name, controller = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    event_row, daily, _ = evaluate_event(event, controller)
    daily = daily.copy()
    daily["event"] = event
    daily["controller"] = name
    return dict(
        event=event,
        controller=name,
        revenue=float(event_row["incremental_battery_aud"]),
        spike_revenue=float(event_row["spike_revenue_aud"]),
        spike_capture=float(event_row["spike_capture_ratio"]),
        cycles=float(event_row["cycles_efc"]),
        infeasible=int(event_row["infeasible_intervals"]),
        seconds=round(time.time() - t0, 2),
        daily=daily[["event", "controller", "date", "total_aud",
                      "operating_aud", "terminal_adjustment_aud",
                      "charge_mwh", "discharge_mwh", "spike_revenue_aud",
                      "infeasible"]].to_dict("records"),
    )


def paired_stats(gains: pd.DataFrame, seed: int = 20261111) -> dict:
    delta = gains.to_numpy(dtype=float)
    event_means = gains.groupby(level="event").mean().to_numpy(dtype=float)
    event_totals = gains.groupby(level="event").sum().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    n = len(delta)
    boots = np.array([rng.choice(delta, size=n, replace=True).mean()
                      for _ in range(20000)])
    cluster = np.array([
        rng.choice(event_means, size=len(event_means), replace=True).mean()
        for _ in range(20000)
    ])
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
        boot_mean_ci95=[float(np.quantile(boots, 0.025)),
                        float(np.quantile(boots, 0.975))],
        cluster_event_ci95=[float(np.quantile(cluster, 0.025)),
                            float(np.quantile(cluster, 0.975))],
        cvar90_day_gain=float(delta[delta <= q10].mean()),
        cvar95_day_gain=float(delta[delta <= q05].mean()),
        prob_day_loss=float((delta < 0).mean()),
        # Mean of within-event mean daily gains.  Kept for backward
        # compatibility but easy to confuse with an event total.
        mean_event_day_gain=float(event_means.mean()),
        event_mean_gain=float(event_means.mean()),
        event_min_gain=float(event_means.min()),
        event_wins=int((event_means > 0).sum()),
        # Event-level totals: the correct object for an AUD/event claim.
        mean_event_total_gain=float(event_totals.mean()),
        min_event_total_gain=float(event_totals.min()),
        event_total_wins=int((event_totals > 0).sum()),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all",
                        choices=["constant", "adaptive", "focused", "extended", "all"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tag", default="")
    parser.add_argument("--event-set", default="panel5",
                        choices=["panel5", "complement9", "all14"])
    parser.add_argument("--only", default="",
                        help="comma-separated controller names (scalar always kept)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    controllers = candidates(args.phase)
    # Scalar reference is always included.
    controllers = {"scalar_r16": dict(BASE, reserve_mwh=16.0), **controllers}
    if args.only:
        keep = {name.strip() for name in args.only.split(",") if name.strip()}
        controllers = {name: value for name, value in controllers.items()
                       if name in keep or name == "scalar_r16"}
    events = {"panel5": EVENTS, "complement9": EVENTS_COMPLEMENT9,
              "all14": EVENTS_ALL14}[args.event_set]
    tasks = [(event, name, controller)
             for event in events for name, controller in controllers.items()]
    print(f"phase={args.phase} event_set={args.event_set} "
          f"controllers={len(controllers)} runs={len(tasks)}", flush=True)
    rows = []
    day_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            daily = result.pop("daily")
            rows.append(result)
            day_rows.extend(daily)
            print(f"[{index:4d}/{len(tasks)}] {result['event']:38s} "
                  f"{result['controller']:28s} {result['revenue']:10.1f} "
                  f"{result['seconds']:5.1f}s", flush=True)

    events = pd.DataFrame(rows).sort_values(["event", "controller"])
    days = pd.DataFrame(day_rows).sort_values(["event", "controller", "date"])
    suffix = f"_{args.tag}" if args.tag else ""
    events.to_csv(OUT / f"v46_reserve_events{suffix}.csv", index=False)
    days.to_csv(OUT / f"v46_reserve_days{suffix}.csv", index=False)

    pivot = events.pivot(index="event", columns="controller", values="revenue")
    base = pivot["scalar_r16"]
    gains_event = pivot.sub(base, axis=0)
    day_pivot = days.pivot_table(index=["event", "date"],
                                 columns="controller", values="total_aud")
    day_gains = day_pivot.sub(day_pivot["scalar_r16"], axis=0)

    summary = []
    for name in controllers:
        stats = paired_stats(day_gains[name])
        event_gain = gains_event[name]
        summary.append(dict(
            controller=name,
            mean_revenue=float(pivot[name].mean()),
            min_revenue=float(pivot[name].min()),
            mean_event_gain=float(event_gain.mean()),
            min_event_gain=float(event_gain.min()),
            **stats,
        ))
    summary_frame = pd.DataFrame(summary).sort_values(
        ["mean_event_gain", "mean_day_gain"], ascending=False
    )
    summary_frame.to_csv(OUT / f"v46_reserve_summary{suffix}.csv", index=False)

    payload = dict(
        phase=args.phase,
        panel="reused V27 validation events; 5 events, 35 day blocks; not a fresh holdout",
        threshold=THRESHOLD,
        events=events,
        controllers=list(controllers),
        summary=summary_frame.to_dict("records"),
        conclusion=(
            "Systematic causal reserve sweep at the 5,000 AUD/MWh threshold. "
            "A state-dependent rule is promoted only if its paired day-level "
            "lower confidence bound is positive and it has no event-level "
            "loss against scalar R=16."
        ),
        caveats=(
            "Reused panel; no FWER claim.  The sweep is exploratory and "
            "multiple-comparison uncorrected.  Trailing-price rules use only "
            "prices up to t-1; current SOC is observed.  No future prices or "
            "event-end information are used."
        ),
    )
    (OUT / f"v46_reserve_summary{suffix}.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print("\nTop 15 by event gain:")
    print(summary_frame.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
