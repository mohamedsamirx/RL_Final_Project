"""V25 frozen chronological test.

Loads the pre-cutoff tuning file, freezes every controller, and evaluates the
full post-cutoff panel.  The script writes:

- event-level results, daily results, and per-interval reserve duals;
- paired daily/event comparisons against the tuned scalar reserve;
- day-bootstrap and event-cluster-bootstrap confidence intervals;
- an integrity payload with infeasibility and dual-row counts.

No parameter is changed here.  Run ``v25_tune.py`` first.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from solar_bidding.model import DT

from v25_common import (
    CHECKPOINT,
    OUT,
    POWER_MW,
    TEST_EVENTS,
    evaluate_event,
    summarize_daily,
    summarize_events,
    write_json,
)

PRIOR_GRID4 = [(350.0, 12.0), (1500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)]
PRIOR_AUDIT = [(500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)]
PRIOR_V24_CURVE = [
    (350.0, 7.232718259820864),
    (1500.0, 7.23066009239329),
    (5000.0, 3.4120210057181333),
    (15000.0, 1.119695768596881),
]

BOOTSTRAP = 4000
SEED = 20261108


def _controller(
    name: str,
    *,
    value: str = "hand",
    base: float = 80.0,
    scarcity: float = 40.0,
    ladder=None,
    reserve_mwh: float = 0.0,
    beta_cvar: float = 0.05,
    kind: str = "lp",
    **extra,
) -> dict:
    payload = dict(
        name=name,
        kind=kind,
        value=value,
        base_value=float(base),
        scarcity_value=float(scarcity),
        ladder=ladder,
        reserve_mwh=float(reserve_mwh),
        beta_cvar=float(beta_cvar),
    )
    payload.update(extra)
    return payload


def build_controllers(tuning: dict) -> dict[str, dict]:
    base = float(tuning["hand_value"]["base_value"])
    scarcity = float(tuning["hand_value"]["scarcity_value"])
    scalar = float(tuning["scalar"]["reserve_mwh"])
    discrete = [tuple(item) for item in tuning["discrete"]["ladder"]]
    continuous = [tuple(item) for item in tuning["continuous"]["ladder"]]
    learned = [tuple(item) for item in tuning["learned_shield"]["ladder"]]
    quantile = tuning["quantile"]
    fixed = tuning["fixed"]
    fresh_critic = str(OUT / "checkpoints/critic_v25_seed_42.pt")
    prior_critic = str(CHECKPOINT)
    return {
        "scalar": _controller(
            "scalar", base=base, scarcity=scarcity, reserve_mwh=scalar
        ),
        "discrete": _controller(
            "discrete", base=base, scarcity=scarcity, ladder=discrete
        ),
        "continuous": _controller(
            "continuous", base=base, scarcity=scarcity, ladder=continuous
        ),
        "no_shield": _controller("no_shield", base=base, scarcity=scarcity, ladder=[]),
        "no_shield_risk": _controller(
            "no_shield_risk",
            base=base,
            scarcity=scarcity,
            ladder=[],
            beta_cvar=0.20,
        ),
        "learned_shield": _controller(
            "learned_shield",
            value="critic",
            ladder=learned,
            critic_path=fresh_critic,
        ),
        "learned_no_shield": _controller(
            "learned_no_shield",
            value="critic",
            ladder=[],
            critic_path=fresh_critic,
        ),
        "learned_shield_prior": _controller(
            "learned_shield_prior",
            value="critic",
            ladder=PRIOR_V24_CURVE,
            critic_path=prior_critic,
        ),
        "prior_grid4": _controller(
            "prior_grid4", base=base, scarcity=scarcity, ladder=PRIOR_GRID4
        ),
        "prior_audit": _controller(
            "prior_audit", base=base, scarcity=scarcity, ladder=PRIOR_AUDIT
        ),
        "prior_v24_curve": _controller(
            "prior_v24_curve", base=base, scarcity=scarcity, ladder=PRIOR_V24_CURVE
        ),
        "quantile": _controller(
            "quantile",
            base=base,
            scarcity=scarcity,
            kind="quantile",
            q_level=float(quantile["q_level"]),
            trigger=float(quantile["trigger"]),
            r_high=float(quantile["r_high"]),
            r_low=float(quantile["r_low"]),
        ),
        "fixed_threshold": _controller(
            "fixed_threshold",
            kind="fixed",
            value="none",
            base=base,
            scarcity=scarcity,
            reserve_mwh=6.0,
            charge_price=float(fixed["charge_price"]),
            ordinary_price=float(fixed["ordinary_price"]),
            spike_price=float(fixed["spike_price"]),
        ),
    }


def _test_job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    event_row, daily, intervals = evaluate_event(
        job["event"], job["controller"], collect_diagnostics=job["collect"]
    )
    event_row["controller"] = job["name"]
    daily["controller"] = job["name"]
    if intervals is not None:
        intervals["controller"] = job["name"]
        intervals["event"] = job["event"]
    return dict(
        event=event_row,
        daily=daily.to_dict("records"),
        intervals=None if intervals is None else intervals.to_dict("records"),
    )


def _bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    indices = rng.integers(0, len(values), size=(BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main(workers: int = 4) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tuning = json.loads((OUT / "v25_tuning.json").read_text())
    controllers = build_controllers(tuning)
    collect = {"scalar", "discrete", "continuous", "learned_shield"}

    jobs = [
        dict(
            name=name,
            event=event,
            controller=controller,
            collect=name in collect,
        )
        for name, controller in controllers.items()
        for event in TEST_EVENTS
    ]
    if workers <= 1:
        results = [_test_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_test_job, jobs))

    events = pd.DataFrame([result["event"] for result in results])
    daily = pd.DataFrame(
        [row for result in results for row in result["daily"]]
    )
    interval_rows = [
        row
        for result in results
        if result["intervals"] is not None
        for row in result["intervals"]
    ]
    intervals = pd.DataFrame(interval_rows)

    events.to_csv(OUT / "v25_test_events.csv", index=False)
    daily.to_csv(OUT / "v25_test_daily.csv", index=False)
    if len(intervals):
        intervals.to_csv(
            OUT / "v25_test_duals.csv.gz", index=False, compression="gzip"
        )

    event_summary = summarize_events(events)
    daily_summary = summarize_daily(daily)
    event_summary.to_csv(OUT / "v25_event_summary.csv", index=False)
    daily_summary.to_csv(OUT / "v25_daily_summary.csv", index=False)

    # Paired comparisons against the tuned scalar reserve.
    event_pivot = events.pivot(index="event", columns="controller", values="incremental_battery_aud")
    daily_pivot = daily.pivot(
        index=["event", "date"], columns="controller", values="operating_aud"
    )
    paired_rows = []
    rng = np.random.default_rng(SEED)
    for name in controllers:
        if name == "scalar":
            continue
        event_diff = (event_pivot[name] - event_pivot["scalar"]).dropna().to_numpy(float)
        daily_diff = (daily_pivot[name] - daily_pivot["scalar"]).dropna().to_numpy(float)
        day_lo, day_hi = _bootstrap_mean(daily_diff, rng)
        event_lo, event_hi = _bootstrap_mean(event_diff, rng)
        paired_rows.append(
            dict(
                controller=name,
                comparison="scalar",
                event_mean_difference_aud=float(np.mean(event_diff)),
                event_median_difference_aud=float(np.median(event_diff)),
                event_win_rate=float(np.mean(event_diff > 0)),
                event_bootstrap_ci_low=event_lo,
                event_bootstrap_ci_high=event_hi,
                day_mean_difference_aud=float(np.mean(daily_diff)),
                day_median_difference_aud=float(np.median(daily_diff)),
                day_win_rate=float(np.mean(daily_diff > 0)),
                day_bootstrap_ci_low=day_lo,
                day_bootstrap_ci_high=day_hi,
                days=int(len(daily_diff)),
                events=int(len(event_diff)),
            )
        )
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUT / "v25_paired_daily.csv", index=False)

    # Latest-window summary.  This is not a project-level blind holdout; the
    # report labels it as the latest, previously examined window.
    latest_events = events[events.latest].copy()
    latest_daily = daily[daily.event == "nov_2026"].copy()
    latest_event_summary = summarize_events(latest_events)
    latest_daily_summary = summarize_daily(latest_daily)
    latest_event_summary.to_csv(OUT / "v25_latest_event_summary.csv", index=False)
    latest_daily_summary.to_csv(OUT / "v25_latest_daily_summary.csv", index=False)

    # Dual integrity: one row per interval for each LP shield controller.
    dual_integrity = {}
    if len(intervals):
        for name, group in intervals.groupby("controller"):
            reference = group.max_dual_reserve_mwh.where(
                group.max_dual_aud_mwh > 0.0, group.price_band_reserve_mwh
            )
            power_limited = (reference > 0.0) & (
                (group.energy_before_mwh - reference) * 0.94868 / DT
                >= POWER_MW
            )
            dual_integrity[name] = dict(
                intervals=int(len(group)),
                lp_success_rate=float(group.lp_success.mean()),
                positive_dual_fraction=float((group.max_dual_aud_mwh > 0).mean()),
                binding_fraction=float((group.max_dual_aud_mwh > 0).mean()),
                tight_fraction=float((group.n_tight_rows > 0).mean()),
                power_limited_fraction=float(power_limited.mean()),
                above_floor_fraction=float(group.max_dual_above_floor.mean()),
                mean_reserve_derivative=float(
                    group.reserve_derivative_aud_mwh.mean()
                ),
                mean_max_dual=float(group.max_dual_aud_mwh.mean()),
                max_max_dual=float(group.max_dual_aud_mwh.max()),
            )

    payload = dict(
        cutoff=tuning["cutoff"],
        train_events=tuning["train_events"],
        validation_events=tuning["validation_events"],
        test_events=tuning["test_events"],
        controllers={name: {
            key: value
            for key, value in controller.items()
            if key not in {"_critic", "_reserve_cache"}
        } for name, controller in controllers.items()},
        tests=dict(
            n_controllers=len(controllers),
            n_events=len(TEST_EVENTS),
            n_runs=len(events),
            n_daily_rows=len(daily),
            total_infeasible_intervals=int(events.infeasible_intervals.sum()),
            event_dual_rows=int(len(intervals)),
        ),
        event_summary=event_summary.to_dict("records"),
        daily_summary=daily_summary.to_dict("records"),
        paired=paired.to_dict("records"),
        latest_event_summary=latest_event_summary.to_dict("records"),
        latest_daily_summary=latest_daily_summary.to_dict("records"),
        dual_integrity=dual_integrity,
    )
    write_json(OUT / "v25_test_summary.json", payload)
    print(json.dumps({key: payload[key] for key in ("tests", "dual_integrity")}, indent=2))
    print(event_summary.to_string(index=False))
    print(daily_summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
