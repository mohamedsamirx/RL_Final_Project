"""V26 frozen test: strict chronology, causal DC-PCIS, LOO shield selections.

The test panel is the unchanged 14 post-cutoff windows.  All V26 parameters are
frozen before this script runs.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from solar_bidding.model import DT

from v25_common import (
    CHECKPOINT,
    POWER_MW,
    summarize_daily,
    summarize_events,
    write_json,
)
from v25_test import _bootstrap_mean, _test_job
from v25_3_test import _cluster_bootstrap_mean, _signflip_p_value
from v26_common import OUT, TEST, critic_path

PRIOR_V24_CURVE = [
    (350.0, 7.232718259820864),
    (1500.0, 7.23066009239329),
    (5000.0, 3.4120210057181333),
    (15000.0, 1.119695768596881),
]
BOOTSTRAP = 4000
SEED = 20261108
COLLECT = {
    "scalar",
    "continuous",
    "learned_ensemble",
    "dc_static",
    "dc_pcis",
    "dc_dual_only",
    "dc_price_only",
}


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


def _dc_controller(payload: dict, name: str, config: dict) -> dict:
    return dict(
        name=name,
        kind="dc_pcis",
        value="critic_ensemble",
        critic_paths=payload["critic_paths"],
        baseline_ladder=payload["baseline_ladder"],
        beta_cvar=0.05,
        dc_mode=config["mode"],
        dc_value_mode=config.get(
            "value_mode", "risk_only" if config["mode"] == "dual" else "mean"
        ),
        dc_kappa=float(config["kappa"]),
        dc_eta=float(config["eta"]),
        dc_cadence=int(config["cadence"]),
        dc_step_cap=float(config["step_cap"]),
        dc_scale=50.0,
        dc_gamma=float(config["gamma"]),
        dc_max_delta=float(config["max_delta"]),
    )


def build_controllers(
    tuning: dict, dc_tuning: dict, loo: dict | None = None
) -> dict[str, dict]:
    base = float(tuning["hand_value"]["base_value"])
    scarcity = float(tuning["hand_value"]["scarcity_value"])
    scalar = float(tuning["scalar"]["reserve_mwh"])
    discrete = [tuple(item) for item in tuning["discrete"]["ladder"]]
    continuous = [tuple(item) for item in tuning["continuous"]["ladder"]]
    quantile = tuning["quantile"]
    fixed = tuning["fixed"]
    ensemble_paths = tuning["critic_paths"]
    controllers = {
        "scalar": _controller(
            "scalar", base=base, scarcity=scarcity, reserve_mwh=scalar
        ),
        "discrete": _controller(
            "discrete", base=base, scarcity=scarcity, ladder=discrete
        ),
        "continuous": _controller(
            "continuous", base=base, scarcity=scarcity, ladder=continuous
        ),
        "no_shield": _controller(
            "no_shield", base=base, scarcity=scarcity, ladder=[]
        ),
        "no_shield_risk": _controller(
            "no_shield_risk",
            base=base,
            scarcity=scarcity,
            ladder=[],
            beta_cvar=0.20,
        ),
        "quantile": _controller(
            "quantile",
            base=base,
            scarcity=scarcity,
            kind="quantile",
            q_level=float(quantile["q_level"]),
            trigger=float(quantile.get("trigger", 1000.0)),
            r_high=float(quantile["r_high"]),
            r_low=float(quantile.get("r_low", 0.0)),
            mode=quantile.get("mode", "relative"),
            long_window=int(quantile.get("long_window", 864)),
            ratio=float(quantile.get("ratio", 1.0)),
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
        "learned_ensemble": _controller(
            "learned_ensemble",
            value="critic_ensemble",
            critic_paths=ensemble_paths,
            ladder=[tuple(item) for item in tuning["learned_ensemble"]["ladder"]],
        ),
        "dc_static": _controller(
            "dc_static",
            value="critic_ensemble",
            critic_paths=ensemble_paths,
            ladder=[tuple(item) for item in dc_tuning["baseline_ladder"]],
        ),
        "dc_pcis": _dc_controller(dc_tuning, "dc_pcis", dc_tuning["full"]),
        "dc_dual_only": _dc_controller(
            dc_tuning, "dc_dual_only", dc_tuning["dual_only"]
        ),
        "dc_price_only": _dc_controller(
            dc_tuning, "dc_price_only", dc_tuning["price_only"]
        ),
        "prior_v24_curve": _controller(
            "prior_v24_curve", base=base, scarcity=scarcity, ladder=PRIOR_V24_CURVE
        ),
        "prior_critic_prior_curve": _controller(
            "prior_critic_prior_curve",
            value="critic",
            critic_path=str(CHECKPOINT),
            ladder=PRIOR_V24_CURVE,
        ),
    }
    for row in tuning["learned_seeds"]:
        seed = int(row["seed"])
        controllers[f"learned_seed_{seed}"] = _controller(
            f"learned_seed_{seed}",
            value="critic",
            critic_path=critic_path(seed),
            ladder=[tuple(item) for item in json.loads(row["ladder_json"])],
        )
    if loo:
        for name, ladder in loo["selected_ladders"].items():
            controllers[name] = _controller(
                name,
                base=base,
                scarcity=scarcity,
                ladder=[tuple(item) for item in ladder],
            )
    return controllers


def main(workers: int = 4) -> None:
    tuning = json.loads((OUT / "v26_tuning.json").read_text())
    dc_tuning = json.loads((OUT / "v26_dc_tuning.json").read_text())
    loo_path = OUT / "v26_loo.json"
    loo = json.loads(loo_path.read_text()) if loo_path.exists() else None
    controllers = build_controllers(tuning, dc_tuning, loo)
    jobs = [
        dict(
            name=name,
            event=event,
            controller=controller,
            collect=name in COLLECT,
        )
        for name, controller in controllers.items()
        for event in TEST
    ]
    if workers <= 1:
        results = [_test_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_test_job, jobs))

    events = pd.DataFrame([result["event"] for result in results])
    daily = pd.DataFrame([row for result in results for row in result["daily"]])
    interval_rows = [
        row
        for result in results
        if result["intervals"] is not None
        for row in result["intervals"]
    ]
    intervals = pd.DataFrame(interval_rows)
    events.to_csv(OUT / "v26_test_events.csv", index=False)
    daily.to_csv(OUT / "v26_test_daily.csv", index=False)
    if len(intervals):
        intervals.to_csv(
            OUT / "v26_test_duals.csv.gz", index=False, compression="gzip"
        )

    event_summary = summarize_events(events)
    daily_summary = summarize_daily(daily)
    event_summary.to_csv(OUT / "v26_event_summary.csv", index=False)
    daily_summary.to_csv(OUT / "v26_daily_summary.csv", index=False)

    event_pivot = events.pivot(
        index="event", columns="controller", values="incremental_battery_aud"
    )
    daily_pivot = daily.pivot(
        index=["event", "date"], columns="controller", values="operating_aud"
    )
    rng = np.random.default_rng(SEED)

    def paired_row(name: str, reference: str) -> dict:
        event_diff = (
            event_pivot[name] - event_pivot[reference]
        ).dropna().to_numpy(float)
        daily_diff = (
            daily_pivot[name] - daily_pivot[reference]
        ).dropna().to_numpy(float)
        daily_frame = (
            (daily_pivot[name] - daily_pivot[reference]).dropna().reset_index()
        )
        daily_frame.columns = ["event", "date", "diff"]
        day_lo, day_hi = _bootstrap_mean(daily_diff, rng)
        cluster_lo, cluster_hi = _cluster_bootstrap_mean(daily_frame, rng)
        event_lo, event_hi = _bootstrap_mean(event_diff, rng)
        return dict(
            controller=name,
            comparison=reference,
            event_mean_difference_aud=float(np.mean(event_diff)),
            event_median_difference_aud=float(np.median(event_diff)),
            event_win_rate=float(np.mean(event_diff > 0)),
            event_signflip_p=_signflip_p_value(event_diff),
            event_bootstrap_ci_low=event_lo,
            event_bootstrap_ci_high=event_hi,
            day_mean_difference_aud=float(np.mean(daily_diff)),
            day_median_difference_aud=float(np.median(daily_diff)),
            day_win_rate=float(np.mean(daily_diff > 0)),
            day_bootstrap_ci_low=day_lo,
            day_bootstrap_ci_high=day_hi,
            day_cluster_ci_low=cluster_lo,
            day_cluster_ci_high=cluster_hi,
            days=int(len(daily_diff)),
            events=int(len(event_diff)),
        )

    paired = pd.DataFrame(
        [paired_row(name, "scalar") for name in controllers if name != "scalar"]
    )
    order = paired.event_signflip_p.sort_values().index
    m = len(order)
    adjusted = np.ones(m)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * float(paired.at[index, "event_signflip_p"]))
        running = max(running, value)
        adjusted[index] = running
    paired["event_signflip_holm_p"] = adjusted
    paired.to_csv(OUT / "v26_paired_daily.csv", index=False)

    ablations = pd.DataFrame(
        [
            paired_row("dc_pcis", "dc_static"),
            paired_row("dc_pcis", "dc_dual_only"),
            paired_row("dc_pcis", "dc_price_only"),
            paired_row("dc_pcis", "continuous"),
            paired_row("learned_ensemble", "continuous"),
            paired_row("continuous", "prior_v24_curve"),
        ]
    )
    ablations.to_csv(OUT / "v26_ablation_paired.csv", index=False)

    seed_names = [name for name in controllers if name.startswith("learned_seed_")]
    seed_rows = []
    for name in seed_names:
        group = events[events.controller == name]
        seed_rows.append(
            dict(
                controller=name,
                event_mean=float(group.incremental_battery_aud.mean()),
                event_min=float(group.incremental_battery_aud.min()),
                stress_total=float(
                    group.loc[group.regime == "stress", "incremental_battery_aud"].sum()
                ),
                calm_total=float(
                    group.loc[group.regime == "calm", "incremental_battery_aud"].sum()
                ),
            )
        )
    seed_table = pd.DataFrame(seed_rows)
    seed_table.to_csv(OUT / "v26_seed_test_summary.csv", index=False)
    seed_summary = dict(
        n_seeds=len(seed_table),
        event_mean_mean=float(seed_table.event_mean.mean()),
        event_mean_sd=float(seed_table.event_mean.std(ddof=1)),
        event_mean_min=float(seed_table.event_mean.min()),
        event_mean_max=float(seed_table.event_mean.max()),
        stress_total_mean=float(seed_table.stress_total.mean()),
        stress_total_sd=float(seed_table.stress_total.std(ddof=1)),
        calm_total_mean=float(seed_table.calm_total.mean()),
        calm_total_sd=float(seed_table.calm_total.std(ddof=1)),
    )

    dual_integrity = {}
    if len(intervals):
        for name, group in intervals.groupby("controller"):
            if name in {"dc_pcis", "dc_dual_only", "dc_price_only"}:
                reference = group.dc_active_reserve_mwh
            else:
                reference = group.max_dual_reserve_mwh.where(
                    group.max_dual_aud_mwh > 0.0, group.price_band_reserve_mwh
                )
            power_limited = (reference > 0.0) & (
                (group.energy_before_mwh - reference) * 0.94868 / DT
                >= POWER_MW
            )
            positive = group.max_dual_aud_mwh > 0.0
            dual_integrity[name] = dict(
                intervals=int(len(group)),
                lp_success_rate=float(group.lp_success.mean()),
                positive_dual_fraction=float(positive.mean()),
                tight_fraction=float((group.n_tight_rows > 0).mean()),
                power_limited_fraction=float(power_limited.mean()),
                above_floor_fraction=float(group.max_dual_above_floor.mean()),
                above_floor_fraction_positive=float(
                    group.loc[positive, "max_dual_above_floor"].mean()
                )
                if positive.any()
                else float("nan"),
                mean_reserve_derivative=float(
                    group.reserve_derivative_aud_mwh.mean()
                ),
                mean_max_dual=float(group.max_dual_aud_mwh.mean()),
                max_max_dual=float(group.max_dual_aud_mwh.max()),
                dc_updated_fraction=float(group.dc_updated.mean()),
            )

    payload = dict(
        cutoff=tuning["cutoff"],
        train_events=tuning["train_events"],
        baseline_validation_events=tuning["baseline_validation_events"],
        shield_validation_events=tuning["shield_validation_events"],
        test_events=list(TEST),
        controllers={
            name: {
                key: value
                for key, value in controller.items()
                if key not in {"_critic", "_critics", "_state", "_reserve_cache"}
            }
            for name, controller in controllers.items()
        },
        tests=dict(
            n_controllers=len(controllers),
            n_events=len(TEST),
            n_runs=len(events),
            n_daily_rows=len(daily),
            total_infeasible_intervals=int(events.infeasible_intervals.sum()),
            event_dual_rows=int(len(intervals)),
            loo_included=bool(loo),
        ),
        event_summary=event_summary.to_dict("records"),
        daily_summary=daily_summary.to_dict("records"),
        paired=paired.to_dict("records"),
        ablations=ablations.to_dict("records"),
        seed_test_summary=seed_summary,
        seed_test_table=seed_table.to_dict("records"),
        dual_integrity=dual_integrity,
    )
    write_json(OUT / "v26_test_summary.json", payload)
    print(
        json.dumps(
            {"tests": payload["tests"], "dual_integrity": dual_integrity}, indent=2
        )
    )
    print(event_summary.to_string(index=False))
    print(daily_summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(workers=args.workers)
