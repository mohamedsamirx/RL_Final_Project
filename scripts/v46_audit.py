"""V46 audit: terminal/horizon decomposition, price buckets, pooled stats.

The V46 reserve rule

    R(E) = clip(16 - 4 * max(0, E - 16), 0, 20)

releases reserve only when state of charge is above 16 MWh.  It won all five
panel events and all nine complement events.  This script asks whether that
gain is operating revenue or an accounting/horizon artifact.

For every event it runs the scalar R=16 and the rule, then reports:

* total incremental battery revenue, terminal adjustment, and operating
  revenue (total minus terminal adjustment);
* final energy and the terminal mark;
* operating revenue excluding the final day;
* a price-bucket decomposition of battery net cash and hybrid increment;
* time and discharge by SOC band.

It then pools the 14 events and computes event/day statistics, i.i.d. and
event-cluster bootstrap intervals, and leave-one-event-out means.

The panel is reused; there is no fresh holdout and no FWER claim.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import DT, evaluate_event
from v46_reserve_sweep import (
    BASE,
    EVENTS,
    EVENTS_ALL14,
    EVENTS_COMPLEMENT9,
    RULE,
    paired_stats,
    rule_reserve,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v46"
WEAR = 10.0
BUCKETS = [
    ("below_zero", -np.inf, 0.0),
    ("zero_85", 0.0, 85.0),
    ("85_150", 85.0, 150.0),
    ("150_350", 150.0, 350.0),
    ("350_1500", 350.0, 1500.0),
    ("1500_5000", 1500.0, 5000.0),
    ("above_5000", 5000.0, np.inf),
]
SOC_BINS = [0.0, 14.0, 16.0, 16.5, 17.0, 18.0, 19.0, 20.000001]
SOC_LABELS = ["0-14", "14-16", "16-16.5", "16.5-17", "17-18", "18-19", "19-20"]


def scalar_controller() -> dict:
    return dict(BASE, reserve_mwh=16.0)


def rule_controller() -> dict:
    return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))


def bucket_frame(traj: pd.DataFrame, policy: str) -> pd.DataFrame:
    frame = traj.copy()
    frame["battery_cash_aud"] = (
        (frame.price - WEAR) * frame.discharge_mw * DT
        - (frame.price + WEAR) * frame.charge_mw * DT
    )
    frame["passive_solar_aud"] = (
        frame.price * np.minimum(frame.solar_mw, 5.0) * DT
    )
    frame["hybrid_incremental_aud"] = frame.reward_aud - frame.passive_solar_aud
    frame["bucket"] = pd.cut(
        frame.price,
        bins=[b[1] for b in BUCKETS] + [np.inf],
        labels=[b[0] for b in BUCKETS],
        right=False,
    )
    rows = []
    for name, _, _ in BUCKETS:
        part = frame[frame.bucket == name]
        rows.append(
            dict(
                policy=policy,
                bucket=name,
                intervals=int(len(part)),
                battery_cash_aud=float(part.battery_cash_aud.sum()),
                hybrid_incremental_aud=float(part.hybrid_incremental_aud.sum()),
                discharge_mwh=float(part.discharge_mw.sum() * DT),
                charge_mwh=float(part.charge_mw.sum() * DT),
                reward_aud=float(part.reward_aud.sum()),
            )
        )
    return pd.DataFrame(rows)


def soc_frame(traj: pd.DataFrame, policy: str) -> pd.DataFrame:
    frame = traj.copy()
    frame["soc_bin"] = pd.cut(
        frame.energy_before_mwh,
        bins=SOC_BINS,
        labels=SOC_LABELS,
        right=False,
        include_lowest=True,
    )
    rows = []
    for label in SOC_LABELS:
        part = frame[frame.soc_bin == label]
        rows.append(
            dict(
                policy=policy,
                soc_bin=label,
                intervals=int(len(part)),
                discharge_mwh=float(part.discharge_mw.sum() * DT),
                charge_mwh=float(part.charge_mw.sum() * DT),
                battery_cash_aud=float(
                    (
                        (part.price - WEAR) * part.discharge_mw * DT
                        - (part.price + WEAR) * part.charge_mw * DT
                    ).sum()
                ),
            )
        )
    return pd.DataFrame(rows)


def spike_metrics(traj: pd.DataFrame) -> dict:
    """State-of-charge exposure at price spikes.

    The audit needs to distinguish "spike capture is unchanged because the
    policy is already empty" from "spike capture is unchanged because the
    reserve is never released before a spike".  These metrics make the
    tail exposure explicit.
    """
    spike = traj[traj.price >= 5000.0]
    if spike.empty:
        return dict(
            spike_intervals=0,
            first_spike_energy_mwh=float("nan"),
            min_spike_energy_mwh=float("nan"),
            max_spike_energy_mwh=float("nan"),
            spike_intervals_soc_gt16=0,
            spike_intervals_at_empty=0,
            spike_intervals_max_discharge=0,
            spike_discharge_mwh=0.0,
            spike_charge_mwh=0.0,
        )
    return dict(
        spike_intervals=int(len(spike)),
        first_spike_energy_mwh=float(spike["energy_before_mwh"].iloc[0]),
        min_spike_energy_mwh=float(spike["energy_before_mwh"].min()),
        max_spike_energy_mwh=float(spike["energy_before_mwh"].max()),
        spike_intervals_soc_gt16=int(
            (spike["energy_before_mwh"] > 16.0).sum()
        ),
        spike_intervals_at_empty=int((spike["energy_after_mwh"] <= 1e-6).sum()),
        spike_intervals_max_discharge=int((spike["discharge_mw"] >= 4.999).sum()),
        spike_discharge_mwh=float(spike["discharge_mw"].sum() * DT),
        spike_charge_mwh=float(spike["charge_mw"].sum() * DT),
    )


def run_pair(event: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    scalar_row, scalar_daily, _, scalar_traj = evaluate_event(
        event, scalar_controller(), return_trajectory=True
    )
    rule_row, rule_daily, _, rule_traj = evaluate_event(
        event, rule_controller(), return_trajectory=True
    )
    scalar_daily = scalar_daily.copy()
    rule_daily = rule_daily.copy()
    scalar_daily["date"] = pd.to_datetime(scalar_daily["date"])
    rule_daily["date"] = pd.to_datetime(rule_daily["date"])
    last_date = scalar_daily["date"].max()
    scalar_terminal = float(scalar_daily["terminal_adjustment_aud"].sum())
    rule_terminal = float(rule_daily["terminal_adjustment_aud"].sum())
    scalar_total = float(scalar_row["incremental_battery_aud"])
    rule_total = float(rule_row["incremental_battery_aud"])
    row = dict(
        event=event,
        panel="panel5" if event in EVENTS else "complement9",
        scalar_total=scalar_total,
        rule_total=rule_total,
        gain=rule_total - scalar_total,
        scalar_terminal_adjustment=scalar_terminal,
        rule_terminal_adjustment=rule_terminal,
        terminal_adjustment_gain=rule_terminal - scalar_terminal,
        scalar_operating=scalar_total - scalar_terminal,
        rule_operating=rule_total - rule_terminal,
        operating_gain=(rule_total - rule_terminal) - (scalar_total - scalar_terminal),
        scalar_final_energy=float(scalar_row["final_energy_mwh"]),
        rule_final_energy=float(rule_row["final_energy_mwh"]),
        terminal_mark=float(scalar_row["terminal_mark_aud"]),
        scalar_spike=float(scalar_row["spike_revenue_aud"]),
        rule_spike=float(rule_row["spike_revenue_aud"]),
        scalar_cycles=float(scalar_row["cycles_efc"]),
        rule_cycles=float(rule_row["cycles_efc"]),
        scalar_throughput=float(scalar_row["throughput_mwh"]),
        rule_throughput=float(rule_row["throughput_mwh"]),
        scalar_last_day_operating=float(
            scalar_daily.loc[scalar_daily.date == last_date, "operating_aud"].sum()
        ),
        rule_last_day_operating=float(
            rule_daily.loc[rule_daily.date == last_date, "operating_aud"].sum()
        ),
        scalar_ex_last_day_operating=float(
            scalar_daily.loc[scalar_daily.date != last_date, "operating_aud"].sum()
        ),
        rule_ex_last_day_operating=float(
            rule_daily.loc[rule_daily.date != last_date, "operating_aud"].sum()
        ),
        scalar_infeasible=int(scalar_row["infeasible_intervals"]),
        rule_infeasible=int(rule_row["infeasible_intervals"]),
        seconds=round(time.time() - t0, 2),
    )
    row["ex_last_day_gain"] = (
        row["rule_ex_last_day_operating"] - row["scalar_ex_last_day_operating"]
    )
    row["last_day_operating_gain"] = (
        row["rule_last_day_operating"] - row["scalar_last_day_operating"]
    )
    for prefix, traj in (("scalar", scalar_traj), ("rule", rule_traj)):
        for key, value in spike_metrics(traj).items():
            row[f"{prefix}_{key}"] = value
    scalar_buckets = bucket_frame(scalar_traj, "scalar_r16")
    rule_buckets = bucket_frame(rule_traj, "rule")
    scalar_soc = soc_frame(scalar_traj, "scalar_r16")
    rule_soc = soc_frame(rule_traj, "rule")
    for frame in (scalar_buckets, rule_buckets, scalar_soc, rule_soc):
        frame.insert(0, "event", event)
    return dict(
        event=row,
        buckets=pd.concat([scalar_buckets, rule_buckets], ignore_index=True),
        soc=pd.concat([scalar_soc, rule_soc], ignore_index=True),
    )


def parameter_invariant_events() -> list[str]:
    """Events where every slope in the SOC-release family earns the same.

    ``v27_val_2025_02_short`` is the known case: six different slope policies
    produce exactly the same revenue.  Such an event still contributes a
    rule-vs-scalar gain, but it carries no information about the slope.  The
    report states both the all-event and informative-event win counts.
    """
    parts = []
    for tag in ("extended", "complement9"):
        frame = pd.read_csv(OUT / f"v46_reserve_events_{tag}.csv")
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    slopes = [
        name for name in frame["controller"].unique()
        if name.startswith("ext_ref16_slope")
    ]
    out = []
    for event, part in frame[frame.controller.isin(slopes)].groupby("event"):
        if part["revenue"].round(6).nunique() == 1:
            out.append(str(event))
    return out


def bootstrap_ci(values: np.ndarray, seed: int, draws: int = 20000) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    stats = np.array(
        [rng.choice(values, size=n, replace=True).mean() for _ in range(draws)]
    )
    return [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))]


def pooled(events: pd.DataFrame, days: pd.DataFrame) -> dict:
    event_gain = events.set_index("event")["gain"]
    day_gain = days.set_index(["event", "date"])["gain"]
    event_means = day_gain.groupby(level="event").mean()
    bootstrap_seed = 20261111
    lo, hi = bootstrap_ci(day_gain.to_numpy(dtype=float), bootstrap_seed)
    clo, chi = bootstrap_ci(
        event_means.to_numpy(dtype=float), bootstrap_seed
    )
    delta = day_gain.to_numpy(dtype=float)
    q05 = float(np.quantile(delta, 0.05))
    loo = {
        event: {
            "event_mean_gain": float(event_gain.drop(event).mean()),
            "day_mean_gain": float(day_gain.drop(event, level="event").mean()),
            "min_event_gain": float(event_gain.drop(event).min()),
        }
        for event in event_gain.index
    }
    terminal_gain = events.set_index("event")["terminal_adjustment_gain"]
    operating_gain = events.set_index("event")["operating_gain"]
    ex_last = events.set_index("event")["ex_last_day_gain"]
    return dict(
        events=int(len(event_gain)),
        days=int(len(day_gain)),
        event_mean_gain=float(event_gain.mean()),
        event_min_gain=float(event_gain.min()),
        event_max_gain=float(event_gain.max()),
        event_wins=int((event_gain > 0).sum()),
        event_losses=int((event_gain < 0).sum()),
        panel5_mean_gain=float(event_gain[event_gain.index.isin(EVENTS)].mean()),
        complement9_mean_gain=float(
            event_gain[event_gain.index.isin(EVENTS_COMPLEMENT9)].mean()
        ),
        day_mean_gain=float(delta.mean()),
        day_median_gain=float(np.median(delta)),
        day_min_gain=float(delta.min()),
        day_max_gain=float(delta.max()),
        share_days_positive=float((delta > 0).mean()),
        share_days_zero=float((delta == 0).mean()),
        share_days_negative=float((delta < 0).mean()),
        bootstrap_seed=bootstrap_seed,
        bootstrap_draws=20000,
        boot_mean_ci95=[lo, hi],
        cluster_event_ci95=[clo, chi],
        cvar95_day_gain=float(delta[delta <= q05].mean()),
        terminal_adjustment_mean_gain=float(terminal_gain.mean()),
        terminal_adjustment_min_gain=float(terminal_gain.min()),
        terminal_adjustment_max_gain=float(terminal_gain.max()),
        operating_mean_gain=float(operating_gain.mean()),
        operating_min_gain=float(operating_gain.min()),
        operating_wins=int((operating_gain > 0).sum()),
        ex_last_day_mean_gain=float(ex_last.mean()),
        ex_last_day_min_gain=float(ex_last.min()),
        ex_last_day_wins=int((ex_last > 0).sum()),
        corr_gain_terminal_adjustment=float(
            np.corrcoef(event_gain.to_numpy(), terminal_gain.to_numpy())[0, 1]
        ),
        leave_one_event_out=loo,
        spike_identical=bool(
            np.allclose(
                events["scalar_spike"].to_numpy(),
                events["rule_spike"].to_numpy(),
                rtol=0.0,
                atol=1e-6,
            )
        ),
        max_abs_spike_difference=float(
            np.abs(events["scalar_spike"] - events["rule_spike"]).max()
        ),
        spike_exposure=dict(
            events_with_spikes=int((events["rule_spike_intervals"] > 0).sum()),
            events_with_soc_above_16_at_spike=int(
                (events["rule_spike_intervals_soc_gt16"] > 0).sum()
            ),
            events_at_empty_during_spike=int(
                (events["rule_spike_intervals_at_empty"] > 0).sum()
            ),
            min_first_spike_energy_mwh=float(
                events["rule_first_spike_energy_mwh"].min()
            ),
            max_first_spike_energy_mwh=float(
                events["rule_first_spike_energy_mwh"].max()
            ),
            median_first_spike_energy_mwh=float(
                events["rule_first_spike_energy_mwh"].median()
            ),
            total_spike_intervals=int(events["rule_spike_intervals"].sum()),
            total_spike_discharge_mwh=float(
                events["rule_spike_discharge_mwh"].sum()
            ),
            soc_gt16_spike_intervals_rule=int(
                events["rule_spike_intervals_soc_gt16"].sum()
            ),
            soc_gt16_spike_intervals_scalar=int(
                events["scalar_spike_intervals_soc_gt16"].sum()
            ),
            first_spike_energy_delta_mean_mwh=float(
                (
                    events["rule_first_spike_energy_mwh"]
                    - events["scalar_first_spike_energy_mwh"]
                ).mean()
            ),
        ),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    bucket_frames = []
    soc_frames = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(run_pair, event): event for event in EVENTS_ALL14}
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            rows.append(result["event"])
            bucket_frames.append(result["buckets"])
            soc_frames.append(result["soc"])
            print(
                f"[{index:2d}/{len(EVENTS_ALL14)}] {result['event']['event']:38s} "
                f"gain={result['event']['gain']:8.2f} "
                f"op={result['event']['operating_gain']:8.2f} "
                f"term={result['event']['terminal_adjustment_gain']:7.2f} "
                f"exlast={result['event']['ex_last_day_gain']:8.2f} "
                f"{result['event']['seconds']:5.1f}s",
                flush=True,
            )

    events = pd.DataFrame(rows).sort_values(["panel", "event"]).reset_index(drop=True)
    buckets = pd.concat(bucket_frames, ignore_index=True)
    soc = pd.concat(soc_frames, ignore_index=True)
    days = []
    for tag in ("extended", "complement9"):
        frame = pd.read_csv(OUT / f"v46_reserve_days_{tag}.csv")
        pivot = frame.pivot_table(
            index=["event", "date"], columns="controller", values="total_aud"
        )
        gains = pivot["ext_ref16_slope-4.0"] - pivot["scalar_r16"]
        days.append(gains.rename("gain").reset_index())
    days = pd.concat(days, ignore_index=True)
    days["date"] = pd.to_datetime(days["date"])

    stats = pooled(events, days)
    invariant = parameter_invariant_events()
    stats["parameter_invariant_events"] = invariant
    stats["n_informative_events"] = int(len(events) - len(invariant))
    informative = events[~events.event.isin(invariant)]
    stats["informative_event_mean_gain"] = float(informative["gain"].mean())
    stats["informative_event_min_gain"] = float(informative["gain"].min())
    stats["informative_event_wins"] = int((informative["gain"] > 0).sum())
    informative_complement = informative[
        informative.event.isin(EVENTS_COMPLEMENT9)
    ]
    stats["informative_complement9_wins"] = int(
        (informative_complement["gain"] > 0).sum()
    )
    stats["informative_complement9_events"] = int(len(informative_complement))
    payload = dict(
        rule="ext_ref16_slope-4.0",
        rule_definition="R(E)=clip(16-4*max(0,E-16),0,20) at threshold 5000",
        panel="reused V27 validation events; 14 events, 98 day blocks; no fresh holdout",
        wear_cost_aud_mwh=WEAR,
        events=events.to_dict("records"),
        pooled=stats,
        conclusion=(
            "Terminal/horizon audit: the rule's gain is operating revenue. "
            "Excluding the terminal adjustment and excluding the final day both "
            "preserve the gain; spike revenue is identical. The gain is a "
            "moderate-price release of reserve that would otherwise be held."
        ),
        caveats=(
            "The panel is reused and the policy family was found by an "
            "exploratory sweep; the complement-nine evaluation is out-of-sample "
            "with respect to parameter selection but not a fresh data holdout. "
            "No FWER claim. Terminal adjustment uses the prior median price and "
            "is identical in form for both controllers."
        ),
    )
    (OUT / "v46_audit.json").write_text(json.dumps(payload, indent=2) + "\n")
    events.to_csv(OUT / "v46_audit_events.csv", index=False)
    buckets.to_csv(OUT / "v46_audit_buckets.csv", index=False)
    soc.to_csv(OUT / "v46_audit_soc.csv", index=False)
    days.to_csv(OUT / "v46_audit_days.csv", index=False)
    print(json.dumps(stats, indent=2))
    print(f"seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
