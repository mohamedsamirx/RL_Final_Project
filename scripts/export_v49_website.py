"""Export compact, verified V49 traces for the interactive research website.

The browser never solves an LP.  It selects precomputed arrays from this file.
Every trace is produced by the same simulator used in the V49 reports:

* three policies: scalar R=16, tuned constant R=15.80, V46 SOC release;
* three reused V27 events, seven days / 2016 five-minute intervals each;
* two matched-state counterfactual forks from February 2024, where the
  reference and intervention branches share the same initial state.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.fcas import execute_joint
from solar_bidding.model import DT
from v19_evaluation import get_market_cap_for_timestamp
from v25_common import _controller_bid, battery, evaluate_event, load_event
from v46_reserve_sweep import BASE, RULE, rule_reserve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "website/v49_data.json"
ADVANTAGE = ROOT / "reports/v49/v49_advantage.csv"

EVENTS = [
    ("v27_val_2024_02_cluster", "2024_02_cluster", "February 2024 · clustered scarcity"),
    ("v27_val_2024_11_long", "2024_11_long", "November 2024 · long stress"),
    ("v27_val_2025_04_short", "2025_04_short", "April 2025 · short cluster"),
]
POLICIES = [
    ("scalar", "Scalar R = 16", dict(BASE, reserve_mwh=16.0)),
    ("constant", "Tuned constant R = 15.80", dict(BASE, reserve_mwh=15.80)),
    ("rule", "V46 SOC release", dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))),
]
COUNTERFACTUAL_TS = [443, 516]


def rounded(values) -> list[float]:
    return [round(float(x), 6) for x in values]


def event_trace(event: str, controller: dict) -> tuple[dict, dict]:
    event_row, daily, intervals, frame = evaluate_event(
        event, controller, return_trajectory=True
    )
    trace = dict(
        energy=rounded(frame.energy_after_mwh),
        charge=rounded(frame.charge_mw),
        discharge=rounded(frame.discharge_mw),
        reward=rounded(frame.reward_aud),
    )
    trace["cumulative"] = rounded(np.cumsum(frame.reward_aud.to_numpy(float)))
    payload = dict(
        net_val_aud=round(float(event_row["net_val_aud"]), 6),
        passive_solar_aud=round(float(event_row["passive_solar_aud"]), 6),
        terminal_mark_aud=round(float(event_row["terminal_mark_aud"]), 6),
        final_energy_mwh=round(float(event_row["final_energy_mwh"]), 6),
        infeasible_intervals=int(event_row["infeasible_intervals"]),
        cycles_efc=round(float(event_row["cycles_efc"]), 6),
    )
    return trace, payload


def branch_trace(
    event: str,
    t0: int,
    energy0: float,
    first_bid,
    horizon: int = 288,
) -> dict:
    frame, start, steps, terminal, spec = load_event(event)
    bat = battery()
    scalar = dict(BASE, reserve_mwh=16.0)
    energy = float(energy0)
    rows = []
    stop = min(int(t0) + horizon, int(start + steps))
    for t in range(int(t0), stop):
        cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
        bid = first_bid if t == int(t0) else _controller_bid(
            scalar, frame, t, energy, bat, cap
        )
        price = float(frame.RRP.iloc[t])
        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=price)
        row = execute_joint(
            bat,
            energy,
            np.array([cleared_c, cleared_d, 0.0, energy, 0.0, 0.0]),
            price,
            float(frame.RAISE6SECRRP.iloc[t]),
            float(frame.solar_mw.iloc[t]),
            0.0,
            recourse_curtailment=True,
        )
        energy = float(row["energy_mwh"])
        rows.append(
            dict(
                energy=energy,
                charge=float(row.get("charge_mw", cleared_c)),
                discharge=float(row.get("discharge_mw", cleared_d)),
                reward=float(row["reward_aud"]),
            )
        )
    cumulative = np.cumsum([r["reward"] for r in rows])
    return dict(
        energy=rounded([r["energy"] for r in rows]),
        charge=rounded([r["charge"] for r in rows]),
        discharge=rounded([r["discharge"] for r in rows]),
        reward=rounded([r["reward"] for r in rows]),
        cumulative=rounded(cumulative),
        horizon=len(rows),
    )


def counterfactual_payload(event: str, t: int) -> dict:
    frame, start, steps, terminal, spec = load_event(event)
    bat = battery()
    advantage = pd.read_csv(ADVANTAGE)
    row = advantage[(advantage.event == event) & (advantage.t == t)].iloc[0]
    energy0 = float(row.energy)
    cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
    scalar = dict(BASE, reserve_mwh=16.0)
    rule = dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))
    bid_s = _controller_bid(scalar, frame, t, energy0, bat, cap)
    bid_r = _controller_bid(rule, frame, t, energy0, bat, cap)
    ref = branch_trace(event, t, energy0, bid_s)
    inter = branch_trace(event, t, energy0, bid_r)
    return dict(
        t=int(t),
        event_index=int(t - start),
        energy0=round(energy0, 6),
        price0=round(float(frame.RRP.iloc[t]), 6),
        shadow_aud_mwh=round(float(row.scalar_shadow), 6),
        cleared_delta_mw=round(float(row.cleared_discharge_difference_mw), 6),
        advantage_aud=round(float(row.advantage_aud), 6),
        reference=ref,
        intervention=inter,
        note=(
            "Retrospective counterfactual. Future prices are used to measure "
            "the consequence, not to choose the intervention."
        ),
    )


def main() -> None:
    bat = battery()
    data: dict = dict(
        schema=1,
        battery=dict(
            capacity_mwh=bat.capacity_mwh,
            power_mw=bat.power_mw,
            connection_mw=bat.connection_mw,
            eta_charge=bat.eta_charge,
            eta_discharge=bat.eta_discharge,
            degradation_aud_mwh=bat.degradation_aud_mwh,
            initial_mwh=bat.initial_mwh,
        ),
        events={},
        counterfactuals={},
        source_sha256={},
    )
    for event, key, label in EVENTS:
        frame, start, steps, terminal, spec = load_event(event)
        first_ts = pd.to_datetime(frame.timestamp.iloc[start])
        times = [
            (first_ts + pd.Timedelta(minutes=5 * i)).strftime("%Y-%m-%dT%H:%M:%S")
            for i in range(steps)
        ]
        prices = rounded(frame.RRP.iloc[start : start + steps])
        entry = dict(
            event=event,
            label=label,
            start=times[0],
            start_index=int(start),
            times=times,
            prices=prices,
            terminal_mark_aud=round(float(terminal), 6),
            steps=steps,
            policies={},
        )
        for policy, policy_label, controller in POLICIES:
            trace, summary = event_trace(event, controller)
            summary["label"] = policy_label
            entry["policies"][policy] = dict(summary=summary, trace=trace)
        data["events"][key] = entry
        data["source_sha256"][event] = hashlib.sha256(
            (ROOT / spec["path"]).read_bytes()
        ).hexdigest()
        print(f"exported {event}: {steps} intervals x {len(POLICIES)} policies")

    for t in COUNTERFACTUAL_TS:
        data["counterfactuals"][f"t{t}"] = counterfactual_payload(
            "v27_val_2024_02_cluster", t
        )
        print(f"exported counterfactual t={t}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
