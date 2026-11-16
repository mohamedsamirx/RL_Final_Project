"""V49: decompose the worst delayed-spike loss interval by interval.

V47 reported a 1,636.33 AUD loss for the 24 h delayed-spike case on the cliff
event, with 1,792.61 AUD less "spike revenue".  The aggregate spike metric
includes every interval priced at or above 5,000, not only the inserted spike.
This script decomposes the difference into:

* the inserted spike interval;
* other spike intervals;
* non-spike intervals;
* the terminal adjustment.

It also compares inserted prices 5,000 / 10,000 / 20,000 to check whether the
reported invariance is a real quantity effect or a different trajectory effect.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import EVENTS, evaluate_event
from v46_reserve_sweep import BASE, RULE, rule_reserve
from v47_spike_stress import first_divergence, make_stress_frame

OUT = Path(__file__).resolve().parents[1] / "reports/v49"
BASE_EVENT = "v27_val_2025_06_long_highopp"
DELAY = 288
PRICES = [5000.0, 10000.0, 20000.0]


def scalar() -> dict:
    return dict(BASE, reserve_mwh=16.0)


def rule() -> dict:
    return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))


def decompose(price: float) -> dict:
    info = first_divergence(BASE_EVENT)
    name, spec, spike_idx = make_stress_frame(info, DELAY, price)
    EVENTS[name] = spec
    scalar_row, _, _, scalar_traj = evaluate_event(
        name, scalar(), return_trajectory=True
    )
    rule_row, _, _, rule_traj = evaluate_event(
        name, rule(), return_trajectory=True
    )
    start = int(info["start"])
    frame = pd.DataFrame(
        dict(
            timestamp=scalar_traj.timestamp,
            price=scalar_traj.price,
            scalar_reward=scalar_traj.reward_aud,
            rule_reward=rule_traj.reward_aud,
            scalar_discharge=scalar_traj.discharge_mw,
            rule_discharge=rule_traj.discharge_mw,
            scalar_energy=scalar_traj.energy_before_mwh,
            rule_energy=rule_traj.energy_before_mwh,
        )
    )
    frame["t"] = np.arange(len(frame)) + start
    frame["delta_reward"] = frame.rule_reward - frame.scalar_reward
    frame["inserted"] = frame.t == int(spike_idx)
    frame["spike"] = frame.price >= 5000.0
    inserted = frame[frame.inserted].iloc[0]
    term_delta = float(
        info["terminal"]
        * (
            rule_traj.energy_after_mwh.iloc[-1]
            - scalar_traj.energy_after_mwh.iloc[-1]
        )
    )
    reward_delta = float(frame.delta_reward.sum())
    total_delta = float(
        rule_row["incremental_battery_aud"]
        - scalar_row["incremental_battery_aud"]
    )
    by_group = {
        "inserted_spike": float(frame.loc[frame.inserted, "delta_reward"].sum()),
        "other_spikes": float(
            frame.loc[frame.spike & ~frame.inserted, "delta_reward"].sum()
        ),
        "non_spikes": float(frame.loc[~frame.spike, "delta_reward"].sum()),
        "all_spikes": float(frame.loc[frame.spike, "delta_reward"].sum()),
        "all_rewards": reward_delta,
        "terminal_adjustment": term_delta,
        "total": total_delta,
    }
    worst = frame.sort_values("delta_reward").head(20)
    return dict(
        inserted_price=float(price),
        inserted_index=int(spike_idx),
        inserted_timestamp=str(inserted.timestamp),
        inserted_price_observed=float(inserted.price),
        inserted_scalar_discharge_mw=float(inserted.scalar_discharge),
        inserted_rule_discharge_mw=float(inserted.rule_discharge),
        inserted_scalar_energy_mwh=float(inserted.scalar_energy),
        inserted_rule_energy_mwh=float(inserted.rule_energy),
        inserted_delta_reward=float(inserted.delta_reward),
        by_group=by_group,
        total_event_delta=total_delta,
        worst_intervals=worst.to_dict("records"),
        top_negative_noninserted=frame[
            ~frame.inserted
        ].sort_values("delta_reward").head(10).to_dict("records"),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [decompose(price) for price in PRICES]
    payload = dict(
        base_event=BASE_EVENT,
        delay_intervals=DELAY,
        prices=PRICES,
        decompositions=rows,
        conclusion=(
            "The inserted-spike delta is compared with the aggregate spike "
            "delta. If the inserted interval does not explain the aggregate, "
            "the 1,792.61 AUD cannot be attributed to the inserted spike; the "
            "loss is a trajectory effect that appears at other spike or "
            "non-spike intervals."
        ),
        caveats=(
            "Synthetic price modification on a reused historical event. The "
            "decomposition is exact for the simulated trajectory but is not a "
            "market-probability estimate."
        ),
    )
    (OUT / "v49_spike_decomposition.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    flat = []
    for row in rows:
        flat.append(
            dict(price=row["inserted_price"], **row["by_group"])
        )
    table = pd.DataFrame(flat)
    table.to_csv(OUT / "v49_spike_decomposition.csv", index=False)
    print(table.to_string(index=False))
    for row in rows:
        print(
            f"\nprice={row['inserted_price']:.0f} inserted delta="
            f"{row['inserted_delta_reward']:.3f} "
            f"scalar_dis={row['inserted_scalar_discharge_mw']:.3f} "
            f"rule_dis={row['inserted_rule_discharge_mw']:.3f} "
            f"energy scalar/rule={row['inserted_scalar_energy_mwh']:.3f}/"
            f"{row['inserted_rule_energy_mwh']:.3f}"
        )
        print("top non-inserted negative:")
        print(
            pd.DataFrame(row["top_negative_noninserted"])[[
                "t", "price", "delta_reward", "spike",
                "scalar_discharge", "rule_discharge",
            ]].to_string(index=False)
        )


if __name__ == "__main__":
    main()
