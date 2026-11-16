"""V49: counterfactual advantage of one boundary intervention.

At selected matched boundary states we compare two branches:

* **reference**: take the scalar R=16 bid at state s, then follow the scalar
  policy for the rest of the event;
* **intervention**: take the V46 bid at the same state s, then follow the same
  scalar policy afterward.

The realized advantage is

    A(s, a_V46) = sum(reward_intervention) - sum(reward_reference)
                  + terminal * (E_end_intervention - E_end_reference).

The future prices are used to *measure* the consequence, not to choose the
action online.  We compare A with the scalar reserve-row shadow price at s.
The question is whether local constraint sensitivity predicts long-term value.

This is a simulator diagnostic, not a new policy and not a causal theorem.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.fcas import execute_joint
from solar_bidding.model import DT
from v19_evaluation import get_market_cap_for_timestamp
from v25_common import _controller_bid, battery, evaluate_event, load_event
from v46_reserve_sweep import BASE, RULE, rule_reserve

OUT = Path(__file__).resolve().parents[1] / "reports/v49"
DELTA = battery().power_mw * DT / battery().eta_discharge


def scalar_controller() -> dict:
    return dict(BASE, reserve_mwh=16.0)


def rule_controller() -> dict:
    return dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))


def bid_stats(bid, diag: dict) -> dict:
    gen = list(bid.generation_bands)
    low = sum(float(b.mw) for b in gen if float(b.price_aud_mwh) < 5000.0)
    total = sum(float(b.mw) for b in gen)
    shadow = max(
        (float(d.get("shadow_price_aud_mwh", 0.0))
         for d in diag.get("reserve_duals", [])),
        default=0.0,
    )
    return dict(
        protected_mw=low,
        total_mw=total,
        shadow=shadow,
        protected_mwh=low * DT / 0.94868,
    )


def simulate_branch(
    event: str,
    t0: int,
    energy0: float,
    first_bid,
    reference: dict,
) -> dict:
    """Follow reference after forcing first_bid at t0."""
    frame, start, steps, terminal, spec = load_event(event)
    bat = battery()
    energy = float(energy0)
    rewards = []
    for t in range(int(t0), int(start + steps)):
        cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
        if t == int(t0):
            bid = first_bid
        else:
            bid = _controller_bid(reference, frame, t, energy, bat, cap)
        price = float(frame.RRP.iloc[t])
        reserve_price = float(frame.RAISE6SECRRP.iloc[t])
        solar = float(frame.solar_mw.iloc[t])
        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=price)
        control = np.array([cleared_c, cleared_d, 0.0, energy, 0.0, 0.0])
        row = execute_joint(
            bat,
            energy,
            control,
            price,
            reserve_price,
            solar,
            0.0,
            recourse_curtailment=True,
        )
        energy = float(row["energy_mwh"])
        rewards.append(float(row["reward_aud"]))
    return dict(
        reward_sum=float(np.sum(rewards)),
        final_energy=float(energy),
        terminal=float(terminal),
        n_intervals=int(len(rewards)),
    )


def run_state(task: tuple[str, int, float]) -> dict:
    event, t, energy = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    frame, start, steps, terminal, spec = load_event(event)
    bat = battery()
    cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
    scalar = scalar_controller()
    rule = rule_controller()
    diag_s: dict = {}
    diag_r: dict = {}
    bid_s = _controller_bid(scalar, frame, t, energy, bat, cap, diag=diag_s)
    bid_r = _controller_bid(rule, frame, t, energy, bat, cap, diag=diag_r)
    ss = bid_stats(bid_s, diag_s)
    rr = bid_stats(bid_r, diag_r)
    price = float(frame.RRP.iloc[t])
    clear_s, clear_sd = clear_bdu_bid(bid_s, spot_price=price)
    clear_r, clear_rd = clear_bdu_bid(bid_r, spot_price=price)
    cleared_difference = float(clear_rd - clear_sd)
    cleared_charge_difference = float(clear_r - clear_s)
    action_differs = bool(
        abs(cleared_difference) > 1e-9
        or abs(cleared_charge_difference) > 1e-9
    )

    ref = simulate_branch(event, t, energy, bid_s, scalar)
    inter = simulate_branch(event, t, energy, bid_r, scalar)
    advantage = (
        inter["reward_sum"] - ref["reward_sum"]
        + terminal * (inter["final_energy"] - ref["final_energy"])
    )
    released_mwh = max(0.0, rr["protected_mwh"] - ss["protected_mwh"])
    local_estimate = ss["shadow"] * released_mwh
    return dict(
        event=event,
        t=int(t),
        energy=float(energy),
        price=price,
        cleared_discharge_difference_mw=cleared_difference,
        cleared_charge_difference_mw=cleared_charge_difference,
        action_differs=action_differs,
        scalar_protected_mw=ss["protected_mw"],
        rule_protected_mw=rr["protected_mw"],
        protected_difference_mw=rr["protected_mw"] - ss["protected_mw"],
        released_mwh=released_mwh,
        scalar_shadow=ss["shadow"],
        rule_shadow=rr["shadow"],
        local_estimate_aud=local_estimate,
        reference_reward=ref["reward_sum"],
        intervention_reward=inter["reward_sum"],
        reference_final_energy=ref["final_energy"],
        intervention_final_energy=inter["final_energy"],
        advantage_aud=float(advantage),
        advantage_per_released_mwh=(
            float(advantage / released_mwh) if released_mwh > 1e-12 else np.nan
        ),
        n_intervals=ref["n_intervals"],
    )


def select_states() -> list[tuple[str, int, float]]:
    path = OUT.parent / "v47/v47_matched_states.csv"
    if not path.exists():
        raise SystemExit(f"missing corrected matched-state table: {path}")
    frame = pd.read_csv(path)
    boundary = frame[frame.band == "boundary"]
    states = []
    for event, part in boundary.groupby("event"):
        row = part.sort_values("protected_difference", ascending=False).iloc[0]
        states.append((str(event), int(row.t), float(row.energy)))
    return states


def scan_event(event: str) -> list[dict]:
    """Find boundary states whose bid difference actually clears."""
    path = OUT.parent / "v47/v47_matched_states.csv"
    frame = pd.read_csv(path)
    part = frame[(frame.event == event) & (frame.band == "boundary")]
    market, start, steps, terminal, spec = load_event(event)
    bat = battery()
    scalar = scalar_controller()
    rule = rule_controller()
    rows = []
    for row in part.itertuples():
        t = int(row.t)
        energy = float(row.energy)
        cap = get_market_cap_for_timestamp(pd.to_datetime(market.timestamp.iloc[t]))
        bid_s = _controller_bid(scalar, market, t, energy, bat, cap)
        bid_r = _controller_bid(rule, market, t, energy, bat, cap)
        price = float(market.RRP.iloc[t])
        cs, ds = clear_bdu_bid(bid_s, spot_price=price)
        cr, dr = clear_bdu_bid(bid_r, spot_price=price)
        diff = float(dr - ds)
        cdiff = float(cr - cs)
        if abs(diff) > 1e-6 or abs(cdiff) > 1e-6:
            rows.append(
                dict(
                    event=event,
                    t=t,
                    energy=energy,
                    price=price,
                    cleared_discharge_difference_mw=diff,
                    cleared_charge_difference_mw=cdiff,
                )
            )
    return rows


def scan_states(max_per_event: int = 2) -> list[tuple[str, int, float]]:
    from v46_reserve_sweep import EVENTS_ALL14

    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(scan_event, event): event for event in EVENTS_ALL14}
        for future in as_completed(futures):
            rows.extend(future.result())
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v49_action_states.csv", index=False)
    selected = []
    for event, part in frame.groupby("event"):
        part = part.assign(
            abs_diff=part.cleared_discharge_difference_mw.abs()
            + part.cleared_charge_difference_mw.abs()
        ).sort_values("abs_diff", ascending=False)
        for row in part.head(max_per_event).itertuples():
            selected.append((str(event), int(row.t), float(row.energy)))
    print(f"scanned action-differing states: {len(frame)}; selected {len(selected)}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--scan", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v49_advantage.csv"
    if args.reuse and path.exists():
        results = pd.read_csv(path)
    else:
        states = scan_states() if args.scan else select_states()
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_state, state): state for state in states}
            for i, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                rows.append(result)
                print(
                    f"[{i:2d}/{len(states)}] {result['event']:38s} "
                    f"E={result['energy']:.3f} shadow={result['scalar_shadow']:.2f} "
                    f"A={result['advantage_aud']:.2f}",
                    flush=True,
                )
        results = pd.DataFrame(rows).sort_values("event")
        results.to_csv(path, index=False)

    x = results.scalar_shadow.to_numpy(dtype=float)
    y = results.advantage_aud.to_numpy(dtype=float)
    both = np.corrcoef(x, y)[0, 1] if len(x) > 2 else float("nan")
    from scipy.stats import spearmanr

    rho = spearmanr(x, y).statistic if len(x) > 2 else float("nan")
    action = results[results.action_differs.astype(bool)]
    ax = action.scalar_shadow.to_numpy(dtype=float)
    ay = action.advantage_aud.to_numpy(dtype=float)
    action_stats = dict(
        states=int(len(action)),
        mean_advantage=float(ay.mean()) if len(ay) else float("nan"),
        min_advantage=float(ay.min()) if len(ay) else float("nan"),
        max_advantage=float(ay.max()) if len(ay) else float("nan"),
        positive=int((ay > 0).sum()),
        negative=int((ay < 0).sum()),
        mean_shadow=float(ax.mean()) if len(ax) else float("nan"),
        spearman=(
            float(spearmanr(ax, ay).statistic)
            if len(ax) > 2
            else float("nan")
        ),
        rows=action.to_dict("records"),
    )
    confusion = dict(
        shadow_pos_adv_pos=int(((x > 0) & (y > 0)).sum()),
        shadow_pos_adv_neg=int(((x > 0) & (y <= 0)).sum()),
        shadow_zero_adv_pos=int(((x <= 0) & (y > 0)).sum()),
        shadow_zero_adv_neg=int(((x <= 0) & (y <= 0)).sum()),
    )
    action_path = OUT / "v49_action_states.csv"
    action_total = (
        int(len(pd.read_csv(action_path))) if action_path.exists() else int(len(results))
    )
    payload = dict(
        method="one-step boundary intervention followed by the scalar reference",
        selection_mode="cleared-action scan" if args.scan else "one maximum-protected state per event",
        action_states_total=action_total,
        delta_mwh=float(DELTA),
        states=int(len(results)),
        mean_advantage=float(y.mean()),
        median_advantage=float(np.median(y)),
        min_advantage=float(y.min()),
        max_advantage=float(y.max()),
        positive_advantage=int((y > 0).sum()),
        negative_advantage=int((y < 0).sum()),
        mean_shadow=float(x.mean()),
        pearson_shadow_advantage=float(both),
        spearman_shadow_advantage=float(rho),
        confusion=confusion,
        action_differs_states=int(len(action)),
        action_differs_summary=action_stats,
        results=results.to_dict("records"),
        conclusion=(
            "The reserve shadow price is a local marginal value of relaxing "
            "the protected-band row. If its correlation with the realized "
            "one-step advantage is weak, local constraint sensitivity is not "
            "sufficient for deciding whether to release reserve."
        ),
        caveats=(
            "Counterfactual simulator replay on the reused V27 events. Future "
            "prices are used to measure consequences, not to choose actions. "
            "The branch changes one interval and then follows the scalar "
            "reference; it is not a full policy optimization. Small sample."
        ),
    )
    (OUT / "v49_advantage.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print("\nResults:")
    print(results[[
        "event", "energy", "price", "protected_difference_mw",
        "scalar_shadow", "advantage_aud", "advantage_per_released_mwh",
    ]].to_string(index=False))
    print(
        f"\nmean A={y.mean():.3f}, positive={int((y>0).sum())}/{len(y)}, "
        f"pearson={both:.3f}, spearman={rho:.3f}"
    )
    print("confusion", confusion)


if __name__ == "__main__":
    main()
