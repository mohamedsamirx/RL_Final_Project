"""Export verified V49 data for the interactive research website.

The browser never solves an LP.  It selects precomputed arrays from this file.
Every trace is produced by the same simulator and LP code used in the reports:

* three policies: scalar R=16, tuned constant R=15.80, V46 SOC release;
* three reused V27 events, seven days / 2016 five-minute intervals each;
* two full remaining-event counterfactual forks from February 2024;
* a 14-event paired experiment atlas;
* actual optimizer-generated bid curves at selected states;
* compact inverse-optimization certificates.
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
from solar_bidding.scenario_lp import DEFAULT_P_C_GRID
from v19_evaluation import get_market_cap_for_timestamp
from v25_common import _controller_bid, battery, evaluate_event, load_event
from v46_reserve_sweep import BASE, RULE, rule_reserve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "website/v49_data.json"
ADVANTAGE = ROOT / "reports/v49/v49_advantage.csv"
V47_EVENTS = ROOT / "reports/v47/v47_scalar_events.csv"
V46_AUDIT = ROOT / "reports/v46/v46_audit.json"
V49 = ROOT / "reports/v49"
GRID_D = np.array([85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0])
GRID_C = np.asarray(DEFAULT_P_C_GRID, dtype=float)

EVENTS = [
    ("v27_val_2024_02_cluster", "2024_02_cluster", "February 2024 · clustered scarcity", 516),
    ("v27_val_2024_11_long", "2024_11_long", "November 2024 · long stress", 2216),
    ("v27_val_2025_04_short", "2025_04_short", "April 2025 · short cluster", 1073),
]
POLICIES = [
    ("scalar", "Scalar R = 16", dict(BASE, reserve_mwh=16.0)),
    ("constant", "Tuned constant R = 15.80", dict(BASE, reserve_mwh=15.80)),
    ("rule", "V46 SOC release", dict(BASE, reserve_mwh=rule_reserve, _rule=dict(RULE))),
]
COUNTERFACTUAL_TS = [443, 516]
BID_ENERGIES = [16.05, 16.10, 16.20]


def rounded(values) -> list[float]:
    return [round(float(x), 6) for x in values]


def extract_q(bid) -> tuple[np.ndarray, np.ndarray]:
    qd = np.zeros(len(GRID_D))
    qc = np.zeros(len(GRID_C))
    for band in bid.generation_bands:
        idx = int(np.argmin(np.abs(GRID_D - float(band.price_aud_mwh))))
        qd[idx] += float(band.mw)
    for band in bid.consumption_bands:
        idx = int(np.argmin(np.abs(GRID_C - float(band.price_aud_mwh))))
        qc[idx] += float(band.mw)
    return qd, qc


def event_trace(event: str, controller: dict) -> tuple[dict, dict]:
    event_row, daily, intervals, frame = evaluate_event(
        event, controller, return_trajectory=True
    )
    terminal = float(event_row["terminal_mark_aud"])
    initial = float(battery().initial_mwh)
    energy = frame.energy_after_mwh.to_numpy(float)
    reward = frame.reward_aud.to_numpy(float)
    cumulative = np.cumsum(reward)
    trace = dict(
        energy=rounded(energy),
        charge=rounded(frame.charge_mw),
        discharge=rounded(frame.discharge_mw),
        reward=rounded(reward),
        cumulative=rounded(cumulative),
        cumulative_net=rounded(cumulative + terminal * (energy - initial)),
    )
    payload = dict(
        net_val_aud=round(float(event_row["net_val_aud"]), 6),
        operating_aud=round(float(cumulative[-1]), 6),
        terminal_adjustment_aud=round(
            float(event_row["terminal_mark_aud"]) * float(energy[-1] - initial), 6
        ),
        passive_solar_aud=round(float(event_row["passive_solar_aud"]), 6),
        terminal_mark_aud=round(terminal, 6),
        final_energy_mwh=round(float(event_row["final_energy_mwh"]), 6),
        infeasible_intervals=int(event_row["infeasible_intervals"]),
        cycles_efc=round(float(event_row["cycles_efc"]), 6),
    )
    return trace, payload


def branch_trace(event: str, t0: int, energy0: float, first_bid) -> dict:
    """Roll the branch to the end of the event, including the terminal mark."""
    frame, start, steps, terminal, spec = load_event(event)
    bat = battery()
    scalar = dict(BASE, reserve_mwh=16.0)
    energy = float(energy0)
    rows = []
    stop = int(start + steps)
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
        terminal_mark_aud=round(float(terminal), 6),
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
    final_adjustment = float(terminal) * (
        inter["energy"][-1] - ref["energy"][-1]
    )
    reconciled = (
        inter["cumulative"][-1] - ref["cumulative"][-1] + final_adjustment
    )
    if abs(reconciled - float(row.advantage_aud)) > 2e-4:
        raise ValueError(
            f"counterfactual t={t} does not reconcile: "
            f"{reconciled} vs {float(row.advantage_aud)}"
        )
    return dict(
        t=int(t),
        event_index=int(t - start),
        energy0=round(energy0, 6),
        price0=round(float(frame.RRP.iloc[t]), 6),
        terminal_mark_aud=round(float(terminal), 6),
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


def experiment_rows() -> list[dict]:
    frame = pd.read_csv(V47_EVENTS)
    audit = json.loads(V46_AUDIT.read_text())
    audit_by_event = {row["event"]: row for row in audit["events"]}
    rows = []
    for event, part in frame.groupby("event"):
        meta = audit_by_event[event]
        terminal = float(meta["terminal_mark"])
        spec = load_event(event)[4]
        policies = {}
        for policy, controller in (
            ("scalar", "const_16.00"),
            ("constant", "const_15.80"),
            ("rule", "rule"),
        ):
            row = part[part.controller == controller].iloc[0]
            net = float(row.revenue)
            terminal_adjustment = terminal * (float(row.final_energy) - 10.0)
            operating = net - terminal_adjustment
            policies[policy] = dict(
                operating_aud=round(operating, 6),
                terminal_adjustment_aud=round(terminal_adjustment, 6),
                net_aud=round(net, 6),
                spike_aud=round(float(row.spike), 6),
                cycles_efc=round(float(row.cycles), 6),
                final_energy_mwh=round(float(row.final_energy), 6),
            )
        if abs(policies["rule"]["net_aud"] - float(meta["rule_total"])) > 1e-3:
            raise ValueError(f"rule net mismatch for {event}")
        if abs(policies["scalar"]["net_aud"] - float(meta["scalar_total"])) > 1e-3:
            raise ValueError(f"scalar net mismatch for {event}")
        rows.append(
            dict(
                event=event,
                label=spec["label"],
                date=spec["start"],
                panel="selection5" if meta["panel"] == "panel5" else "complement9",
                policies=policies,
            )
        )
    rows.sort(key=lambda item: item["date"])
    return rows


def bid_grid() -> dict:
    out = {}
    for event, key, label, t in EVENTS:
        frame, start, steps, terminal, spec = load_event(event)
        bat = battery()
        cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
        price = float(frame.RRP.iloc[t])
        energies = {}
        for energy in BID_ENERGIES:
            policies = {}
            for policy, policy_label, controller in POLICIES:
                diag: dict = {}
                bid = _controller_bid(controller, frame, t, energy, bat, cap, diag=diag)
                qd, qc = extract_q(bid)
                cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=price)
                protected_mw = float(qd[GRID_D < 5000.0].sum())
                shadow = max(
                    (
                        float(item.get("shadow_price_aud_mwh", 0.0))
                        for item in diag.get("reserve_duals", [])
                    ),
                    default=0.0,
                )
                reserve_rows = diag.get("reserve_duals", [])
                reserve = (
                    float(reserve_rows[0].get("reserve_mwh", 0.0))
                    if reserve_rows
                    else 0.0
                )
                policies[policy] = dict(
                    label=policy_label,
                    qd=rounded(qd),
                    qc=rounded(qc),
                    price_aud_mwh=round(price, 6),
                    cleared_charge_mw=round(float(cleared_c), 6),
                    cleared_discharge_mw=round(float(cleared_d), 6),
                    protected_mw=round(protected_mw, 6),
                    reserve_mwh=round(reserve, 6),
                    shadow_aud_mwh=round(shadow, 6),
                )
            energies[str(energy)] = dict(energy=energy, policies=policies)
        out[key] = dict(
            event=event,
            label=label,
            t=int(t),
            time=str(frame.timestamp.iloc[t]),
            price_aud_mwh=round(price, 6),
            energies=energies,
        )
    return out


def inverse_payload() -> dict:
    reduced = json.loads((V49 / "v49_representability.json").read_text())
    full = json.loads((V49 / "v49_representability_full.json").read_text())
    joint = json.loads((V49 / "v49_representability_joint.json").read_text())
    robust = json.loads((V49 / "v49_representability_joint_robust.json").read_text())
    event_labels = {event: label for event, key, label, t in EVENTS}
    joint_rows = []
    for row in joint["rows"]:
        joint_rows.append(
            dict(
                event=row["event"],
                label=event_labels.get(row["event"], row["event"]),
                t=row["t"],
                slope_cap=row["slope_cap"],
                slack=round(float(row["slack"]), 6),
                status=row["status"],
                converged=bool(row["cvar_converged"]),
                selection_fixed=bool(row["cvar_selection_fixed"]),
                max_supergradient=(
                    None
                    if row["max_supergradient"] is None
                    else round(float(row["max_supergradient"]), 6)
                ),
            )
        )
    states = {}
    for row in joint["rows"]:
        if row["event"] in states:
            continue
        states[row["event"]] = dict(
            label=event_labels.get(row["event"], row["event"]),
            t=row["t"],
            states=[
                dict(
                    energy=state["energy"],
                    qd=state["qd"],
                    qc=state["qc"],
                    q_sum_d=state["q_sum_d"],
                    q_sum_c=state["q_sum_c"],
                )
                for state in row["states"]
            ],
        )
    return dict(
        reduced=[
            dict(
                event=row["event"],
                label=event_labels.get(row["event"], row["event"]),
                t=row["t"],
                slack=round(float(row["slack"]), 6),
                representable=bool(row["representable"]),
            )
            for row in reduced["results"]
        ],
        full=[
            dict(
                event=row["event"],
                label=event_labels.get(row["event"], row["event"]),
                t=row["t"],
                slack=round(float(row["slack"]), 6),
                forward_verified=bool(row["forward_verified"]),
                objective_regret=round(
                    float(row["forward_check"]["objective_regret_aud"]), 9
                ),
                max_q_difference=round(
                    float(row["forward_check"]["max_abs_q_difference"]), 9
                ),
            )
            for row in full["results"]
        ],
        joint=joint_rows,
        states=states,
        summary=dict(
            n_tests=joint["n_tests"],
            n_converged=joint["n_converged"],
            n_nonrepresentable=joint["n_joint_nonrepresentable"],
            n_unconverged=joint["n_unconverged"],
            robust_tests=robust["n_tests"],
            robust_converged=robust["n_converged"],
            robust_unconverged=robust["n_unconverged"],
            robust_representable=robust["n_joint_representable"],
        ),
        cvar=dict(
            finite_aud=18.1904761905,
            continuous_aud=24.7065155,
            bracket=[24.7065155467, 24.7065155772],
            worst_bid=[0.0, 0.57, 4.43, 0.0, 0.0, 5.0],
            worst_energy_mwh=4.0,
            scope="3 scenarios · 2 energies · 6 bands · mean-CVaR beta=0.5 alpha=0.2",
        ),
    )


def main() -> None:
    bat = battery()
    data: dict = dict(
        schema=2,
        timezone="NEM / UTC+10 (fixed; no browser conversion)",
        battery=dict(
            capacity_mwh=bat.capacity_mwh,
            power_mw=bat.power_mw,
            connection_mw=bat.connection_mw,
            eta_charge=bat.eta_charge,
            eta_discharge=bat.eta_discharge,
            degradation_aud_mwh=bat.degradation_aud_mwh,
            initial_mwh=bat.initial_mwh,
            delta_mwh=5 * (1 / 12) / bat.eta_discharge,
        ),
        events={},
        counterfactuals={},
        experiment=experiment_rows(),
        bids=bid_grid(),
        inverse=inverse_payload(),
        source_sha256={},
    )
    for event, key, label, _ in EVENTS:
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
        print(f"exported full counterfactual t={t}")
    print(f"exported {len(data['experiment'])} experiment events")
    print(f"exported {len(data['bids'])} bid-grid events")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
