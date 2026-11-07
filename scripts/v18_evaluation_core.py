"""V18 evaluation core: causal terminal marking and frozen regime definitions.

The V17 evaluator used ``frame.RRP.iloc[:4032].median()`` for every regime.
That is causal for the V17/V14 starts (all >= 4032) but would leak future data
for a fresh window that begins at row 0.  This module makes the terminal mark
explicit and regime-specific.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from solar_bidding.dab_net import get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.model import Battery
from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.fcas import execute_joint
from solar_bidding.scenario_lp import (
    build_calibrated_heuristic_scenario_lp_bid,
    solve_hypograph_continuation_scenario_lp_bid,
)

ROOT = Path(__file__).resolve().parents[1]
DT_H = 5.0 / 60.0

BATTERY = Battery(
    power_mw=5.0,
    capacity_mwh=20.0,
    initial_mwh=10.0,
    eta_charge=0.94868,
    eta_discharge=0.94868,
    degradation_aud_mwh=10.0,
    connection_mw=5.0,
)

REGIMES: Dict[str, dict] = {
    "dec_2025": dict(
        label="December 2025 (extreme spikes)",
        path="data/expanded/december_stress/market.csv",
        start=8064,
        steps=2016,
        terminal_rule="first_4032",
    ),
    "jul_2025": dict(
        label="July 2025 (winter negative)",
        path="data/expanded/reserve_validation_2025_07/market.csv",
        start=6048,
        steps=2016,
        terminal_rule="first_4032",
    ),
    "oct_2026": dict(
        label="October 2026 (calm)",
        path="reports/mechanism_replication/calendar_01/market.csv",
        start=6048,
        steps=2016,
        terminal_rule="first_4032",
    ),
    "aug_2026": dict(
        label="August 2026 (late winter)",
        path="data/expanded/august/market.csv",
        start=4032,
        steps=2016,
        terminal_rule="first_4032",
    ),
    "mar_2026": dict(
        label="March 2026 (autumn calm)",
        path="data/expanded/march_confirmatory/market.csv",
        start=4032,
        steps=2016,
        terminal_rule="first_4032",
    ),
    "nov_2025": dict(
        label="November 2025 (pre-summer volatility)",
        path="data/expanded/november_dfl_stress/market.csv",
        start=4032,
        steps=2016,
        terminal_rule="first_4032",
    ),
    "fresh_nov_2026": dict(
        label="November 2026 (untouched fresh holdout)",
        path="data/expanded/november_fresh_2026/market.csv",
        start=288,
        steps=1440,
        terminal_rule="warmup_288",
    ),
    "oct_stress_2026": dict(
        label="October 2026 NEM stress (10 and 12 October events)",
        path="data/expanded/october_recent/market.csv",
        start=6048,
        steps=2016,
        terminal_rule="first_4032",
    ),
    "jun_stress_2025": dict(
        label="June 2025 NEM stress (12 June event)",
        path="data/expanded/inventory_june_2025/market.csv",
        start=2304,
        steps=2016,
        terminal_rule="prefix_before_start",
    ),
}

V17_TWO_WEEK_REGIMES = ("dec_2025", "jul_2025")
SIX_REGIMES = ("dec_2025", "jul_2025", "oct_2026", "aug_2026", "mar_2026", "nov_2025")
STRESS_REGIME = "oct_stress_2026"


def load_frame(regime: str) -> pd.DataFrame:
    entry = REGIMES[regime]
    frame = pd.read_csv(ROOT / entry["path"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    return frame


def terminal_mark(frame: pd.DataFrame, regime: str) -> float:
    rule = REGIMES[regime]["terminal_rule"]
    if rule == "first_4032":
        return float(frame.RRP.iloc[:4032].median())
    if rule == "warmup_288":
        return float(frame.RRP.iloc[:288].median())
    if rule == "prefix_before_start":
        return float(frame.RRP.iloc[: REGIMES[regime]["start"]].median())
    raise ValueError(rule)


def load_critic(path: Path, device: torch.device) -> ConcaveValueCritic:
    model = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False))
    model.eval()
    return model


def evaluate_critic_policy(
    critic: Optional[ConcaveValueCritic],
    frame: pd.DataFrame,
    start_idx: int,
    num_steps: int,
    battery: Battery,
    device: torch.device,
    *,
    terminal: float,
    is_heuristic: bool = False,
) -> Dict[str, float]:
    """Evaluate a critic policy in the certified scenario hypograph LP.

    This is the V17 evaluator with an explicit, causal terminal mark.  The
    stale V17 default (median of the first 4,032 rows regardless of start) is
    never used implicitly.
    """
    if critic is not None:
        critic.eval()
    energy = battery.initial_mwh
    rows = []
    passive_solar_aud = 0.0

    for i in range(num_steps):
        t = start_idx + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        cap = get_market_cap_for_timestamp(ts)

        solar_export = min(actual_solar, battery.connection_mw)
        passive_solar_aud += actual_p * solar_export * DT_H

        if is_heuristic:
            bid = build_calibrated_heuristic_scenario_lp_bid(
                frame, t, energy, battery, cap, beta_cvar=0.05
            )
        else:
            bid = solve_hypograph_continuation_scenario_lp_bid(
                frame, t, energy, battery, cap, critic=critic, device=device, beta_cvar=0.05
            )

        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=actual_p)
        ctrl = np.array([cleared_c, cleared_d, 0.0, energy, 0.0, 0.0])
        try:
            row = execute_joint(
                battery,
                energy,
                ctrl,
                actual_p,
                actual_q,
                actual_solar,
                0.0,
                recourse_curtailment=True,
            )
            rows.append(row)
            energy = row["energy_mwh"]
        except ValueError:
            rows.append(
                dict(
                    reward_aud=0.0,
                    energy_mwh=energy,
                    charge_mw=0.0,
                    discharge_mw=0.0,
                )
            )

    result = pd.DataFrame(rows)
    cash = float(result.reward_aud.sum())
    end_energy = float(result.energy_mwh.iloc[-1])
    net_val = cash + terminal * (end_energy - battery.initial_mwh)
    throughput = (result.charge_mw.sum() + result.discharge_mw.sum()) * DT_H
    efc = throughput / (2.0 * battery.capacity_mwh)
    incremental = net_val - passive_solar_aud

    return {
        "net_val_aud": net_val,
        "passive_solar_aud": passive_solar_aud,
        "incremental_battery_aud": incremental,
        "cycles_efc": efc,
        "throughput_mwh": throughput,
        "incremental_cap_eff": incremental / max(0.1, throughput),
        "total_cap_eff": net_val / max(0.1, throughput),
        "terminal_mark_aud": terminal,
        "final_energy_mwh": end_energy,
    }


def make_initial_critic(seed: int, device: torch.device) -> ConcaveValueCritic:
    """Exactly the construction used at the start of a V17 training run."""
    torch.manual_seed(seed)
    return ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)


def make_random_critic(seed: int, device: torch.device) -> ConcaveValueCritic:
    """The old V17 random baseline construction (seeds 900 + seed)."""
    torch.manual_seed(900 + seed)
    return ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)


def _evaluate_job(job: dict) -> dict:
    """Worker entry point for one (model, regime) evaluation."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    kind = job["model"]
    if kind == "checkpoint":
        critic = load_critic(Path(job["path"]), device)
        is_heuristic = False
    elif kind == "init":
        critic = make_initial_critic(int(job["seed"]), device)
        is_heuristic = False
    elif kind == "random":
        critic = make_random_critic(int(job["seed"]), device)
        is_heuristic = False
    elif kind == "heuristic":
        critic = None
        is_heuristic = True
    else:
        raise ValueError(kind)
    result = evaluate_on_regime(
        critic, job["regime"], device, is_heuristic=is_heuristic
    )
    return dict(job, **result)


def evaluate_jobs(jobs: list[dict], workers: int = 2) -> pd.DataFrame:
    """Evaluate independent (model, regime) jobs, optionally in parallel."""
    if workers <= 1:
        rows = [_evaluate_job(job) for job in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_evaluate_job, jobs))
    return pd.DataFrame(rows)


def evaluate_on_regime(
    critic: Optional[ConcaveValueCritic],
    regime: str,
    device: torch.device,
    *,
    is_heuristic: bool = False,
    frame: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    entry = REGIMES[regime]
    if frame is None:
        frame = load_frame(regime)
    mark = terminal_mark(frame, regime)
    result = evaluate_critic_policy(
        critic,
        frame,
        entry["start"],
        entry["steps"],
        BATTERY,
        device,
        terminal=mark,
        is_heuristic=is_heuristic,
    )
    result["regime"] = regime
    result["regime_label"] = entry["label"]
    result["start_index"] = entry["start"]
    result["steps"] = entry["steps"]
    return result
