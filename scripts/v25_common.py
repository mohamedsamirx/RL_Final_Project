"""Shared V25 chronological protocol, controllers and metrics.

V25 fixes the V24 evaluation protocol in three ways:

1. every tuning window ends before the test cutoff;
2. the continuous shield is frozen before the test windows are touched;
3. per-interval LP duals are recorded from the actual reserve rows, not
   reconstructed from a one-step formula.

The module is deliberately self-contained so the V24 scripts remain unchanged
and reproducible.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from solar_bidding.baseline_bids import GRID6, fixed_threshold_bid, heuristic_value_cuts
from solar_bidding.bdu_bidding import BDUBid
from solar_bidding.dab_net import extract_causal_features
from solar_bidding.model import Battery, DT
from solar_bidding.scenario_lp import extract_trailing_scenarios, solve_hypograph_continuation_scenario_lp_bid

from v19_evaluation import evaluate_with_trajectory, stress_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v25_chronological"
CUTOFF = pd.Timestamp("2025-11-01", tz="Etc/GMT-10")
CAPACITY = 20.0
POWER_MW = 5.0
THRESHOLDS = (350.0, 1500.0, 5000.0, 15000.0)
SPIKE_THRESHOLD = 5000.0
CHECKPOINT = ROOT / "reports/v19_stress_dfl/checkpoints/qp_grid6_seed_42.pt"

# Event definitions.  Train and validation are strictly before CUTOFF.  Test
# windows start on or after CUTOFF.  The November 2026 window is the only one
# that was never examined in an earlier project version; the report labels it
# explicitly rather than treating the whole panel as fresh.
EVENTS: dict[str, dict] = {
    "jan_2025": dict(
        path="data/expanded/reserve_validation_2025_01/market.csv",
        start="2025-01-15",
        steps=2016,
        role="train",
        label="Jan 2025",
    ),
    "feb_2025": dict(
        path="data/expanded/inventory_february_2025/market.csv",
        start="2025-02-01",
        steps=2016,
        role="train",
        label="Feb 2025",
    ),
    "apr_2025": dict(
        path="data/expanded/reserve_validation_2025_04/market.csv",
        start="2025-04-05",
        steps=2016,
        role="train",
        label="Apr 2025",
    ),
    "feb_2025_long": dict(
        path="data/expanded/inventory_february_2025/market.csv",
        start="2025-02-01",
        steps=2592,
        role="v26_shield",
        label="Feb 2025 (9 days)",
    ),
    "jun_2025": dict(
        path="data/expanded/inventory_june_2025/market.csv",
        start="2025-06-10",
        steps=2016,
        role="validation",
        label="Jun 2025",
    ),
    "jul_2025": dict(
        path="data/expanded/reserve_validation_2025_07/market.csv",
        start="2025-07-21",
        steps=2016,
        role="validation",
        label="Jul 2025",
    ),
    "sep_2025": dict(
        path="data/expanded/october_fcas_fresh/market.csv",
        start="2025-09-20",
        steps=2016,
        role="validation",
        label="Sep 2025",
    ),
    "oct_2025": dict(
        path="data/expanded/october_fcas_fresh/market.csv",
        start="2025-10-05",
        steps=2016,
        role="validation",
        label="Oct 2025",
    ),
    "nov_2025": dict(
        path="data/expanded/november_dfl_stress/market.csv",
        start="2025-11-01",
        steps=2016,
        role="test",
        label="Nov 2025",
    ),
    "nov_2025_stress": dict(
        path="data/expanded/november_dfl_stress/market.csv",
        start="2025-11-20",
        steps=2016,
        role="v26_test",
        label="Nov 2025 stress",
    ),
    "v27_val_2024_06_calm": dict(
        path="data/expanded/v27_events/v27_val_2024_06_calm/market.csv",
        start="2024-06-03",
        steps=2016,
        role="v27_validation",
        label="2024-06 calm",
    ),
    "v27_val_2024_01_long_moderate": dict(
        path="data/expanded/v27_events/v27_val_2024_01_long_moderate/market.csv",
        start="2024-01-20",
        steps=2016,
        role="v27_validation",
        label="2024-01 long moderate",
    ),
    "v27_val_2024_02_cluster": dict(
        path="data/expanded/v27_events/v27_val_2024_02_cluster/market.csv",
        start="2024-02-23",
        steps=2016,
        role="v27_validation",
        label="2024-02 clustered",
    ),
    "v27_val_2024_08_highopp": dict(
        path="data/expanded/v27_events/v27_val_2024_08_highopp/market.csv",
        start="2024-08-04",
        steps=2016,
        role="v27_validation",
        label="2024-08 high-opportunity",
    ),
    "v27_val_2024_05_long_highopp": dict(
        path="data/expanded/v27_events/v27_val_2024_05_long_highopp/market.csv",
        start="2024-05-07",
        steps=2016,
        role="v27_validation",
        label="2024-05 long high-opportunity",
    ),
    "v27_val_2024_09_single15k": dict(
        path="data/expanded/v27_events/v27_val_2024_09_single15k/market.csv",
        start="2024-09-28",
        steps=2016,
        role="v27_validation",
        label="2024-09 single 15k",
    ),
    "v27_val_2024_11_long": dict(
        path="data/expanded/v27_events/v27_val_2024_11_long/market.csv",
        start="2024-11-26",
        steps=2016,
        role="v27_validation",
        label="2024-11 long",
    ),
    "v27_val_2024_12_short": dict(
        path="data/expanded/v27_events/v27_val_2024_12_short/market.csv",
        start="2024-12-05",
        steps=2016,
        role="v27_validation",
        label="2024-12 short cluster",
    ),
    "v27_val_2025_02_short": dict(
        path="data/expanded/v27_events/v27_val_2025_02_short/market.csv",
        start="2025-02-04",
        steps=2016,
        role="v27_validation",
        label="2025-02 short cluster",
    ),
    "v27_val_2025_03_cluster": dict(
        path="data/expanded/v27_events/v27_val_2025_03_cluster/market.csv",
        start="2025-03-14",
        steps=2016,
        role="v27_validation",
        label="2025-03 clustered",
    ),
    "v27_val_2025_04_short": dict(
        path="data/expanded/v27_events/v27_val_2025_04_short/market.csv",
        start="2025-04-08",
        steps=2016,
        role="v27_validation",
        label="2025-04 short cluster",
    ),
    "v27_val_2025_05_long": dict(
        path="data/expanded/v27_events/v27_val_2025_05_long/market.csv",
        start="2025-05-12",
        steps=2016,
        role="v27_validation",
        label="2025-05 long",
    ),
    "v27_val_2025_06_long_highopp": dict(
        path="data/expanded/v27_events/v27_val_2025_06_long_highopp/market.csv",
        start="2025-06-11",
        steps=2016,
        role="v27_validation",
        label="2025-06 long high-opportunity",
    ),
    "v27_val_2025_10_single20k": dict(
        path="data/expanded/v27_events/v27_val_2025_10_single20k/market.csv",
        start="2025-10-09",
        steps=2016,
        role="v27_validation",
        label="2025-10 single 20k",
    ),

    "dec_2025_calm": dict(
        path="data/expanded/december_confirmatory/market.csv",
        start="2025-12-01",
        steps=2016,
        role="test",
        label="Dec 2025 calm",
    ),
    "dec_2025_stress": dict(
        path="data/expanded/december_stress/market.csv",
        start="2025-12-18",
        steps=2016,
        role="test",
        label="Dec 2025 stress",
    ),
    "jan_2026": dict(
        path="data/expanded/january/market.csv",
        start="2026-01-05",
        steps=2016,
        role="test",
        label="Jan 2026",
    ),
    "feb_2026": dict(
        path="data/expanded/february/market.csv",
        start="2026-02-01",
        steps=2016,
        role="test",
        label="Feb 2026",
    ),
    "mar_2026": dict(
        path="data/expanded/march_confirmatory/market.csv",
        start="2026-03-02",
        steps=2016,
        role="test",
        label="Mar 2026",
    ),
    "apr_2026": dict(
        path="data/expanded/april/market.csv",
        start="2026-04-05",
        steps=2016,
        role="test",
        label="Apr 2026",
    ),
    "jun_2026": dict(
        path="data/expanded/june_calibration/market.csv",
        start="2026-06-01",
        steps=2016,
        role="test",
        label="Jun 2026",
    ),
    "jul_2026": dict(
        path="data/expanded/july/market.csv",
        start="2026-07-05",
        steps=2016,
        role="test",
        label="Jul 2026",
    ),
    "aug_2026": dict(
        path="data/expanded/august/market.csv",
        start="2026-08-01",
        steps=2016,
        role="test",
        label="Aug 2026",
    ),
    "sep_2026": dict(
        path="data/expanded/september_uncertainty/market.csv",
        start="2026-09-01",
        steps=2016,
        role="test",
        label="Sep 2026",
    ),
    "oct_2026_stress": dict(
        path="data/expanded/october_recent/market.csv",
        start="2026-10-08",
        steps=2016,
        role="test",
        label="Oct 2026 stress",
    ),
    "oct_2026_calm": dict(
        path="reports/mechanism_replication/calendar_01/market.csv",
        start="2026-10-22",
        steps=2016,
        role="test",
        label="Oct 2026 calm",
    ),
    "nov_2026": dict(
        path="data/expanded/november_fresh_2026/market.csv",
        start="2026-11-02",
        steps=1440,
        role="test",
        label="Nov 2026 latest",
    ),
}

TRAIN_EVENTS = tuple(name for name, spec in EVENTS.items() if spec["role"] == "train")
VALID_EVENTS = tuple(name for name, spec in EVENTS.items() if spec["role"] == "validation")
TEST_EVENTS = tuple(name for name, spec in EVENTS.items() if spec["role"] == "test")

# Validation is split into two pre-cutoff blocks so the baseline
# hyperparameters and the shield/learned selection do not reuse the same
# events.  Both blocks end before CUTOFF.
VALID_BASELINE_EVENTS = ("jun_2025", "jul_2025")
VALID_SHIELD_EVENTS = ("sep_2025", "oct_2025")

# Predeclared regime labels and an exposure ledger.  Every post-cutoff window
# has appeared in an earlier project phase; the V25 claim is therefore
# "chronological with respect to parameter selection", not "project-level
# blind".  The ledger is written to the report.
EVENT_REGIME = {
    "jan_2025": "train",
    "feb_2025": "train",
    "apr_2025": "train",
    "feb_2025_long": "stress",
    "nov_2025_stress": "stress",
    "v27_val_2024_06_calm": "calm",
    "v27_val_2024_01_long_moderate": "mixed",
    "v27_val_2024_02_cluster": "stress",
    "v27_val_2024_08_highopp": "stress",
    "v27_val_2024_05_long_highopp": "stress",
    "v27_val_2024_09_single15k": "mixed",
    "v27_val_2024_11_long": "stress",
    "v27_val_2024_12_short": "mixed",
    "v27_val_2025_02_short": "mixed",
    "v27_val_2025_03_cluster": "stress",
    "v27_val_2025_04_short": "mixed",
    "v27_val_2025_05_long": "stress",
    "v27_val_2025_06_long_highopp": "stress",
    "v27_val_2025_10_single20k": "mixed",
    "jun_2025": "validation",
    "jul_2025": "validation",
    "sep_2025": "validation",
    "oct_2025": "validation",
    "nov_2025": "mixed",
    "dec_2025_calm": "calm",
    "dec_2025_stress": "stress",
    "jan_2026": "stress",
    "feb_2026": "stress",
    "mar_2026": "calm",
    "apr_2026": "mixed",
    "jun_2026": "mixed",
    "jul_2026": "calm",
    "aug_2026": "calm",
    "sep_2026": "mixed",
    "oct_2026_stress": "stress",
    "oct_2026_calm": "calm",
    "nov_2026": "calm",
}

EVENT_EXPOSURE = {
    "jan_2025": "V14/V19 critic training; V22/V24 train",
    "feb_2025": "V24 train",
    "apr_2025": "V19 critic training; V24 test; V25 train",
    "feb_2025_long": "V26 severe shield validation (Feb 1-10)",
    "nov_2025_stress": "V26 severe test window (Nov 20-27)",
    "v27_val_2024_06_calm": "V27 independent validation (2024-06 calm)",
    "v27_val_2024_01_long_moderate": "V27 independent validation (2024-01 long moderate, Jan-2026 analogue)",
    "v27_val_2024_02_cluster": "V27 independent validation (2024-02 clustered)",
    "v27_val_2024_08_highopp": "V27 independent validation (2024-08 high-opportunity)",
    "v27_val_2024_05_long_highopp": "V27 regime-diverse shield validation (long high-opportunity)",
    "v27_val_2024_09_single15k": "V27 regime-diverse shield validation (single 15k)",
    "v27_val_2024_11_long": "V27 regime-diverse shield validation (long)",
    "v27_val_2024_12_short": "V27 regime-diverse shield validation (short cluster)",
    "v27_val_2025_02_short": "V27 regime-diverse shield validation (short cluster)",
    "v27_val_2025_03_cluster": "V27 regime-diverse shield validation (clustered)",
    "v27_val_2025_04_short": "V27 regime-diverse shield validation (short cluster)",
    "v27_val_2025_05_long": "V27 regime-diverse shield validation (long)",
    "v27_val_2025_06_long_highopp": "V27 regime-diverse shield validation (long high-opportunity)",
    "v27_val_2025_10_single20k": "V27 regime-diverse shield validation (single 20k)",
    "jun_2025": "V19 stress holdout; V22 evaluation; V25 baseline validation",
    "jul_2025": "V19 benchmark; V22 evaluation; V25 baseline validation",
    "sep_2025": "unused pre-cutoff slice of the October fresh file; V25 shield validation",
    "oct_2025": "V24 validation; V25 shield validation",
    "nov_2025": "V22 used Nov 11-18; this Nov 1-7 window avoids that tuning slice",
    "dec_2025_calm": "December calibration/benchmark in earlier versions",
    "dec_2025_stress": "V19 benchmark; V22 evaluation; December calibration Dec 18-24",
    "jan_2026": "V24 validation Jan 5-11; expanded January period",
    "feb_2026": "V24 test; full_months February test",
    "mar_2026": "V22 tuning Mar 1-8; V24 validation",
    "apr_2026": "expanded/uncertainty period; not a V24 test",
    "jun_2026": "June calibration/DFL period",
    "jul_2026": "expanded July period",
    "aug_2026": "V22 tuning Jul 25-Aug 1; V24 train",
    "sep_2026": "September uncertainty period",
    "oct_2026_stress": "V19 development stress; V22 evaluation; V24 test",
    "oct_2026_calm": "V18 six-regime calm; V24 test",
    "nov_2026": "V18/V19/V22/V24 holdout; latest window, not untouched",
}


def battery(
    capacity_mwh: float = CAPACITY,
    initial_mwh: float | None = None,
    degradation_aud_mwh: float = 10.0,
) -> Battery:
    if initial_mwh is None:
        initial_mwh = 0.5 * float(capacity_mwh)
    return Battery(
        power_mw=POWER_MW,
        capacity_mwh=float(capacity_mwh),
        initial_mwh=float(initial_mwh),
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=float(degradation_aud_mwh),
        connection_mw=5.0,
    )


def load_event(name: str):
    """Load an event and a causal terminal mark from data before the window."""
    spec = EVENTS[name]
    frame = pd.read_csv(ROOT / spec["path"])
    stamps = pd.to_datetime(frame["timestamp"])
    if stamps.dt.tz is None:
        stamps = stamps.dt.tz_localize("Etc/GMT-10")
    frame["timestamp"] = stamps
    target = pd.Timestamp(spec["start"], tz="Etc/GMT-10")
    matches = frame.index[frame.timestamp >= target]
    if len(matches) == 0:
        raise ValueError(f"{name}: start {spec['start']} not in data")
    start = int(matches[0])
    steps = int(spec["steps"])
    if start + steps > len(frame):
        raise ValueError(f"{name}: window exceeds data")
    prefix = frame.RRP.iloc[:start]
    if len(prefix) < 12:
        raise ValueError(f"{name}: not enough causal history for terminal mark")
    terminal = float(prefix.median())
    return frame, start, steps, terminal, spec


def hand_value(
    E: float | np.ndarray,
    base: float,
    scarcity: float,
    capacity: float = CAPACITY,
) -> float | np.ndarray:
    E = np.asarray(E, dtype=float)
    value = base * E + scarcity * (
        E - E**2 / capacity + E**3 / (3.0 * capacity**2)
    )
    return float(value) if value.ndim == 0 else value


def hand_marginal(
    E: float | np.ndarray,
    base: float,
    scarcity: float,
    capacity: float = CAPACITY,
):
    E = np.asarray(E, dtype=float)
    marginal = base + scarcity * (1.0 - E / capacity) ** 2
    return float(marginal) if marginal.ndim == 0 else marginal


def hand_cuts(
    base: float,
    scarcity: float,
    capacity: float = CAPACITY,
) -> tuple[np.ndarray, np.ndarray]:
    return heuristic_value_cuts(
        battery(capacity_mwh=capacity), base_value=base, scarcity_value=scarcity
    )


def load_critic(path: Path | str = CHECKPOINT):
    import torch

    from solar_bidding.dab_net_v2 import ConcaveValueCritic

    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4)
    critic.load_state_dict(
        torch.load(Path(path), map_location="cpu", weights_only=False)
    )
    critic.eval()
    return critic


class EnsembleCritic:
    """Mean of several concave critics, callable like one critic."""

    def __init__(self, critics):
        self.critics = list(critics)

    def eval(self):
        for critic in self.critics:
            critic.eval()
        return self

    def __call__(self, context, energy):
        import torch

        values = []
        marginals = []
        for critic in self.critics:
            value, marginal = critic(context, energy)
            values.append(value)
            marginals.append(marginal)
        return torch.stack(values).mean(dim=0), torch.stack(marginals).mean(dim=0)


def ensemble_marginals(
    critics, frame: pd.DataFrame, t: int, levels: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and standard deviation of critic marginals at ``levels``."""
    import torch

    feat = extract_causal_features(frame, t)
    context = torch.tensor(feat[1:], dtype=torch.float32).unsqueeze(0)
    context = context.repeat(len(levels), 1)
    energy = torch.tensor(levels, dtype=torch.float32).unsqueeze(-1)
    samples = []
    for critic in critics:
        with torch.no_grad():
            _, marginal = critic(context, energy)
        samples.append(marginal.squeeze(-1).cpu().numpy().astype(float))
    array = np.stack(samples)
    return array.mean(axis=0), array.std(axis=0, ddof=0)


def project_reserves(reserves: Sequence[float], cap: float = CAPACITY) -> list[float]:
    """Exact L2 projection onto 0 <= R_K <= ... <= R_1 <= cap.

    This is bounded isotonic regression.  Reverse the sequence, run
    pool-adjacent-violators for a nondecreasing fit, then reverse back.
    """
    values = np.clip(np.asarray(reserves, dtype=float), 0.0, float(cap))
    blocks: list[list[float]] = []
    for value in values[::-1]:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and (
            blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]
        ):
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    fitted: list[float] = []
    for total, count in blocks:
        fitted.extend([total / count] * int(count))
    return fitted[::-1]


def dc_pcis_update(
    reserves: Sequence[float],
    reference: Sequence[float],
    marginal_mean: Sequence[float],
    marginal_std: Sequence[float],
    *,
    kappa: float,
    eta: float,
    step_cap: float,
    scale: float,
    price: float,
    baseline: Optional[Sequence[float]] = None,
    gamma: float = 0.0,
    max_delta: Optional[float] = None,
    active: Optional[Sequence[bool]] = None,
    value_mode: str = "risk_only",
    scarcity_price: Optional[float] = None,
    spike_threshold: float = SPIKE_THRESHOLD,
) -> list[float]:
    """One projected dual-calibrated reserve update.

    ``reference`` is the LP reserve-row dual in the full method, or the
    causal previous-price market opportunity in the price-only ablation.  The
    update increases protection when the risk-adjusted marginal value of
    protected inventory exceeds the reference, and decreases it otherwise.
    ``price`` is the causal price signal used for the one-sided scarcity
    override; ``scarcity_price`` allows a trailing scarcity signal to be used
    instead.  Neither may be the realized price of the interval being bid.
    """
    reserves = np.asarray(reserves, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if value_mode == "risk_only":
        # The full-LP dual already contains the critic mean.  Comparing it with
        # lambda + kappa*sigma would double-count lambda; use the risk premium.
        value = float(kappa) * np.asarray(marginal_std, dtype=float)
    elif value_mode == "mean":
        value = np.asarray(marginal_mean, dtype=float) + float(kappa) * np.asarray(
            marginal_std, dtype=float
        )
    else:
        raise ValueError(f"unknown value_mode: {value_mode}")
    if baseline is None:
        baseline = reserves
    baseline = np.asarray(baseline, dtype=float)
    gap = value - reference - float(gamma) * (reserves - baseline)
    delta = float(eta) * float(step_cap) * np.tanh(gap / max(float(scale), 1e-9))
    if active is not None:
        delta = np.where(np.asarray(active, dtype=bool), delta, 0.0)
    scarcity = float(price if scarcity_price is None else scarcity_price)
    if scarcity >= float(spike_threshold):
        delta = np.maximum(delta, 0.0)
    updated = reserves + delta
    if max_delta is not None:
        updated = np.clip(
            updated,
            np.maximum(0.0, baseline - float(max_delta)),
            baseline + float(max_delta),
        )
    return project_reserves(updated)


def critic_marginals(
    critic, frame: pd.DataFrame, t: int, levels: list[float]
) -> list[float]:
    import torch

    feat = extract_causal_features(frame, t)
    ctx = torch.tensor(feat[1:], dtype=torch.float32).unsqueeze(0)
    ctx = ctx.repeat(len(levels), 1)
    e = torch.tensor(levels, dtype=torch.float32).unsqueeze(-1)
    with torch.no_grad():
        _, lam = critic(ctx, e)
    return [float(value) for value in lam.squeeze(-1).tolist()]


def curve_from_logits(logits: np.ndarray) -> list[tuple[float, float]]:
    shifted = logits - np.max(logits)
    pi = np.exp(shifted) / np.sum(np.exp(shifted))
    reserves = [CAPACITY * float(np.sum(pi[k + 1 :])) for k in range(len(THRESHOLDS))]
    return [
        (float(threshold), float(reserve))
        for threshold, reserve in zip(THRESHOLDS, reserves)
    ]


def logits_from_reserves(reserves: list[float]) -> np.ndarray:
    r = [float(value) for value in reserves]
    pi = np.array(
        [
            1.0 - r[0] / CAPACITY,
            (r[0] - r[1]) / CAPACITY,
            (r[1] - r[2]) / CAPACITY,
            (r[2] - r[3]) / CAPACITY,
            r[3] / CAPACITY,
        ]
    )
    pi = np.clip(pi, 1e-4, None)
    pi = pi / pi.sum()
    return np.log(pi)


def ladder_from_reserves(reserves: list[float]) -> list[tuple[float, float]]:
    values = [float(value) for value in reserves]
    return [(float(t), float(r)) for t, r in zip(THRESHOLDS, values)]


def ladder_reserves(ladder: list[tuple[float, float]]) -> dict[float, float]:
    return {float(threshold): float(reserve) for threshold, reserve in ladder}


def active_reserve(ladder: list[tuple[float, float]], price: float) -> tuple[float, float]:
    """Return the price-band total row, not necessarily the binding row.

    For a price below the highest threshold, this is the first threshold above
    the price.  For a price above every threshold, it is the last row (the row
    whose mask contains all lower bands).  The realized floor can be stronger
    because lower-threshold subset rows may also bind; the dual diagnostics
    therefore report every row and use the maximum-dual row, not this label.
    """
    rows = sorted(
        [(float(threshold), float(reserve)) for threshold, reserve in ladder if reserve > 0.0]
    )
    if not rows:
        return float("nan"), 0.0
    for threshold, reserve in rows:
        if price < threshold:
            return threshold, reserve
    return rows[-1]


def quantile_reserve(frame: pd.DataFrame, t: int, spec: dict) -> float:
    history = frame.RRP.iloc[max(0, t - 288) : t].to_numpy(dtype=float)
    if len(history) == 0:
        return float(spec["r_low"])
    q = float(np.quantile(history, float(spec["q_level"])))
    if spec.get("mode", "absolute") == "relative":
        long_window = int(spec.get("long_window", 864))
        long_history = frame.RRP.iloc[max(0, t - long_window) : t].to_numpy(
            dtype=float
        )
        if len(long_history) == 0:
            return float(spec["r_low"])
        baseline_q = max(
            float(np.quantile(long_history, float(spec["q_level"]))), 10.0
        )
        fire = q >= float(spec.get("ratio", 1.0)) * baseline_q
    else:
        fire = q >= float(spec["trigger"])
    return float(spec["r_high"] if fire else spec["r_low"])


def causal_price_signals(
    frame: pd.DataFrame, t: int, scarcity_window: int = 12
) -> tuple[float, float]:
    """Return (previous price, trailing scarcity signal) strictly before t.

    The realized price of interval ``t`` is not available when the bid for
    ``t`` is submitted.  The price-only opportunity uses the previous published
    price; the no-relaxation override uses the maximum of the trailing hour.
    Both are causal and invariant to perturbations of ``RRP[t:]``.
    """
    previous = float(frame.RRP.iloc[max(0, t - 1)])
    window = frame.RRP.iloc[max(0, t - scarcity_window) : t].to_numpy(dtype=float)
    scarcity = float(np.max(window)) if len(window) else previous
    return previous, scarcity


def score(values) -> float:
    array = np.asarray(values, dtype=float)
    return float(array.mean() + 0.25 * array.min())


def _dc_pcis_solve(
    controller: dict,
    frame: pd.DataFrame,
    t: int,
    energy: float,
    bat: Battery,
    cap: float,
    ladder: list[tuple[float, float]],
    diagnostics_sink: Optional[list] = None,
):
    return solve_hypograph_continuation_scenario_lp_bid(
        frame,
        t,
        energy,
        bat,
        cap,
        critic=controller.get("_critic"),
        device=None,
        beta_cvar=float(controller.get("beta_cvar", 0.05)),
        reserve_ladder=ladder,
        reserve_price_threshold=SPIKE_THRESHOLD,
        p_d_grid=np.asarray(GRID6, dtype=float),
        diagnostics_sink=diagnostics_sink,
    )


def _dc_pcis_bid(
    controller: dict,
    frame: pd.DataFrame,
    t: int,
    energy: float,
    bat: Battery,
    cap: float,
    diag: Optional[dict] = None,
):
    state = controller["_state"]
    ladder = [(float(threshold), float(reserve)) for threshold, reserve in state["ladder"]]
    update_info = dict(dc_updated=False)
    cadence = max(1, int(controller.get("dc_cadence", 288)))
    if t - int(state["last_update_t"]) >= cadence:
        base_sink = []
        _dc_pcis_solve(
            controller, frame, t, energy, bat, cap, ladder, diagnostics_sink=base_sink
        )
        base = base_sink[0] if base_sink else {}
        rows = base.get("reserve_duals", [])
        if rows:
            levels = [float(row["reserve_mwh"]) for row in rows]
            critics = controller.get("_critics", [controller["_critic"]])
            means, stds = ensemble_marginals(critics, frame, t, levels)
            price_prev, scarcity_signal = causal_price_signals(frame, t)
            if controller.get("dc_mode", "dual") == "price":
                opportunity = 0.94868 * (price_prev - 10.0)
                reference = np.full(len(rows), opportunity, dtype=float)
            else:
                reference = np.array(
                    [float(row["shadow_price_aud_mwh"]) for row in rows],
                    dtype=float,
                )
            current = np.array(
                [float(row["reserve_mwh"]) for row in rows], dtype=float
            )
            baseline_map = {
                float(threshold): float(reserve)
                for threshold, reserve in controller["baseline_ladder"]
            }
            baseline_for_rows = [
                baseline_map[float(row["threshold"])] for row in rows
            ]
            active = [
                bool(row.get("binding", False))
                and energy > float(row["reserve_mwh"])
                and (energy - float(row["reserve_mwh"]))
                * bat.eta_discharge
                / DT
                < bat.power_mw
                for row in rows
            ]
            updated = dc_pcis_update(
                current,
                reference,
                means,
                stds,
                kappa=float(controller.get("dc_kappa", 1.0)),
                eta=float(controller.get("dc_eta", 0.5)),
                step_cap=float(controller.get("dc_step_cap", 1.0)),
                scale=float(controller.get("dc_scale", 50.0)),
                price=price_prev,
                scarcity_price=scarcity_signal,
                baseline=baseline_for_rows,
                gamma=float(controller.get("dc_gamma", 0.0)),
                max_delta=float(controller.get("dc_max_delta", 3.0)),
                active=active,
                value_mode=controller.get("dc_value_mode", "risk_only"),
            )
            updated_map = {
                float(row["threshold"]): float(reserve)
                for row, reserve in zip(rows, updated)
            }
            new_ladder = []
            for threshold, reserve in ladder:
                value = updated_map.get(float(threshold), 0.0)
                new_ladder.append((float(threshold), float(value)))
            projected = project_reserves([reserve for _, reserve in new_ladder])
            ladder = [
                (float(threshold), float(reserve))
                for (threshold, _), reserve in zip(new_ladder, projected)
            ]
            state["ladder"] = ladder
            state["last_update_t"] = int(t)
            update_info = dict(
                dc_updated=True,
                dc_reference=[float(value) for value in reference],
                dc_mean=[float(value) for value in means],
                dc_std=[float(value) for value in stds],
                dc_reserves=[float(value) for value in projected],
            )
        else:
            state["last_update_t"] = int(t)
    sink = [] if diag is not None else None
    bid = _dc_pcis_solve(
        controller, frame, t, energy, bat, cap, ladder, diagnostics_sink=sink
    )
    if diag is not None:
        record = sink[0] if sink else {}
        record["dc_ladder"] = [[float(a), float(b)] for a, b in ladder]
        record["reserve_mwh_requested"] = float(ladder[0][1]) if ladder else 0.0
        record.update(update_info)
        diag.update(record)
    return bid


CABS_LADDERS = (
    ("no_shield", ()),
    ("mild", ((350.0, 2.0), (1500.0, 2.0), (5000.0, 1.0), (15000.0, 0.0))),
    ("moderate", ((350.0, 4.0), (1500.0, 4.0), (5000.0, 4.0), (15000.0, 0.0))),
    ("protective", ((350.0, 6.0), (1500.0, 4.0), (5000.0, 2.0), (15000.0, 0.0))),
    ("deep", ((350.0, 12.0), (1500.0, 8.0), (5000.0, 4.0), (15000.0, 0.0))),
)
CABS_SPIKE_PRICE = 15000.0


def _cabs_post_energy(
    bid: BDUBid, energy: float, bat: Battery, price: float
) -> float:
    """Post-interval energy of a bid if the interval clears at ``price``."""
    cleared_d = 0.0
    cleared_c = 0.0
    for band in bid.generation_bands:
        if price >= band.price_aud_mwh - 1e-9:
            cleared_d += band.mw
    for band in bid.consumption_bands:
        if price <= band.price_aud_mwh + 1e-9:
            cleared_c += band.mw
    return float(
        energy + (cleared_c * bat.eta_charge - cleared_d / bat.eta_discharge) * DT
    )


# Predeclared from the 2021-2025 NSW1 catalog (pre-test): a spike episode lasts
# its 90th-percentile duration (61.5 min); contamination eps is the rate of
# severe (>= 5,000 AUD/MWh) intervals (1.07e-3).  Neither is tuned on outcomes.
CABS_SPIKE_EPISODE_H = 61.5 / 60.0
CABS_EPSILON = 0.00107


def _cabs_option_value(
    energy_after: np.ndarray,
    bat: Battery,
    spike_price: float,
    episode_hours: float = CABS_SPIKE_EPISODE_H,
) -> np.ndarray:
    """Revenue of a predeclared one-hour spike episode from the energy held.

    A spike episode of length ``CABS_SPIKE_EPISODE_H`` can be served at most at
    inverter power for its duration, and only from the energy held.  The option
    value is therefore energy-limited whenever the battery holds less than
    P * T_spike; retained energy is what the state-only continuation omits.
    """
    deliverable = np.minimum(
        float(bat.power_mw) * float(episode_hours),
        np.maximum(energy_after, 0.0) * bat.eta_discharge,
    )
    return (spike_price - float(bat.degradation_aud_mwh)) * deliverable


def _cabs_bid(
    controller: dict,
    frame: pd.DataFrame,
    t: int,
    energy: float,
    bat: Battery,
    cap: float,
    diag: Optional[dict] = None,
) -> BDUBid:
    """Contamination-robust baseline-relative bid synthesis (CABS).

    For candidate c and baseline b, the LP advantage D_s is the difference of
    scenario values on the trailing scenarios.  The option advantage measures the
    revenue a spike interval at ``CABS_SPIKE_PRICE`` could extract from the energy
    each bid leaves behind under scenario s.  The robust advantage over the
    epsilon-contamination set is

        A = (1 - eps) * mean_s(D_s) + eps * min_s(option_s),

    so the controller prices the spike option that a state-only continuation
    value omits.  The candidate with the largest positive A is chosen; otherwise
    the scalar baseline is kept.  eps = 0 is the empirical-mean ablation.  This
    is a model-relative certificate and does not certify real-world outcomes.
    """
    scale = float(bat.capacity_mwh) / CAPACITY
    baseline_reserve = float(controller.get("baseline_reserve_mwh", 16.0 * scale))
    trailing = frame.RRP.iloc[max(0, t - 288) : t].to_numpy(float)
    severe_fraction = float((trailing >= SPIKE_THRESHOLD).mean()) if len(trailing) else 0.0
    longest_run = 0
    run = 0
    for value in trailing:
        run = run + 1 if value >= SPIKE_THRESHOLD else 0
        longest_run = max(longest_run, run)
    episode_hours = max(CABS_SPIKE_EPISODE_H, longest_run * DT)
    if controller.get("cabs_state_conditional", True):
        eps = max(float(controller.get("cabs_epsilon", CABS_EPSILON)), severe_fraction)
    else:
        eps = float(controller.get("cabs_epsilon", CABS_EPSILON))
    base_value = float(controller.get("base_value", 110.0))
    scarcity_value = float(controller.get("scarcity_value", 40.0))
    slopes, intercepts = hand_cuts(base_value, scarcity_value, capacity=float(bat.capacity_mwh))
    beta = float(controller.get("beta_cvar", 0.05))
    baseline_sink: list[dict] = []
    baseline_bid = solve_hypograph_continuation_scenario_lp_bid(
        frame,
        t,
        energy,
        bat,
        cap,
        slopes=slopes,
        intercepts=intercepts,
        beta_cvar=beta,
        reserve_mwh=baseline_reserve,
        reserve_price_threshold=SPIKE_THRESHOLD,
        p_d_grid=np.asarray(GRID6, dtype=float),
        diagnostics_sink=baseline_sink,
    )
    baseline_values = np.asarray(
        baseline_sink[0].get("scenario_values_aud", []), dtype=float
    )
    if len(baseline_values) == 0:
        if diag is not None:
            diag["cabs"] = dict(chosen="baseline", reason="baseline_evaluation_failed")
        return baseline_bid
    scenarios = extract_trailing_scenarios(
        frame=frame, t=t, num_scenarios=48, include_tail_anchors=True
    )
    baseline_after = np.array(
        [_cabs_post_energy(baseline_bid, energy, bat, price) for price in scenarios]
    )
    chosen_bid = baseline_bid
    chosen = "baseline"
    best_score = 0.0
    records = []
    for name, ladder in CABS_LADDERS:
        scaled = [(price, reserve * scale) for price, reserve in ladder]
        sink: list[dict] = []
        bid = solve_hypograph_continuation_scenario_lp_bid(
            frame,
            t,
            energy,
            bat,
            cap,
            slopes=slopes,
            intercepts=intercepts,
            beta_cvar=beta,
            reserve_ladder=scaled,
            reserve_price_threshold=SPIKE_THRESHOLD,
            p_d_grid=np.asarray(GRID6, dtype=float),
            diagnostics_sink=sink,
        )
        values = np.asarray(sink[0].get("scenario_values_aud", []), dtype=float)
        if len(values) != len(baseline_values):
            records.append(dict(candidate=name, feasible=False))
            continue
        advantage = values - baseline_values
        candidate_after = np.array(
            [_cabs_post_energy(bid, energy, bat, price) for price in scenarios]
        )
        option_adv = (
            _cabs_option_value(candidate_after, bat, CABS_SPIKE_PRICE, episode_hours)
            - _cabs_option_value(baseline_after, bat, CABS_SPIKE_PRICE, episode_hours)
        )
        mean = float(advantage.mean())
        if controller.get("cabs_objective", "mean") == "min":
            tail = float(option_adv.min())
        else:
            tail = float(option_adv.mean())
        score = (1.0 - eps) * mean + eps * tail
        records.append(
            dict(
                candidate=name,
                feasible=True,
                mean_advantage=mean,
                empirical_min_advantage=float(advantage.min()),
                option_advantage_mean=float(option_adv.mean()),
                option_advantage_min=float(option_adv.min()),
                robust_advantage=float(score),
            )
        )
        if score > best_score:
            best_score = score
            chosen = name
            chosen_bid = bid
    if diag is not None:
        diag["cabs"] = dict(
            chosen=chosen,
            best_robust_advantage=float(best_score),
            baseline_reserve_mwh=baseline_reserve,
            epsilon=eps,
            severe_fraction_trailing=severe_fraction,
            episode_hours=float(episode_hours),
            spike_price=CABS_SPIKE_PRICE,
            candidates=records,
            guarantee="model-relative contamination-robust advantage; not a real-world certificate",
        )
    return chosen_bid


def _controller_bid(
    controller: dict,
    frame: pd.DataFrame,
    t: int,
    energy: float,
    bat: Battery,
    cap: float,
    diag: Optional[dict] = None,
):
    kind = controller.get("kind", "lp")
    if kind == "cabs":
        return _cabs_bid(controller, frame, t, energy, bat, cap, diag=diag)
    if kind == "dc_pcis":
        return _dc_pcis_bid(controller, frame, t, energy, bat, cap, diag=diag)
    if kind == "fixed":
        return fixed_threshold_bid(
            frame,
            t,
            energy,
            bat,
            cap,
            reserve_mwh=float(controller["reserve_mwh"]),
            charge_price=float(controller["charge_price"]),
            ordinary_price=float(controller["ordinary_price"]),
            spike_price=float(controller["spike_price"]),
        )

    if kind == "quantile":
        reserve = float(controller["_reserve_cache"][t])
    else:
        reserve_setting = controller.get("reserve_mwh", 0.0)
        if callable(reserve_setting):
            reserve = float(reserve_setting(frame, t, energy, bat, controller))
        else:
            reserve = float(reserve_setting)

    ladder = controller.get("ladder")
    if ladder is not None:
        ladder = [(float(a), float(b)) for a, b in ladder]

    if controller.get("value", "hand") in {"critic", "critic_ensemble"}:
        critic = controller["_critic"]
        slopes = intercepts = None
    else:
        critic = None
        slopes, intercepts = hand_cuts(
            float(controller["base_value"]),
            float(controller["scarcity_value"]),
            capacity=float(bat.capacity_mwh),
        )

    cap_setting = controller.get("absolute_cap_mwh")
    if callable(cap_setting):
        cap_setting = cap_setting(frame, t, energy, bat, controller)
    sink = [] if diag is not None else None
    bid = solve_hypograph_continuation_scenario_lp_bid(
        frame,
        t,
        energy,
        bat,
        cap,
        critic=critic,
        device=None,
        slopes=slopes,
        intercepts=intercepts,
        beta_cvar=float(controller.get("beta_cvar", 0.05)),
        reserve_mwh=reserve,
        reserve_price_threshold=float(
            controller.get("reserve_price_threshold", SPIKE_THRESHOLD)
        ),
        reserve_ladder=ladder,
        absolute_cap_mwh=cap_setting,
        absolute_cap_threshold=float(controller.get("absolute_cap_threshold", SPIKE_THRESHOLD)),
        p_d_grid=np.asarray(GRID6, dtype=float),
        diagnostics_sink=sink,
    )
    if diag is not None:
        record = sink[0] if sink else {"success": False, "reserve_duals": []}
        # Attach the value-function marginal at each protected level so the
        # one-step comparison uses the same continuation value as the LP.
        levels = [float(r) for _, r in (ladder or []) if float(r) > 0.0]
        if not levels and reserve > 0.0:
            levels = [reserve]
        if controller.get("value", "hand") in {"critic", "critic_ensemble"}:
            marginals = critic_marginals(controller["_critic"], frame, t, levels)
        else:
            marginals = [
                hand_marginal(
                    level,
                    float(controller["base_value"]),
                    float(controller["scarcity_value"]),
                    capacity=float(bat.capacity_mwh),
                )
                for level in levels
            ]
        record["value_marginals"] = dict(zip(levels, marginals))
        record["reserve_mwh_requested"] = reserve
        diag.update(record)
    return bid


def evaluate_event(
    name: str,
    controller: dict,
    *,
    collect_diagnostics: bool = False,
    return_trajectory: bool = False,
    battery_config: dict | None = None,
):
    """Evaluate one controller on one event and return event/daily/interval data."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    frame, start, steps, terminal, spec = load_event(name)
    bat = battery(**(battery_config or {}))
    controller = dict(controller)
    if controller.get("value") == "critic" and "_critic" not in controller:
        controller["_critic"] = load_critic(
            controller.get("critic_path", CHECKPOINT)
        )
    if controller.get("value") == "critic_ensemble" or controller.get("kind") == "dc_pcis":
        paths = controller.get("critic_paths", [])
        critics = [load_critic(path) for path in paths]
        controller["_critics"] = critics
        controller["_critic"] = EnsembleCritic(critics)
    if controller.get("kind") == "dc_pcis":
        baseline = controller.get("baseline_ladder")
        if not baseline:
            raise ValueError("dc_pcis requires a non-empty baseline_ladder")
        controller["_state"] = dict(
            ladder=[[float(a), float(b)] for a, b in baseline],
            last_update_t=-10**9,
        )

    reserve_cache: dict[int, float] = {}
    reserve_policy = None
    if controller.get("kind") == "quantile":

        def reserve_policy(fr, t, energy, battery_obj):
            value = quantile_reserve(fr, t, controller)
            reserve_cache[t] = value
            return value

        controller["_reserve_cache"] = reserve_cache

    diag_records: list[dict] = []

    def builder(fr, t, energy, battery_obj, cap):
        diag = {} if collect_diagnostics else None
        bid = _controller_bid(controller, fr, t, energy, battery_obj, cap, diag=diag)
        if collect_diagnostics:
            diag_records.append(diag if diag is not None else {})
        return bid

    summary, trajectory = evaluate_with_trajectory(
        None,
        frame,
        start,
        steps,
        bat,
        None,
        terminal=terminal,
        reserve_policy=reserve_policy,
        bid_builder=builder,
    )

    metrics = stress_metrics(
        trajectory,
        threshold=SPIKE_THRESHOLD,
        battery_initial_mwh=bat.initial_mwh,
        degradation_aud_mwh=bat.degradation_aud_mwh,
        connection_mw=bat.connection_mw,
    )
    regime = EVENT_REGIME.get(name, spec["role"])
    exposure = EVENT_EXPOSURE.get(name, "")
    event_row = dict(
        event=name,
        label=spec["label"],
        role=spec["role"],
        regime=regime,
        prior_exposure=exposure,
        latest=name == "nov_2026",
        start=spec["start"],
        steps=steps,
        mean_price_aud_mwh=float(frame.RRP.iloc[start : start + steps].mean()),
        max_price_aud_mwh=float(frame.RRP.iloc[start : start + steps].max()),
        **summary,
    )
    event_row.update(metrics)

    daily = daily_metrics(trajectory, terminal, bat)
    daily["event"] = name
    daily["label"] = spec["label"]
    daily["role"] = spec["role"]
    daily["regime"] = regime

    intervals = None
    if collect_diagnostics:
        intervals = _interval_table(
            trajectory, diag_records, controller, start, frame, bat
        )

    if return_trajectory:
        return event_row, daily, intervals, trajectory
    return event_row, daily, intervals


def daily_metrics(trajectory: pd.DataFrame, terminal: float, bat: Battery) -> pd.DataFrame:
    frame = trajectory.copy()
    frame["date"] = pd.to_datetime(frame["timestamp"]).dt.date
    frame["passive_solar_aud"] = (
        frame["price"] * np.minimum(frame["solar_mw"], bat.connection_mw) * DT
    )
    frame["operating_aud"] = frame["reward_aud"] - frame["passive_solar_aud"]
    spike = frame[frame.price >= SPIKE_THRESHOLD]
    spike_revenue = spike.groupby("date").reward_aud.sum()
    spike_discharge = spike.groupby("date").discharge_mw.sum() * DT
    daily = (
        frame.groupby("date")
        .agg(
            operating_aud=("operating_aud", "sum"),
            reward_aud=("reward_aud", "sum"),
            passive_solar_aud=("passive_solar_aud", "sum"),
            charge_mwh=("charge_mw", lambda values: float(values.sum() * DT)),
            discharge_mwh=("discharge_mw", lambda values: float(values.sum() * DT)),
            spike_intervals=("price", lambda values: int((values >= SPIKE_THRESHOLD).sum())),
            mean_price_aud_mwh=("price", "mean"),
            max_price_aud_mwh=("price", "max"),
            infeasible=("infeasible", "sum"),
        )
        .reset_index()
    )
    daily["spike_revenue_aud"] = daily.date.map(spike_revenue).fillna(0.0)
    daily["spike_discharge_mwh"] = daily.date.map(spike_discharge).fillna(0.0)
    terminal_adjustment = terminal * (
        float(frame.energy_after_mwh.iloc[-1]) - bat.initial_mwh
    )
    daily["terminal_adjustment_aud"] = 0.0
    daily.loc[daily.index[-1], "terminal_adjustment_aud"] = terminal_adjustment
    daily["total_aud"] = daily.operating_aud + daily.terminal_adjustment_aud
    return daily


def _interval_table(
    trajectory: pd.DataFrame,
    diagnostics: list[dict],
    controller: dict,
    start: int,
    frame: pd.DataFrame,
    bat: Battery,
) -> pd.DataFrame:
    rows = []
    ladder = [(float(a), float(b)) for a, b in (controller.get("ladder") or [])]
    reserve_setting = controller.get("reserve_mwh", 0.0)
    reserve_is_callable = callable(reserve_setting)
    if not ladder and not reserve_is_callable and float(reserve_setting) > 0.0:
        ladder = [(SPIKE_THRESHOLD, float(reserve_setting))]
    for i, (_, record) in enumerate(trajectory.iterrows()):
        diag = diagnostics[i] if i < len(diagnostics) else {}
        price = float(record.price)
        energy = float(record.energy_before_mwh)
        if reserve_is_callable:
            price_tau = SPIKE_THRESHOLD
            price_r = float(diag.get("reserve_mwh_requested", 0.0))
        else:
            price_tau, price_r = active_reserve(ladder, price)
        duals = {float(d["threshold"]): d for d in diag.get("reserve_duals", [])}
        value_marginals = diag.get("value_marginals", {})
        row = dict(
            t=start + i,
            timestamp=record.timestamp,
            price=price,
            energy_before_mwh=energy,
            energy_after_mwh=float(record.energy_after_mwh),
            charge_mw=float(record.charge_mw),
            discharge_mw=float(record.discharge_mw),
            reward_aud=float(record.reward_aud),
            requested_reserve_mwh=float(diag.get("reserve_mwh_requested", 0.0)),
            reserve_mwh=float(diag.get("reserve_mwh_requested", 0.0)),
            lp_success=bool(diag.get("success", False)),
            lp_profit_aud=float(diag.get("lp_profit_aud", np.nan)),
            price_band_threshold=price_tau,
            price_band_reserve_mwh=price_r,
            active_threshold=price_tau,
            active_reserve_mwh=price_r,
            cabs_chosen=diag.get("cabs", {}).get("chosen", ""),
            cabs_best_robust_advantage_aud=float(
                diag.get("cabs", {}).get("best_robust_advantage", np.nan)
            ),
        )
        for threshold in THRESHOLDS:
            detail = duals.get(float(threshold), {})
            reserve = float(detail.get("reserve_mwh", np.nan))
            row[f"dual_tau{int(threshold)}"] = float(
                detail.get("shadow_price_aud_mwh", 0.0)
            )
            row[f"binding_tau{int(threshold)}"] = bool(detail.get("binding", False))
            row[f"tight_tau{int(threshold)}"] = bool(
                detail.get("tight", detail.get("binding", False))
            )
            row[f"slack_tau{int(threshold)}"] = float(
                detail.get("slack_mwh", np.nan)
            )
            row[f"lambda_tau{int(threshold)}"] = float(
                value_marginals.get(reserve, np.nan)
                if np.isfinite(reserve)
                else np.nan
            )
        positive = [
            (tau, detail)
            for tau, detail in duals.items()
            if float(detail.get("shadow_price_aud_mwh", 0.0)) > 0.0
        ]
        if positive:
            max_tau, max_detail = max(
                positive,
                key=lambda item: float(item[1].get("shadow_price_aud_mwh", 0.0)),
            )
            max_reserve = float(max_detail.get("reserve_mwh", 0.0))
            max_dual = float(max_detail.get("shadow_price_aud_mwh", 0.0))
        else:
            max_tau, max_reserve, max_dual = float("nan"), 0.0, 0.0
        row["max_dual_threshold"] = max_tau
        row["max_dual_reserve_mwh"] = max_reserve
        row["max_dual_aud_mwh"] = max_dual
        row["max_dual_lambda_aud_mwh"] = float(
            value_marginals.get(max_reserve, np.nan) if max_reserve > 0.0 else np.nan
        )
        row["n_binding_rows"] = int(
            sum(bool(detail.get("binding", False)) for detail in duals.values())
        )
        row["n_tight_rows"] = int(
            sum(
                bool(detail.get("tight", detail.get("binding", False)))
                for detail in duals.values()
            )
        )
        row["max_dual_power_limited"] = bool(
            max_reserve > 0.0
            and (energy - max_reserve) * bat.eta_discharge / DT >= bat.power_mw
        )
        row["max_dual_above_floor"] = bool(
            max_reserve > 0.0 and energy > max_reserve
        )
        row["rhs_shadow_price_aud_mwh"] = max_dual
        row["reserve_derivative_aud_mwh"] = (
            max_dual if row["max_dual_above_floor"] else 0.0
        )
        active_detail = duals.get(float(price_tau), {})
        row["active_dual_aud_mwh"] = float(
            active_detail.get("shadow_price_aud_mwh", 0.0)
        )
        row["active_binding"] = bool(active_detail.get("binding", False))
        row["power_limited"] = row["max_dual_power_limited"]
        row["active_lambda_aud_mwh"] = float(
            value_marginals.get(price_r, np.nan) if price_r > 0.0 else np.nan
        )
        dc_ladder = diag.get("dc_ladder", [])
        for index in range(len(THRESHOLDS)):
            row[f"dc_r{index + 1}"] = (
                float(dc_ladder[index][1]) if index < len(dc_ladder) else np.nan
            )
        dc_tau, dc_reserve = active_reserve(
            [(float(a), float(b)) for a, b in dc_ladder], price
        )
        row["dc_active_threshold"] = dc_tau
        row["dc_active_reserve_mwh"] = dc_reserve
        row["dc_updated"] = bool(diag.get("dc_updated", False))
        for name, key in (
            ("dc_reference_mean", "dc_reference"),
            ("dc_mean_mean", "dc_mean"),
            ("dc_std_mean", "dc_std"),
        ):
            values = diag.get(key, [])
            row[name] = float(np.mean(values)) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_events(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for controller, group in events.groupby("controller"):
        stress = group[group.regime == "stress"]
        calm = group[group.regime == "calm"]
        rows.append(
            dict(
                controller=controller,
                event_mean=float(group.incremental_battery_aud.mean()),
                event_min=float(group.incremental_battery_aud.min()),
                event_total=float(group.incremental_battery_aud.sum()),
                interval_weighted_mean=float(
                    group.incremental_battery_aud.sum() / group.steps.sum()
                ),
                stress_total=float(stress.incremental_battery_aud.sum()),
                calm_total=float(calm.incremental_battery_aud.sum()),
                spike_intervals=int(group.spike_intervals.sum()),
                spike_revenue_aud=float(group.spike_revenue_aud.sum()),
                infeasible_intervals=int(group.infeasible_intervals.sum()),
                cycles_efc=float(group.cycles_efc.mean()),
            )
        )
    return pd.DataFrame(rows)


def summarize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for controller, group in daily.groupby("controller"):
        # Per-day operating margin excludes the terminal inventory mark, which
        # is a window-level accounting adjustment and would otherwise be
        # dumped onto the last day.
        values = group.operating_aud.to_numpy(dtype=float)
        rows.append(
            dict(
                controller=controller,
                day_mean=float(np.mean(values)),
                day_median=float(np.median(values)),
                day_min=float(np.min(values)),
                day_p10=float(np.quantile(values, 0.10)),
                day_std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                day_total=float(np.sum(values)),
                terminal_adjustment_total=float(group.terminal_adjustment_aud.sum()),
                total_with_terminal=float(group.total_aud.sum()),
                days=int(len(values)),
                positive_days=int(np.sum(values > 0)),
            )
        )
    return pd.DataFrame(rows)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
