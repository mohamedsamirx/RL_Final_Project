"""Train a contextual reserve selector with one-step scenario-LP labels.

The V20 MLP used 36-step differentiable-QP rollouts, while evaluation used the
scenario LP and re-decided the reserve every interval.  V21 aligns the label
with deployment: for each state, solve the scenario LP for each reserve level,
clear at the actual price, execute the physical transition, and label the
reserve with the best immediate reward plus terminal energy value.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from solar_bidding.adaptive_reserve import (
    RESERVE_LEVELS,
    ReserveSelectorMLP,
    reserve_features,
)
from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.dab_net import get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.fcas import execute_joint
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import solve_hypograph_continuation_scenario_lp_bid
from solar_bidding.stress import StressGenerator

from train_differentiable_hypograph_critic import load_training_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v21_selector"
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)
N_STATES = 1800


def _one_step_value(
    critic,
    frame: pd.DataFrame,
    t: int,
    E0: float,
    reserve: float,
    battery: Battery,
    terminal: float,
    device: torch.device,
) -> float:
    cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[t]))
    bid = solve_hypograph_continuation_scenario_lp_bid(
        frame,
        t,
        E0,
        battery,
        cap,
        critic=critic,
        device=device,
        beta_cvar=0.05,
        reserve_mwh=reserve,
        reserve_price_threshold=5000.0,
        p_d_grid=np.asarray(GRID6, dtype=float),
    )
    price = float(frame.RRP.iloc[t])
    charge, discharge = clear_bdu_bid(bid, spot_price=price)
    ctrl = np.array([charge, discharge, 0.0, E0, 0.0, 0.0])
    try:
        row = execute_joint(
            battery,
            E0,
            ctrl,
            price,
            float(frame.RAISE6SECRRP.iloc[t]),
            float(frame.solar_mw.iloc[t]),
            0.0,
            recourse_curtailment=True,
        )
    except ValueError:
        return -1e9
    return float(row["reward_aud"] + terminal * (row["energy_mwh"] - E0))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    historical = load_training_data()
    stress = StressGenerator(historical).generate(
        56, seed=20261107, spike_probability=0.35, magnitude_scale=1.2
    )
    combined = pd.concat([historical, stress], ignore_index=True)
    prices = combined.RRP.to_numpy(dtype=np.float32)
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4)
    critic.load_state_dict(
        torch.load(
            ROOT / "reports/v19_stress_dfl/checkpoints/qp_grid6_seed_42.pt",
            map_location="cpu",
            weights_only=False,
        )
    )
    critic.eval()
    rng = np.random.default_rng(20261109)
    stress_start = len(historical) + 48
    stress_end = len(combined) - 2
    historical_start = 288
    historical_end = len(historical) - 2
    n_stress = int(0.7 * N_STATES)
    indices = np.concatenate(
        [
            rng.choice(np.arange(stress_start, stress_end), size=n_stress, replace=False),
            rng.choice(
                np.arange(historical_start, historical_end),
                size=N_STATES - n_stress,
                replace=False,
            ),
        ]
    )
    rng.shuffle(indices)

    features = []
    labels = []
    values_by_level = []
    for count, t in enumerate(indices, 1):
        E0 = float(rng.uniform(2.0, battery.capacity_mwh - 2.0))
        terminal = float(np.median(prices[max(0, t - 288) : t]))
        values = [
            _one_step_value(
                critic,
                combined,
                int(t),
                E0,
                R,
                battery,
                terminal,
                torch.device("cpu"),
            )
            for R in RESERVE_LEVELS
        ]
        features.append(reserve_features(combined, int(t), E0, battery))
        labels.append(int(np.argmax(values)))
        values_by_level.append(values)
        if count % 100 == 0:
            print(f"labels {count}/{N_STATES}", flush=True)

    X = torch.tensor(np.stack(features), dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    split = int(0.8 * len(X))
    model = ReserveSelectorMLP(64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    train_acc = val_acc = float("nan")
    for epoch in range(1, 121):
        model.train()
        permutation = torch.randperm(split)
        for start in range(0, split, 32):
            index = permutation[start : start + 32]
            optimizer.zero_grad()
            loss = loss_fn(model(X[index]), y[index])
            loss.backward()
            optimizer.step()
        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                train_acc = float((model(X[:split]).argmax(-1) == y[:split]).float().mean())
                val_acc = float((model(X[split:]).argmax(-1) == y[split:]).float().mean())
            print(
                f"epoch {epoch:3d} train_acc {train_acc:.3f} val_acc {val_acc:.3f}",
                flush=True,
            )
    checkpoint = OUT / "selector_mlp_onestep.pt"
    torch.save(model.state_dict(), checkpoint)
    summary = dict(
        n_states=N_STATES,
        reserve_levels=list(RESERVE_LEVELS),
        label_counts={
            str(level): int((np.asarray(labels) == i).sum())
            for i, level in enumerate(RESERVE_LEVELS)
        },
        train_accuracy=train_acc,
        validation_accuracy=val_acc,
        checkpoint=str(checkpoint.relative_to(ROOT)),
        label_mode="one_step_scenario_lp",
    )
    (OUT / "selector_onestep_training.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
