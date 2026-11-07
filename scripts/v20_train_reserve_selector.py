"""Train the V20 MLP contextual reserve selector on synthetic stress rollouts.

For sampled states in the synthetic stress data, roll out each reserve level
{0,2,4,6,8} MWh over a short horizon with the frozen six-band critic and the
actual future prices.  The label is the reserve with the highest horizon
reward.  The MLP then chooses a reserve from causal features only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from solar_bidding.adaptive_reserve import RESERVE_LEVELS, ReserveSelectorMLP, reserve_features
from solar_bidding.dab_net import extract_causal_features
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.differentiable_hypograph_lp import DifferentiableHypographLPLayer
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import DEFAULT_P_C_GRID
from solar_bidding.stress import StressGenerator

from train_differentiable_hypograph_critic import load_training_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v20_adaptive_reserve"
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)
DT = 5.0 / 60.0
HORIZON = 36
N_STATES = 240


def _rollout(
    critic,
    layer,
    feat: np.ndarray,
    prices: np.ndarray,
    E0: float,
    start: int,
    battery: Battery,
    terminal: float,
) -> float:
    energy = float(E0)
    cash = 0.0
    E_knots = torch.tensor(
        [f * battery.capacity_mwh for f in [0.05, 0.25, 0.50, 0.75, 0.95]],
        dtype=torch.float32,
    ).unsqueeze(-1)
    for h in range(HORIZON):
        idx = start + h
        feat_t = torch.tensor(feat[idx, 1:], dtype=torch.float32).unsqueeze(0)
        scenarios = torch.tensor(prices[idx - 32 : idx], dtype=torch.float32)
        E_t = torch.tensor([energy], dtype=torch.float32)
        with torch.no_grad():
            V, lam = critic(feat_t.repeat(len(E_knots), 1), E_knots)
            slopes = lam.squeeze(-1)
            intercepts = (V - lam * E_knots).squeeze(-1)
            qd, qc, _z = layer(
                slopes,
                intercepts,
                E_t,
                torch.tensor([battery.power_mw]),
                scenarios,
                p_avail_c=torch.tensor([battery.power_mw]),
            )
        actual = float(prices[idx])
        d_clear = 0.0
        for i, band in enumerate(layer.candidate_prices_d):
            if actual >= float(band.item()):
                d_clear += float(qd[i].item())
        c_clear = 0.0
        for i, band in enumerate(layer.candidate_prices_c):
            if actual <= float(band.item()):
                c_clear += float(qc[i].item())
        cash += (
            (actual - battery.degradation_aud_mwh) * d_clear
            + (-actual - battery.degradation_aud_mwh) * c_clear
        ) * DT
        energy = float(
            np.clip(
                energy
                + battery.eta_charge * c_clear * DT
                - d_clear * DT / battery.eta_discharge,
                0.0,
                battery.capacity_mwh,
            )
        )
    return cash + terminal * (energy - float(E0))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    historical = load_training_data()
    stress = StressGenerator(historical).generate(
        56, seed=20261107, spike_probability=0.35, magnitude_scale=1.2
    )
    combined = pd.concat([historical, stress], ignore_index=True)
    feats = np.stack(
        [extract_causal_features(combined, t) for t in range(len(combined))]
    )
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
    layers = {
        R: DifferentiableHypographLPLayer(
            candidate_prices_d=GRID6,
            candidate_prices_c=tuple(DEFAULT_P_C_GRID),
            capacity_mwh=battery.capacity_mwh,
            dt_hours=DT,
            eta_d=battery.eta_discharge,
            eta_c=battery.eta_charge,
            degradation_cost=battery.degradation_aud_mwh,
            cvar_beta=0.05,
            cvar_alpha=0.20,
            reg_eps=1e-3,
            reg_dollar=1e-8,
            enforce_slice_limits=False,
            qp_solver="auto",
            reserve_mwh=R,
        )
        for R in RESERVE_LEVELS
    }

    rng = np.random.default_rng(20261108)
    start_min = len(historical) + 48
    start_max = len(combined) - HORIZON - 2
    states = rng.choice(
        np.arange(start_min, start_max), size=N_STATES, replace=False
    )
    features = []
    labels = []
    rewards_by_level = []
    for index, t in enumerate(states, 1):
        E0 = float(rng.uniform(2.0, battery.capacity_mwh - 2.0))
        terminal = float(np.median(prices[max(0, t - 288) : t]))
        rewards = []
        for R in RESERVE_LEVELS:
            rewards.append(
                _rollout(
                    critic,
                    layers[R],
                    feats,
                    prices,
                    E0,
                    int(t),
                    battery,
                    terminal,
                )
            )
        rewards = np.asarray(rewards, dtype=float)
        features.append(reserve_features(combined, int(t), E0, battery))
        labels.append(int(np.argmax(rewards)))
        rewards_by_level.append(rewards.tolist())
        if index % 20 == 0:
            print(f"rollouts {index}/{N_STATES}", flush=True)

    X = torch.tensor(np.stack(features), dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    split = int(0.8 * len(X))
    model = ReserveSelectorMLP(64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(1, 121):
        model.train()
        permutation = torch.randperm(split)
        total = 0.0
        for start in range(0, split, 32):
            index = permutation[start : start + 32]
            optimizer.zero_grad()
            logits = model(X[index])
            loss = loss_fn(logits, y[index])
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(index)
        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                train_acc = float((model(X[:split]).argmax(-1) == y[:split]).float().mean())
                val_acc = float((model(X[split:]).argmax(-1) == y[split:]).float().mean())
            print(
                f"epoch {epoch:3d} loss {total/split:.4f} train_acc {train_acc:.3f} val_acc {val_acc:.3f}",
                flush=True,
            )
    checkpoint = OUT / "selector_mlp.pt"
    torch.save(model.state_dict(), checkpoint)
    summary = dict(
        n_states=N_STATES,
        horizon=HORIZON,
        reserve_levels=list(RESERVE_LEVELS),
        label_counts={str(level): int((np.asarray(labels) == i).sum()) for i, level in enumerate(RESERVE_LEVELS)},
        train_accuracy=train_acc,
        validation_accuracy=val_acc,
        checkpoint=str(checkpoint.relative_to(ROOT)),
    )
    (OUT / "selector_training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
