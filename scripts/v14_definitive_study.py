"""Milestone V14: Definitive Study & Benchmark for IFAC CPES 2027 / IFT6162.

Incorporates all P0, Critical, and High Priority audit requirements from Milestone V13:
1. Proposition 2 Theory Resolution:
   - Sliced linear and sliced calibrated heuristic LPs isolate the exact role of
     piecewise-linear hypograph slice bounds (q_b <= Delta E_b / Delta t) vs learned marginal valuation.
2. Standard Simplex Trained From Scratch (P0):
   - Trains DABNetV2 with tail_preserving=False from scratch for 150 Stage 1 + 50 Stage 2 epochs
     across seeds {42, 123, 999}, providing a completely unconfounded architectural comparison.
3. Battery Degradation Sensitivity Grid:
   - Evaluates trained Tail-Preserving Simplex vs trained Standard Simplex across
     c_wear in {1.0, 5.0, 10.0, 15.0} AUD/MWh to determine if the Standard Simplex
     revenue edge survives under realistic degradation penalties.
4. Fully Controlled 4-Tier LP Comparison:
   - Tier 1: Standard Wang & Udell 2026 LP (un-sliced, trailing scenarios).
   - Tier 2: Sliced Linear LP (constant lambda=60, identical scenarios and slice bounds).
   - Tier 3: Sliced Calibrated Heuristic SOC LP (lambda=35-120 AUD/MWh matching critic scale).
   - Tier 4: Sliced Critic-Grounded LP (learned neural continuation co-state).
5. Downside Risk Metric Refinement:
   - Evaluates both Window12h_CVaR_Tail_AUD (hybrid cash) and Incremental_Window12h_CVaR_Tail_AUD
     (battery-only incremental cash, isolating downside volatility from passive solar baseload).
6. True Out-of-Sample Chronological Validation:
   - Evaluates on 6 distinct holdout regimes (2,016 intervals = 7 days each):
     (a) July 2025: Winter Negative-Price Arbitrage
     (b) December 2025: Summer Extreme-Spike Scarcity
     (c) October 2026: 18-Month Forward Calm Normal
     (d) August 2026: Untouched Late Winter / Early Spring
     (e) March 2026: Untouched Autumn Calm
     (f) November 2025: Untouched Pre-Summer Renewable Curtailment & Negative Price Saturation
"""
import sys
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import execute_joint
from solar_bidding.bdu_bidding import clear_bdu_bid, BDUBid, BDUBand, MARKET_CAP_2025_AUD
from solar_bidding.dab_net import extract_causal_features, get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import DABNetV2
from solar_bidding.scenario_lp import (
    build_scenario_lp_bid,
    build_heuristic_scenario_lp_bid,
    build_sliced_linear_scenario_lp_bid,
    build_calibrated_heuristic_scenario_lp_bid,
    build_critic_scenario_lp_bid,
    solve_factorial_scenario_lp_bid,
    solve_hypograph_continuation_scenario_lp_bid,
)

OUT_DIR = ROOT / "reports/v14_definitive_study"


def precompute_cache(train_frame: pd.DataFrame, device: torch.device):
    """Precompute causal features, prices, and solar arrays for fast vectorized training."""
    n = len(train_frame)
    feats = np.stack([extract_causal_features(train_frame, t) for t in range(n)])
    prices = train_frame.RRP.to_numpy(dtype=np.float32)
    solar = train_frame.solar_mw.to_numpy(dtype=np.float32)

    feats_t = torch.tensor(feats, dtype=torch.float32, device=device)
    prices_t = torch.tensor(prices, dtype=torch.float32, device=device)
    solar_t = torch.tensor(solar, dtype=torch.float32, device=device)
    return feats_t, prices_t, solar_t


def train_stage1(
    seed: int,
    train_frame: pd.DataFrame,
    cached: tuple,
    battery: Battery,
    device: torch.device,
    tail_preserving: bool = True,
    epochs: int = 150,
) -> DABNetV2:
    """Train Stage 1 with dynamic concave critic grounding."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    feats_t, prices_t, solar_t = cached
    train_len = len(train_frame)
    seq_len = 144
    batch_size = 16
    gamma = 0.995

    prices_np = prices_t.cpu().numpy()
    active_idx = np.where((prices_np > 120.0) | (prices_np < 15.0))[0]
    valid_active = active_idx[(active_idx >= seq_len) & (active_idx < train_len - seq_len - 1)]

    model = DABNetV2(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    actor_params = [p for n, p in model.named_parameters() if not n.startswith("critic")]
    critic_params = list(model.critic.parameters())
    actor_opt = optim.AdamW(actor_params, lr=5e-4, weight_decay=1e-4)
    critic_opt = optim.AdamW(critic_params, lr=1e-3, weight_decay=1e-4)
    actor_sched = optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=epochs, eta_min=5e-5)
    critic_sched = optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=epochs, eta_min=1e-4)

    model.train()
    for ep in range(epochs):
        n_strat = batch_size // 2
        n_unif = batch_size - n_strat

        strat_targets = np.random.choice(valid_active, size=n_strat, replace=False)
        strat_offsets = np.random.randint(0, seq_len // 2, size=n_strat)
        strat_starts = strat_targets - strat_offsets
        unif_starts = np.random.randint(12, train_len - seq_len - 1, size=n_unif)
        start_indices = np.concatenate([strat_starts, unif_starts])

        energies = torch.tensor(
            np.random.uniform(0.0, battery.capacity_mwh, size=(batch_size, 1)),
            dtype=torch.float32,
            device=device,
        )
        init_energies = energies.clone()
        tau = max(6.0, 25.0 * (1.0 - ep / epochs) + 6.0 * (ep / epochs))

        step_rewards = []
        for k in range(seq_len):
            step_times = start_indices + k
            obs_tensor = feats_t[step_times].clone()
            obs_tensor[:, 0] = energies.squeeze(-1) / battery.capacity_mwh

            p_spot = prices_t[step_times].unsqueeze(-1)
            solar_step = solar_t[step_times].unsqueeze(-1)

            Q_c, P_c, Q_d, P_d, _, _ = model(
                obs_tensor,
                energies,
                battery_power_mw=battery.power_mw,
                battery_capacity_mwh=battery.capacity_mwh,
                degradation_aud_mwh=battery.degradation_aud_mwh,
                tail_preserving=tail_preserving,
            )

            c_clr, d_clr = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=tau)
            c_clr = c_clr.unsqueeze(-1)
            d_clr = d_clr.unsqueeze(-1)

            next_energies = energies + battery.eta_charge * c_clr * DT - (d_clr * DT) / battery.eta_discharge
            next_energies = torch.clamp(next_energies, 0.0, battery.capacity_mwh)

            uncapped_exp = solar_step + d_clr - c_clr
            curtailed_mw = torch.clamp(uncapped_exp - battery.connection_mw, min=0.0)
            base_exp = uncapped_exp - curtailed_mw

            solar_alone_exp = torch.clamp(solar_step, max=battery.connection_mw)
            solar_alone_cash = p_spot * solar_alone_exp * DT

            hybrid_cash = p_spot * base_exp * DT
            wear = battery.degradation_aud_mwh * (c_clr + d_clr) * DT
            r_t = hybrid_cash - solar_alone_cash - wear

            step_rewards.append(r_t)
            energies = next_energies

        discounted_returns = torch.zeros(batch_size, 1, device=device)
        for k in reversed(range(seq_len)):
            discounted_returns = step_rewards[k] + gamma * discounted_returns

        terminal_context = feats_t[start_indices + seq_len, 1:]
        init_context = feats_t[start_indices, 1:]

        with torch.no_grad():
            V_terminal, _ = model.critic(terminal_context, energies)
        critic_target = discounted_returns.detach() + (gamma ** seq_len) * V_terminal
        V_init, _ = model.critic(init_context, init_energies)
        critic_loss = F.smooth_l1_loss(V_init / 1000.0, critic_target / 1000.0)

        for p in model.critic.parameters():
            p.requires_grad = False
        V_terminal_frozen, _ = model.critic(terminal_context, energies)
        for p in model.critic.parameters():
            p.requires_grad = True

        actor_objective = discounted_returns + (gamma ** seq_len) * V_terminal_frozen
        actor_loss = -torch.mean(actor_objective) / 1000.0

        actor_opt.zero_grad()
        actor_loss.backward(retain_graph=True)
        nn.utils.clip_grad_norm_(actor_params, 5.0)
        actor_opt.step()
        actor_sched.step()

        critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic_params, 5.0)
        critic_opt.step()
        critic_sched.step()

    return model


def run_stage2_training(
    initial_state: dict,
    seed: int,
    train_frame: pd.DataFrame,
    cached: tuple,
    battery: Battery,
    device: torch.device,
    beta_cvar: float,
    tail_preserving: bool = True,
    epochs_s2: int = 50,
) -> DABNetV2:
    """Run matched-budget Stage 2 post-training branching from initial_state."""
    torch.manual_seed(seed + 1000)
    np.random.seed(seed + 1000)

    feats_t, prices_t, solar_t = cached
    train_len = len(train_frame)
    seq_len = 144
    batch_size = 16
    gamma = 0.995
    alpha_quantile = 0.20

    prices_np = prices_t.cpu().numpy()
    active_idx = np.where((prices_np > 120.0) | (prices_np < 15.0))[0]
    valid_active = active_idx[(active_idx >= seq_len) & (active_idx < train_len - seq_len - 1)]

    model = DABNetV2(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    model.load_state_dict({k: v.clone() for k, v in initial_state.items()})

    actor_params = [p for n, p in model.named_parameters() if not n.startswith("critic")]
    actor_opt = optim.AdamW(actor_params, lr=1e-4, weight_decay=1e-4)
    actor_sched = optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=epochs_s2, eta_min=1e-5)

    model.train()
    for ep in range(epochs_s2):
        n_strat = batch_size // 2
        n_unif = batch_size - n_strat

        strat_targets = np.random.choice(valid_active, size=n_strat, replace=False)
        strat_offsets = np.random.randint(0, seq_len // 2, size=n_strat)
        strat_starts = strat_targets - strat_offsets
        unif_starts = np.random.randint(12, train_len - seq_len - 1, size=n_unif)
        start_indices = np.concatenate([strat_starts, unif_starts])

        energies = torch.tensor(
            np.random.uniform(0.0, battery.capacity_mwh, size=(batch_size, 1)),
            dtype=torch.float32,
            device=device,
        )
        tau = max(3.0, 6.0 * (1.0 - ep / epochs_s2) + 3.0 * (ep / epochs_s2))

        step_rewards_s2 = []
        for k in range(seq_len):
            step_times = start_indices + k
            obs_tensor = feats_t[step_times].clone()
            obs_tensor[:, 0] = energies.squeeze(-1) / battery.capacity_mwh

            p_spot = prices_t[step_times].unsqueeze(-1)
            solar_step = solar_t[step_times].unsqueeze(-1)

            Q_c, P_c, Q_d, P_d, _, _ = model(
                obs_tensor,
                energies,
                battery_power_mw=battery.power_mw,
                battery_capacity_mwh=battery.capacity_mwh,
                degradation_aud_mwh=battery.degradation_aud_mwh,
                tail_preserving=tail_preserving,
            )

            c_clr, d_clr = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=tau)
            c_clr = c_clr.unsqueeze(-1)
            d_clr = d_clr.unsqueeze(-1)

            next_energies = energies + battery.eta_charge * c_clr * DT - (d_clr * DT) / battery.eta_discharge
            next_energies = torch.clamp(next_energies, 0.0, battery.capacity_mwh)

            uncapped_exp = solar_step + d_clr - c_clr
            curtailed_mw = torch.clamp(uncapped_exp - battery.connection_mw, min=0.0)
            base_exp = uncapped_exp - curtailed_mw

            solar_alone_exp = torch.clamp(solar_step, max=battery.connection_mw)
            solar_alone_cash = p_spot * solar_alone_exp * DT

            hybrid_cash = p_spot * base_exp * DT
            wear = battery.degradation_aud_mwh * (c_clr + d_clr) * DT
            r_t = hybrid_cash - solar_alone_cash - wear

            step_rewards_s2.append(r_t)
            energies = next_energies

        discounted_returns_s2 = torch.zeros(batch_size, 1, device=device)
        for k in reversed(range(seq_len)):
            discounted_returns_s2 = step_rewards_s2[k] + gamma * discounted_returns_s2

        terminal_context = feats_t[start_indices + seq_len, 1:]
        for p in model.critic.parameters():
            p.requires_grad = False
        V_term_frozen, _ = model.critic(terminal_context, energies)
        for p in model.critic.parameters():
            p.requires_grad = True

        total_returns = discounted_returns_s2 + (gamma ** seq_len) * V_term_frozen
        returns_k = total_returns / 1000.0
        losses_k = -returns_k

        mean_ret_k = torch.mean(returns_k)
        if beta_cvar > 1e-6:
            q_alpha = torch.quantile(losses_k, 1.0 - alpha_quantile)
            cvar_mask = (losses_k >= q_alpha).float()
            cvar_k = torch.sum(losses_k * cvar_mask) / (torch.sum(cvar_mask) + 1e-6)
            loss = -mean_ret_k + beta_cvar * cvar_k
        else:
            loss = -mean_ret_k

        actor_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor_params, 5.0)
        actor_opt.step()
        actor_sched.step()

    return model


def train_nocritic_baseline(
    seed: int,
    train_frame: pd.DataFrame,
    cached: tuple,
    battery: Battery,
    device: torch.device,
    epochs: int = 150,
) -> DABNetV2:
    """Train No-Critic baseline with static $60/MWh hurdle."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    feats_t, prices_t, solar_t = cached
    train_len = len(train_frame)
    seq_len = 144
    batch_size = 16
    gamma = 0.995

    prices_np = prices_t.cpu().numpy()
    active_idx = np.where((prices_np > 120.0) | (prices_np < 15.0))[0]
    valid_active = active_idx[(active_idx >= seq_len) & (active_idx < train_len - seq_len - 1)]

    m_nocritic = DABNetV2(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    actor_params_nc = [p for n, p in m_nocritic.named_parameters() if not n.startswith("critic")]
    actor_opt_nc = optim.AdamW(actor_params_nc, lr=5e-4, weight_decay=1e-4)
    actor_sched_nc = optim.lr_scheduler.CosineAnnealingLR(actor_opt_nc, T_max=epochs, eta_min=5e-5)

    m_nocritic.train()
    for ep in range(epochs):
        n_strat = batch_size // 2
        n_unif = batch_size - n_strat
        strat_targets = np.random.choice(valid_active, size=n_strat, replace=False)
        strat_offsets = np.random.randint(0, seq_len // 2, size=n_strat)
        strat_starts = strat_targets - strat_offsets
        unif_starts = np.random.randint(12, train_len - seq_len - 1, size=n_unif)
        start_indices = np.concatenate([strat_starts, unif_starts])

        energies = torch.tensor(
            np.random.uniform(0.0, battery.capacity_mwh, size=(batch_size, 1)),
            dtype=torch.float32,
            device=device,
        )
        tau = max(6.0, 25.0 * (1.0 - ep / epochs) + 6.0 * (ep / epochs))

        step_rewards_nc = []
        for k in range(seq_len):
            step_times = start_indices + k
            obs_tensor = feats_t[step_times].clone()
            obs_tensor[:, 0] = energies.squeeze(-1) / battery.capacity_mwh
            p_spot = prices_t[step_times].unsqueeze(-1)
            solar_step = solar_t[step_times].unsqueeze(-1)

            fixed_hurdle = torch.full((batch_size, 1), 60.0, device=device)
            Q_c, P_c, Q_d, P_d = m_nocritic.forward_actor_only(
                obs_tensor,
                energies,
                fixed_hurdle,
                battery_power_mw=battery.power_mw,
                battery_capacity_mwh=battery.capacity_mwh,
                degradation_aud_mwh=battery.degradation_aud_mwh,
                tail_preserving=True,
            )

            c_clr, d_clr = m_nocritic.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=tau)
            c_clr = c_clr.unsqueeze(-1)
            d_clr = d_clr.unsqueeze(-1)

            next_energies = energies + battery.eta_charge * c_clr * DT - (d_clr * DT) / battery.eta_discharge
            next_energies = torch.clamp(next_energies, 0.0, battery.capacity_mwh)

            uncapped_exp = solar_step + d_clr - c_clr
            curtailed_mw = torch.clamp(uncapped_exp - battery.connection_mw, min=0.0)
            base_exp = uncapped_exp - curtailed_mw

            solar_alone_exp = torch.clamp(solar_step, max=battery.connection_mw)
            solar_alone_cash = p_spot * solar_alone_exp * DT
            hybrid_cash = p_spot * base_exp * DT
            wear = battery.degradation_aud_mwh * (c_clr + d_clr) * DT
            r_t = hybrid_cash - solar_alone_cash - wear

            step_rewards_nc.append(r_t)
            energies = next_energies

        discounted_returns_nc = torch.zeros(batch_size, 1, device=device)
        for k in reversed(range(seq_len)):
            discounted_returns_nc = step_rewards_nc[k] + gamma * discounted_returns_nc

        static_term = (gamma ** seq_len) * energies * 60.0
        actor_objective_nc = discounted_returns_nc + static_term
        actor_loss_nc = -torch.mean(actor_objective_nc) / 1000.0

        actor_opt_nc.zero_grad()
        actor_loss_nc.backward()
        nn.utils.clip_grad_norm_(actor_params_nc, 5.0)
        actor_opt_nc.step()
        actor_sched_nc.step()

    return m_nocritic


def train_seed_bundle(
    seed: int,
    train_frame: pd.DataFrame,
    cached: tuple,
    battery: Battery,
    device: torch.device,
) -> Dict[str, DABNetV2]:
    """Train complete model suite for a seed including Standard Simplex trained from scratch."""
    print(f"\n=======================================================", flush=True)
    print(f"Training Seed {seed} Model Suite...", flush=True)
    print(f"=======================================================", flush=True)

    # 1. Stage 1 with Tail-Preserving Simplex
    t0 = time.time()
    m_stage1_tp = train_stage1(seed, train_frame, cached, battery, device, tail_preserving=True, epochs=150)
    stage1_tp_state = {k: v.clone() for k, v in m_stage1_tp.state_dict().items()}
    print(f"Seed {seed} Stage 1 (Tail-Preserving) complete in {time.time() - t0:.1f}s", flush=True)

    # 2. Stage 2 Mean-CVaR (beta=0.05, 50 epochs, Tail-Preserving)
    t1 = time.time()
    m_cvar_tp = run_stage2_training(stage1_tp_state, seed, train_frame, cached, battery, device, beta_cvar=0.05, tail_preserving=True, epochs_s2=50)
    print(f"Seed {seed} Stage 2 Mean-CVaR (Tail-Preserving) complete in {time.time() - t1:.1f}s", flush=True)

    # 3. Stage 2 Risk-Neutral (beta=0.0, 50 epochs, Tail-Preserving)
    t2 = time.time()
    m_rn_tp = run_stage2_training(stage1_tp_state, seed, train_frame, cached, battery, device, beta_cvar=0.0, tail_preserving=True, epochs_s2=50)
    print(f"Seed {seed} Stage 2 Risk-Neutral (Tail-Preserving) complete in {time.time() - t2:.1f}s", flush=True)

    # 4. Warm-Start Only (Stage 1 only, Tail-Preserving)
    m_warmstart = DABNetV2(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    m_warmstart.load_state_dict({k: v.clone() for k, v in stage1_tp_state.items()})

    # 5. Standard Simplex Trained From Scratch (P0 Requirement):
    # Stage 1 (150 ep, tail_preserving=False) -> Stage 2 Mean-CVaR (50 ep, tail_preserving=False)
    t3 = time.time()
    m_stage1_std = train_stage1(seed, train_frame, cached, battery, device, tail_preserving=False, epochs=150)
    stage1_std_state = {k: v.clone() for k, v in m_stage1_std.state_dict().items()}
    m_std_trained = run_stage2_training(stage1_std_state, seed, train_frame, cached, battery, device, beta_cvar=0.05, tail_preserving=False, epochs_s2=50)
    print(f"Seed {seed} Standard Simplex Trained-From-Scratch (S1+S2) complete in {time.time() - t3:.1f}s", flush=True)

    # 6. No-Critic Baseline (Stage 1 only, static $60 hurdle)
    t4 = time.time()
    m_nocritic = train_nocritic_baseline(seed, train_frame, cached, battery, device, epochs=150)
    print(f"Seed {seed} No-Critic Baseline complete in {time.time() - t4:.1f}s", flush=True)

    return {
        "m_cvar_tp": m_cvar_tp,
        "m_rn_tp": m_rn_tp,
        "m_warmstart": m_warmstart,
        "m_std_trained": m_std_trained,
        "m_nocritic": m_nocritic,
    }


def evaluate_policy_generic(
    policy_name: str,
    policy_fn,
    frame: pd.DataFrame,
    start_idx: int,
    test_len: int,
    battery: Battery,
    regime_name: str,
    seed: Optional[int] = None,
) -> dict:
    """Evaluate any bidding policy under the certified AEMO-consistent simulator."""
    terminal = float(frame.RRP.iloc[:4032].median())
    rng = np.random.default_rng(1701)
    activation = (rng.uniform(size=test_len) < 0.010416666666666666).astype(float)

    energy = battery.initial_mwh
    rows = []
    infeasibility_count = 0

    for i in range(test_len):
        t = start_idx + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        cap = get_market_cap_for_timestamp(ts)

        bid = policy_fn(frame, t, energy, battery, cap)
        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=actual_p)
        ctrl = np.array([cleared_c, cleared_d, 0.0, energy, 0.0, 0.0])

        try:
            row = execute_joint(battery, energy, ctrl, actual_p, actual_q, actual_solar, act, recourse_curtailment=True)
            row["timestamp"] = str(ts)
            row["infeasible"] = False
            rows.append(row)
            energy = row["energy_mwh"]
        except ValueError:
            infeasibility_count += 1
            rows.append(dict(
                energy_before_mwh=energy,
                energy_mwh=energy,
                charge_mw=0.0,
                discharge_mw=0.0,
                enabled_reserve_mw=0.0,
                curtail_fraction=1.0,
                curtailed_mw=actual_solar,
                base_export_mw=0.0,
                mean_export_mw=0.0,
                peak_export_mw=0.0,
                price=actual_p,
                reserve_price=actual_q,
                solar_mw=actual_solar,
                activation_fraction=act,
                activation_energy_mwh=0.0,
                base_energy_cash_aud=0.0,
                activation_energy_cash_aud=0.0,
                capacity_cash_aud=0.0,
                degradation_aud=0.0,
                reward_aud=0.0,
                timestamp=str(ts),
                infeasible=True,
            ))

    df_res = pd.DataFrame(rows)
    cash = float(df_res.reward_aud.sum())
    end_energy = float(df_res.energy_mwh.iloc[-1])
    mark = terminal * (end_energy - battery.initial_mwh)
    net_val = cash + mark

    charge_mwh = float((df_res.charge_mw * DT).sum())
    discharge_mwh = float((df_res.discharge_mw * DT).sum())
    throughput_mwh = charge_mwh + discharge_mwh
    efc = throughput_mwh / (2.0 * battery.capacity_mwh)
    wear = float(df_res.degradation_aud.sum())

    # Incremental battery metrics
    solar_alone_cash = float((df_res.price * np.minimum(df_res.solar_mw, battery.connection_mw) * DT).sum())
    inc_val = net_val - solar_alone_cash
    inc_cap_eff = inc_val / max(0.1, throughput_mwh)

    # Downside daily risk (7 days)
    num_days = test_len // 288
    daily_cash = [float(df_res.reward_aud.iloc[d * 288 : (d + 1) * 288].sum()) for d in range(num_days)]
    worst_day_aud = min(daily_cash) if daily_cash else 0.0

    # Downside 12-hour window CVaR (14 windows of 144 intervals each)
    num_12h_windows = test_len // 144
    window_cash = [float(df_res.reward_aud.iloc[w * 144 : (w + 1) * 144].sum()) for w in range(num_12h_windows)]
    if window_cash:
        sorted_window_cash = sorted(window_cash)
        k_tail = max(1, int(np.ceil(0.20 * len(sorted_window_cash))))
        window12h_cvar_aud = float(np.mean(sorted_window_cash[:k_tail]))
    else:
        window12h_cvar_aud = 0.0

    # Incremental 12-hour window CVaR (battery only, subtracting passive solar)
    solar_alone_step = df_res.price * np.minimum(df_res.solar_mw, battery.connection_mw) * DT
    inc_step = df_res.reward_aud - solar_alone_step
    window_inc_cash = [float(inc_step.iloc[w * 144 : (w + 1) * 144].sum()) for w in range(num_12h_windows)]
    if window_inc_cash:
        sorted_window_inc_cash = sorted(window_inc_cash)
        k_tail = max(1, int(np.ceil(0.20 * len(sorted_window_inc_cash))))
        inc_window12h_cvar_aud = float(np.mean(sorted_window_inc_cash[:k_tail]))
    else:
        inc_window12h_cvar_aud = 0.0

    spike_mask = df_res.price >= 1000.0
    spike_count = int(spike_mask.sum())
    if spike_count > 0:
        spike_dis = float((df_res.loc[spike_mask, "discharge_mw"] * DT).sum())
        max_possible_spike_mwh = float(spike_count * battery.power_mw * DT)
        spike_capture_pct = (spike_dis / max_possible_spike_mwh) * 100.0 if max_possible_spike_mwh > 0 else 0.0
    else:
        spike_dis = 0.0
        spike_capture_pct = 0.0

    return dict(
        Regime=regime_name,
        Policy=policy_name,
        Seed=seed if seed is not None else 0,
        Net_Value_AUD=net_val,
        Cash_AUD=cash,
        Inventory_Mark_AUD=mark,
        Passive_Solar_AUD=solar_alone_cash,
        Incremental_Value_AUD=inc_val,
        Full_Cycles=efc,
        Wear_Cost_AUD=wear,
        Throughput_MWh=throughput_mwh,
        Capital_Efficiency_AUD_MWh=net_val / max(0.1, throughput_mwh),
        Incremental_Capital_Efficiency_AUD_MWh=inc_cap_eff,
        Worst_Day_Cash_AUD=worst_day_aud,
        Window12h_CVaR_Tail_AUD=window12h_cvar_aud,
        Incremental_Window12h_CVaR_Tail_AUD=inc_window12h_cvar_aud,
        Spike_Discharge_MWh=spike_dis,
        Spike_Capture_Pct=spike_capture_pct,
        Infeasibility_Count=infeasibility_count,
        Degradation_Cost_AUD_MWh=battery.degradation_aud_mwh,
    )


def run_v14_definitive_study():
    """Main execution entrypoint for Milestone V14."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Milestone V14 Definitive Study on {device}...")

    base_battery = Battery(
        power_mw=10.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=1.0,
        connection_mw=15.0,
    )

    # 1. Historical Training Data (Jan + Apr 2025)
    df_jan = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_01/market.csv")
    df_apr = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_04/market.csv")
    train_frame = pd.concat([df_jan, df_apr], ignore_index=True)
    train_frame.timestamp = pd.to_datetime(train_frame.timestamp)
    cached = precompute_cache(train_frame, device)

    # 2. Six Holdout Regimes (2,016 intervals = 7 days each)
    holdouts = [
        # Original 3 regimes
        ("July 2025 (Winter Negative)", ROOT / "data/expanded/reserve_validation_2025_07/market.csv", 6048),
        ("December 2025 (Extreme Spikes)", ROOT / "data/expanded/december_stress/market.csv", 8064),
        ("October 2026 (Calm Normal)", ROOT / "reports/mechanism_replication/calendar_01/market.csv", 6048),
        # 3 Fresh Untouched Regimes
        ("August 2026 (Untouched Late Winter)", ROOT / "data/expanded/august/market.csv", 4032),
        ("March 2026 (Untouched Autumn Calm)", ROOT / "data/expanded/march_confirmatory/market.csv", 4032),
        ("November 2025 (Untouched Pre-Summer Volatility)", ROOT / "data/expanded/november_dfl_stress/market.csv", 4032),
    ]

    seeds = [42, 123, 999]
    all_benchmark_rows = []
    all_wear_rows = []
    all_lp_rows = []

    # =========================================================================
    # Part 1: Deterministic LP Comparators & Baselines (Seed Independent)
    # =========================================================================
    print("\n--- Evaluating Deterministic Baselines & Controlled LP Tiers ---", flush=True)
    for reg_name, path, start_idx in holdouts:
        frame = pd.read_csv(path)
        frame.timestamp = pd.to_datetime(frame.timestamp)

        # Baseline 1: Passive Solar Alone
        res_passive = evaluate_policy_generic(
            "Passive Solar Reference",
            lambda f, t, e, b, cap: BDUBid(consumption_bands=[], generation_bands=[]),
            frame, start_idx, 2016, base_battery, reg_name, seed=0,
        )
        all_benchmark_rows.append(res_passive)

        # Baseline 2a: Fixed $500 Sell / $30 Buy (V13 Baseline)
        def make_fixed_bid_v13(f, t, e, b, cap):
            avail_c = min(b.power_mw, (b.capacity_mwh - e) / (b.eta_charge * DT))
            avail_d = min(b.power_mw, e * b.eta_discharge / DT)
            c_bands = [BDUBand(1, avail_c, 30.0)] if avail_c > 1e-5 else []
            d_bands = [BDUBand(1, avail_d, 500.0)] if avail_d > 1e-5 else []
            bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
            bid.validate(avail_c, avail_d, market_cap_aud=cap)
            return bid
        res_fixed_v13 = evaluate_policy_generic("Fixed $500 Sell (Buy $30, V13 Standard)", make_fixed_bid_v13, frame, start_idx, 2016, base_battery, reg_name, seed=0)
        all_benchmark_rows.append(res_fixed_v13)

        # Baseline 2b: Fixed $500 Sell / -$50 Buy (Conservative Floor)
        def make_fixed_bid_cons(f, t, e, b, cap):
            avail_c = min(b.power_mw, (b.capacity_mwh - e) / (b.eta_charge * DT))
            avail_d = min(b.power_mw, e * b.eta_discharge / DT)
            c_bands = [BDUBand(1, avail_c, -50.0)] if avail_c > 1e-5 else []
            d_bands = [BDUBand(1, avail_d, 500.0)] if avail_d > 1e-5 else []
            bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
            bid.validate(avail_c, avail_d, market_cap_aud=cap)
            return bid
        res_fixed_cons = evaluate_policy_generic("Fixed $500 Sell (Buy -$50, Conservative)", make_fixed_bid_cons, frame, start_idx, 2016, base_battery, reg_name, seed=0)
        all_benchmark_rows.append(res_fixed_cons)

        # LP Tier 1: Standard Wang & Udell 2026 Scenario LP Surrogate (un-sliced)
        res_lp_tier1 = evaluate_policy_generic(
            "Scenario Mean-CVaR LP Surrogate (inspired by Wang & Udell 2026)",
            lambda f, t, e, b, cap: build_scenario_lp_bid(f, t, e, b, cap, beta_cvar=0.05),
            frame, start_idx, 2016, base_battery, reg_name, seed=0,
        )
        all_benchmark_rows.append(res_lp_tier1)
        all_lp_rows.append({**res_lp_tier1, "LP_Tier": "Tier 1: Standard Wang & Udell 2026 (Un-sliced)"})

        # LP Tier 2: Sliced Linear Scenario LP (constant lambda=60)
        res_lp_tier2 = evaluate_policy_generic(
            "Sliced Linear Scenario LP ($60)",
            lambda f, t, e, b, cap: build_sliced_linear_scenario_lp_bid(f, t, e, b, cap, terminal_val_aud_mwh=60.0, beta_cvar=0.05),
            frame, start_idx, 2016, base_battery, reg_name, seed=0,
        )
        all_benchmark_rows.append(res_lp_tier2)
        all_lp_rows.append({**res_lp_tier2, "LP_Tier": "Tier 2: Sliced Linear LP (lambda=60)"})

        # LP Tier 3: Sliced Calibrated Heuristic SOC LP (lambda=35-120)
        res_lp_tier3 = evaluate_policy_generic(
            "Sliced Calibrated Heuristic SOC LP",
            lambda f, t, e, b, cap: build_calibrated_heuristic_scenario_lp_bid(f, t, e, b, cap, beta_cvar=0.05),
            frame, start_idx, 2016, base_battery, reg_name, seed=0,
        )
        all_benchmark_rows.append(res_lp_tier3)
        all_lp_rows.append({**res_lp_tier3, "LP_Tier": "Tier 3: Sliced Calibrated Heuristic SOC LP"})

    # =========================================================================
    # Part 2: Train and Evaluate Neural Models Across Seeds
    # =========================================================================
    trained_bundles = {}
    for s in seeds:
        ck_cvar = OUT_DIR / f"dab_net_v2_cvar_seed_{s}.pt"
        ck_rn = OUT_DIR / f"dab_net_v2_risk_neutral_seed_{s}.pt"
        ck_ws = OUT_DIR / f"dab_net_v2_warmstart_seed_{s}.pt"
        ck_std = OUT_DIR / f"dab_net_v2_std_simplex_seed_{s}.pt"
        ck_nc = OUT_DIR / f"dab_net_v2_nocritic_seed_{s}.pt"

        if ck_cvar.exists() and ck_rn.exists() and ck_ws.exists() and ck_std.exists() and ck_nc.exists():
            print(f"Loading pre-trained checkpoints for seed {s} from {OUT_DIR}...", flush=True)
            m_cvar_tp = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
            m_cvar_tp.load_state_dict(torch.load(ck_cvar, map_location=device))
            m_cvar_tp.eval()

            m_rn_tp = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
            m_rn_tp.load_state_dict(torch.load(ck_rn, map_location=device))
            m_rn_tp.eval()

            m_warmstart = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
            m_warmstart.load_state_dict(torch.load(ck_ws, map_location=device))
            m_warmstart.eval()

            m_std_trained = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
            m_std_trained.load_state_dict(torch.load(ck_std, map_location=device))
            m_std_trained.eval()

            m_nocritic = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
            m_nocritic.load_state_dict(torch.load(ck_nc, map_location=device))
            m_nocritic.eval()

            bundle = {
                "m_cvar_tp": m_cvar_tp,
                "m_rn_tp": m_rn_tp,
                "m_warmstart": m_warmstart,
                "m_std_trained": m_std_trained,
                "m_nocritic": m_nocritic,
            }
        else:
            bundle = train_seed_bundle(s, train_frame, cached, base_battery, device)
            # Save model checkpoints
            torch.save(bundle["m_cvar_tp"].state_dict(), ck_cvar)
            torch.save(bundle["m_rn_tp"].state_dict(), ck_rn)
            torch.save(bundle["m_warmstart"].state_dict(), ck_ws)
            torch.save(bundle["m_std_trained"].state_dict(), ck_std)
            torch.save(bundle["m_nocritic"].state_dict(), ck_nc)

        trained_bundles[s] = bundle

        m_cvar_tp = bundle["m_cvar_tp"]
        m_rn_tp = bundle["m_rn_tp"]
        m_warmstart = bundle["m_warmstart"]
        m_std_trained = bundle["m_std_trained"]
        m_nocritic = bundle["m_nocritic"]

        def make_eval_fn(net, tail_preserving=True, lambda_override=None):
            def fn(f, t, e, b, cap):
                feat = extract_causal_features(f, t)
                feat[0] = e / b.capacity_mwh
                return net.export_bdu_bid(
                    feat,
                    e,
                    b,
                    market_cap_aud=cap,
                    lambda_override=lambda_override,
                    tail_preserving=tail_preserving,
                    device=device,
                )
            return fn

        for reg_name, path, start_idx in holdouts:
            frame = pd.read_csv(path)
            frame.timestamp = pd.to_datetime(frame.timestamp)

            # 1. DAB-Net V2 Full (Tail-Preserving, Mean-CVaR beta=0.05)
            res_cvar = evaluate_policy_generic(
                "DAB-Net V2 Full (Mean-CVaR, Tail-Preserving)",
                make_eval_fn(m_cvar_tp, tail_preserving=True),
                frame, start_idx, 2016, base_battery, reg_name, seed=s,
            )
            all_benchmark_rows.append(res_cvar)

            # 2. DAB-Net V2 Risk-Neutral (Tail-Preserving, beta=0.0)
            res_rn = evaluate_policy_generic(
                "DAB-Net V2 Risk-Neutral (Matched 50ep)",
                make_eval_fn(m_rn_tp, tail_preserving=True),
                frame, start_idx, 2016, base_battery, reg_name, seed=s,
            )
            all_benchmark_rows.append(res_rn)

            # 3. DAB-Net V2 Warm-Start Only (Stage 1 only)
            res_ws = evaluate_policy_generic(
                "DAB-Net V2 Warm-Start Only (Stage 1)",
                make_eval_fn(m_warmstart, tail_preserving=True),
                frame, start_idx, 2016, base_battery, reg_name, seed=s,
            )
            all_benchmark_rows.append(res_ws)

            # 4. Standard Simplex Trained From Scratch (P0 Requirement)
            res_std_trained = evaluate_policy_generic(
                "DAB-Net V2 (Standard Simplex Trained From Scratch)",
                make_eval_fn(m_std_trained, tail_preserving=False),
                frame, start_idx, 2016, base_battery, reg_name, seed=s,
            )
            all_benchmark_rows.append(res_std_trained)

            # 5. Standard Simplex Untrained Toggle (Confirming V13 test)
            res_std_toggle = evaluate_policy_generic(
                "DAB-Net V2 (Standard Simplex Untrained Toggle)",
                make_eval_fn(m_cvar_tp, tail_preserving=False),
                frame, start_idx, 2016, base_battery, reg_name, seed=s,
            )
            all_benchmark_rows.append(res_std_toggle)

            # 6. DAB-Net V2 No-Critic (Static $60 hurdle)
            res_nocritic = evaluate_policy_generic(
                "DAB-Net V2 (No Critic, Static $60)",
                make_eval_fn(m_nocritic, tail_preserving=True, lambda_override=60.0),
                frame, start_idx, 2016, base_battery, reg_name, seed=s,
            )
            all_benchmark_rows.append(res_nocritic)

            # 7. LP Tier 4: Sliced Critic-Grounded LP (using learned critic from m_cvar_tp)
            res_lp_tier4 = evaluate_policy_generic(
                "Sliced Critic-Grounded Scenario LP",
                lambda f, t, e, b, cap: build_critic_scenario_lp_bid(
                    f, t, e, b, cap, critic=m_cvar_tp.critic, device=device, beta_cvar=0.05
                ),
                frame, start_idx, 2016, base_battery, reg_name, seed=s,
            )
            all_benchmark_rows.append(res_lp_tier4)
            all_lp_rows.append({**res_lp_tier4, "LP_Tier": "Tier 4: Sliced Critic-Grounded LP"})

            # 8. Exact Hypograph Continuation LP (Learned Critic)
            res_lp_hypo = evaluate_policy_generic(
                "Exact Hypograph Continuation LP (Learned Critic)",
                lambda f, t, e, b, cap: solve_hypograph_continuation_scenario_lp_bid(
                    f, t, e, b, cap, critic=m_cvar_tp.critic, device=device, beta_cvar=0.05
                ),
                frame, start_idx, 2016, base_battery, reg_name, seed=s,
            )
            all_benchmark_rows.append(res_lp_hypo)
            all_lp_rows.append({**res_lp_hypo, "LP_Tier": "Exact Hypograph Continuation LP (Learned Critic)"})

    # =========================================================================
    # Part 3: Battery Degradation Wear Sensitivity Grid
    # =========================================================================
    print("\n--- Running Battery Degradation Wear Sensitivity Grid ---", flush=True)
    wear_costs = [1.0, 5.0, 10.0, 15.0]

    for c_wear in wear_costs:
        test_battery = Battery(
            power_mw=base_battery.power_mw,
            capacity_mwh=base_battery.capacity_mwh,
            initial_mwh=base_battery.initial_mwh,
            eta_charge=base_battery.eta_charge,
            eta_discharge=base_battery.eta_discharge,
            degradation_aud_mwh=c_wear,
            connection_mw=base_battery.connection_mw,
        )

        for s in seeds:
            m_tp = trained_bundles[s]["m_cvar_tp"]
            m_std = trained_bundles[s]["m_std_trained"]

            def make_wear_fn(net, tail_preserving):
                def fn(f, t, e, b, cap):
                    feat = extract_causal_features(f, t)
                    feat[0] = e / b.capacity_mwh
                    return net.export_bdu_bid(
                        feat,
                        e,
                        b,
                        market_cap_aud=cap,
                        tail_preserving=tail_preserving,
                        device=device,
                    )
                return fn

            for reg_name, path, start_idx in holdouts:
                frame = pd.read_csv(path)
                frame.timestamp = pd.to_datetime(frame.timestamp)

                res_tp_wear = evaluate_policy_generic(
                    "Tail-Preserving Simplex",
                    make_wear_fn(m_tp, tail_preserving=True),
                    frame, start_idx, 2016, test_battery, reg_name, seed=s,
                )
                all_wear_rows.append(res_tp_wear)

                res_std_wear = evaluate_policy_generic(
                    "Standard Simplex (Trained)",
                    make_wear_fn(m_std, tail_preserving=False),
                    frame, start_idx, 2016, test_battery, reg_name, seed=s,
                )
                all_wear_rows.append(res_std_wear)

    # =========================================================================
    # Part 4: Save Raw Datasets and Aggregated Summaries
    # =========================================================================
    df_raw = pd.DataFrame(all_benchmark_rows)
    df_raw.to_csv(OUT_DIR / "v14_definitive_raw.csv", index=False)

    df_wear = pd.DataFrame(all_wear_rows)
    df_wear.to_csv(OUT_DIR / "v14_wear_sensitivity.csv", index=False)

    df_lp = pd.DataFrame(all_lp_rows)
    df_lp.to_csv(OUT_DIR / "v14_lp_4tier_controlled.csv", index=False)

    # Compute Benchmark Summary across seeds
    summary_rows = []
    for (reg, pol), grp in df_raw.groupby(["Regime", "Policy"], sort=False):
        summary_rows.append({
            "Regime": reg,
            "Policy": pol,
            "Net_Mean": grp.Net_Value_AUD.mean(),
            "Net_Std": grp.Net_Value_AUD.std() if len(grp) > 1 else 0.0,
            "IncVal_Mean": grp.Incremental_Value_AUD.mean(),
            "IncVal_Std": grp.Incremental_Value_AUD.std() if len(grp) > 1 else 0.0,
            "Cycles_Mean": grp.Full_Cycles.mean(),
            "Cycles_Std": grp.Full_Cycles.std() if len(grp) > 1 else 0.0,
            "IncCapEff_Mean": grp.Incremental_Capital_Efficiency_AUD_MWh.mean(),
            "IncCapEff_Std": grp.Incremental_Capital_Efficiency_AUD_MWh.std() if len(grp) > 1 else 0.0,
            "WorstDay_Mean": grp.Worst_Day_Cash_AUD.mean(),
            "Window12h_CVaR_Mean": grp.Window12h_CVaR_Tail_AUD.mean(),
            "Inc_Window12h_CVaR_Mean": grp.Incremental_Window12h_CVaR_Tail_AUD.mean(),
            "SpikeCap_Mean": grp.Spike_Capture_Pct.mean(),
            "SpikeCap_Std": grp.Spike_Capture_Pct.std() if len(grp) > 1 else 0.0,
            "Total_Infeas": int(grp.Infeasibility_Count.sum()),
        })
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUT_DIR / "v14_definitive_summary.csv", index=False)

    # Compute Wear Sensitivity Summary
    wear_summary_rows = []
    for (c_w, reg, pol), grp in df_wear.groupby(["Degradation_Cost_AUD_MWh", "Regime", "Policy"], sort=False):
        wear_summary_rows.append({
            "Degradation_Cost_AUD_MWh": c_w,
            "Regime": reg,
            "Policy": pol,
            "Net_Mean": grp.Net_Value_AUD.mean(),
            "Net_Std": grp.Net_Value_AUD.std() if len(grp) > 1 else 0.0,
            "Cycles_Mean": grp.Full_Cycles.mean(),
            "Cycles_Std": grp.Full_Cycles.std() if len(grp) > 1 else 0.0,
            "Wear_Cost_Mean": grp.Wear_Cost_AUD.mean(),
            "IncCapEff_Mean": grp.Incremental_Capital_Efficiency_AUD_MWh.mean(),
        })
    df_wear_summary = pd.DataFrame(wear_summary_rows)
    df_wear_summary.to_csv(OUT_DIR / "v14_wear_sensitivity_summary.csv", index=False)

    # Compute Controlled LP 4-Tier Summary
    lp_summary_rows = []
    for (reg, tier), grp in df_lp.groupby(["Regime", "LP_Tier"], sort=False):
        lp_summary_rows.append({
            "Regime": reg,
            "LP_Tier": tier,
            "Net_Mean": grp.Net_Value_AUD.mean(),
            "Net_Std": grp.Net_Value_AUD.std() if len(grp) > 1 else 0.0,
            "IncVal_Mean": grp.Incremental_Value_AUD.mean(),
            "Cycles_Mean": grp.Full_Cycles.mean(),
            "IncCapEff_Mean": grp.Incremental_Capital_Efficiency_AUD_MWh.mean(),
            "Window12h_CVaR_Mean": grp.Window12h_CVaR_Tail_AUD.mean(),
            "Inc_Window12h_CVaR_Mean": grp.Incremental_Window12h_CVaR_Tail_AUD.mean(),
            "SpikeCap_Mean": grp.Spike_Capture_Pct.mean(),
        })
    df_lp_summary = pd.DataFrame(lp_summary_rows)
    df_lp_summary.to_csv(OUT_DIR / "v14_lp_4tier_summary.csv", index=False)

    # Compute Whole-Portfolio Aggregate Capital Efficiency Summary across 6 regimes
    agg_rows = []
    for pol, grp in df_raw.groupby("Policy", sort=False):
        n_seeds = max(1, len(grp.Seed.unique()))
        total_net = grp.Net_Value_AUD.sum() / n_seeds
        total_inc_val = grp.Incremental_Value_AUD.sum() / n_seeds
        total_mwh = grp.Throughput_MWh.sum() / n_seeds
        total_cycles = grp.Full_Cycles.sum() / n_seeds
        agg_eff = total_inc_val / max(0.1, total_mwh)
        agg_rows.append({
            "Policy": pol,
            "Total_6Regime_Net_AUD": total_net,
            "Total_6Regime_IncVal_AUD": total_inc_val,
            "Total_6Regime_Full_Cycles": total_cycles,
            "Total_6Regime_Throughput_MWh": total_mwh,
            "Aggregate_Inc_Capital_Efficiency_AUD_MWh": agg_eff,
        })
    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(OUT_DIR / "v14_portfolio_aggregate_summary.csv", index=False)

    print(f"\n[DONE] Milestone V14 execution complete! Results saved in {OUT_DIR}")


if __name__ == "__main__":
    run_v14_definitive_study()
