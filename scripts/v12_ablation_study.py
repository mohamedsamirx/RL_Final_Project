"""Milestone V12: Decisive Paired Ablation & Benchmark Study.

Evaluates across seeds {42, 123, 999} and holdout regimes:
1. July 2025 (Winter Negative-Price Regime, 2,016 intervals)
2. December 2025 (Summer Extreme-Spike Regime, 2,016 intervals)
3. October 2026 (18-Month Forward Calm Regime, 2,016 intervals)

Policies Compared:
1. DAB-Net V2 Full (Concave Critic x_context in R^9 + Consistent Bellman Return + Mean-CVaR Post-Training beta=0.05)
2. DAB-Net V2 No-CVaR (Concave Critic + Stage 1 only, beta=0.0)
3. DAB-Net V2 No-Critic (Static hurdle baseline without learned continuation value)
4. Chronological DAB-Net V1 (Milestone V10 pre-trained baseline)
5. Trailing-Quantile Bidding Heuristic (Approx. Wang & Udell 2026)
6. Scenario Mean-CVaR LP (Wang & Udell 2026 Exact Linear Programming Reformulation)
7. SOC-Dependent Hurdle (V10 heuristic baseline)
8. Fixed $500 Threshold Controller
9. Passive Solar Reference Baseline

Metrics Reported:
- Total Facility Net Value (AUD)
- Passive Solar Reference Revenue (AUD)
- Incremental Battery Value (AUD)
- Equivalent Full Cycles (EFC)
- Battery Throughput (MWh)
- Incremental Battery Capital Efficiency (AUD/MWh)
- Worst-Day Cash Flow (AUD)
- Daily CVaR Tail Risk (AUD)
- Spike Discharge Capture (%)
- Hard Simulator Infeasibility Count
"""
import sys
from pathlib import Path
from typing import Optional, Tuple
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
from solar_bidding.dab_net import DABNet, extract_causal_features, get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import DABNetV2
from solar_bidding.scenario_lp import build_scenario_lp_bid, build_critic_scenario_lp_bid

OUT_DIR = ROOT / "reports/v12_ablation_study"


def precompute_cache(train_frame: pd.DataFrame, device: torch.device):
    """Precompute causal features, prices, and solar arrays for fast GPU training."""
    n = len(train_frame)
    feats = np.stack([extract_causal_features(train_frame, t) for t in range(n)])
    prices = train_frame.RRP.to_numpy(dtype=np.float32)
    solar = train_frame.solar_mw.to_numpy(dtype=np.float32)

    feats_t = torch.tensor(feats, dtype=torch.float32, device=device)
    prices_t = torch.tensor(prices, dtype=torch.float32, device=device)
    solar_t = torch.tensor(solar, dtype=torch.float32, device=device)
    return feats_t, prices_t, solar_t


def train_single_seed_v2(
    seed: int,
    train_frame: pd.DataFrame,
    cached: tuple,
    battery: Battery,
    device: torch.device,
    enable_critic: bool = True,
    run_stage2: bool = True,
    beta_cvar: float = 0.05,
) -> tuple:
    """Train single seed, returning (stage1_model, stage2_model)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    feats_t, prices_t, solar_t = cached
    train_len = len(train_frame)
    seq_len = 144
    batch_size = 16
    gamma = 0.995
    epochs_s1 = 150
    epochs_s2 = 50

    model = DABNetV2(obs_dim=10, hidden_dim=128, num_bands=10).to(device)

    actor_params = [p for n, p in model.named_parameters() if not n.startswith("critic")]
    critic_params = list(model.critic.parameters())

    actor_opt = optim.AdamW(actor_params, lr=5e-4, weight_decay=1e-4)
    critic_opt = optim.AdamW(critic_params, lr=1e-3, weight_decay=1e-4)

    actor_sched = optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=epochs_s1, eta_min=5e-5)
    critic_sched = optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=epochs_s1, eta_min=1e-4)

    prices_np = prices_t.cpu().numpy()
    active_idx = np.where((prices_np > 120.0) | (prices_np < 15.0))[0]
    valid_active = active_idx[(active_idx >= seq_len) & (active_idx < train_len - seq_len - 1)]

    # Stage 1: Pre-training
    t0 = time.time()
    model.train()
    for ep in range(epochs_s1):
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
        tau = max(6.0, 25.0 * (1.0 - ep / epochs_s1) + 6.0 * (ep / epochs_s1))

        step_rewards = []
        for k in range(seq_len):
            step_times = start_indices + k
            obs_tensor = feats_t[step_times].clone()
            obs_tensor[:, 0] = energies.squeeze(-1) / battery.capacity_mwh

            p_spot = prices_t[step_times].unsqueeze(-1)
            solar_step = solar_t[step_times].unsqueeze(-1)

            if enable_critic:
                Q_c, P_c, Q_d, P_d, _, _ = model(
                    obs_tensor,
                    energies,
                    battery_power_mw=battery.power_mw,
                    battery_capacity_mwh=battery.capacity_mwh,
                    degradation_aud_mwh=battery.degradation_aud_mwh,
                )
            else:
                fixed_hurdle = torch.full((batch_size, 1), 60.0, device=device)
                Q_c, P_c, Q_d, P_d = model.forward_actor_only(
                    obs_tensor,
                    energies,
                    fixed_hurdle,
                    battery_power_mw=battery.power_mw,
                    battery_capacity_mwh=battery.capacity_mwh,
                    degradation_aud_mwh=battery.degradation_aud_mwh,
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

        if enable_critic:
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
        else:
            static_term = (gamma ** seq_len) * energies * 60.0
            actor_objective = discounted_returns + static_term
            critic_loss = torch.tensor(0.0, device=device)

        actor_loss = -torch.mean(actor_objective) / 1000.0

        actor_opt.zero_grad()
        actor_loss.backward(retain_graph=enable_critic)
        nn.utils.clip_grad_norm_(actor_params, 5.0)
        actor_opt.step()
        actor_sched.step()

        if enable_critic:
            critic_opt.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(critic_params, 5.0)
            critic_opt.step()
            critic_sched.step()

    print(f"Seed {seed} Stage 1 finished ({time.time() - t0:.1f}s)", flush=True)

    # Save copy of Stage 1 model (No-CVaR ablation)
    stage1_state = {k: v.clone() for k, v in model.state_dict().items()}
    model_s1 = DABNetV2(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    model_s1.load_state_dict(stage1_state)

    if not run_stage2:
        return model_s1, None

    # Stage 2: Mean-CVaR Post-Training
    t1 = time.time()
    alpha_quantile = 0.20
    actor_opt2 = optim.AdamW(actor_params, lr=1e-4, weight_decay=1e-4)
    actor_sched2 = optim.lr_scheduler.CosineAnnealingLR(actor_opt2, T_max=epochs_s2, eta_min=1e-5)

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

            if enable_critic:
                Q_c, P_c, Q_d, P_d, _, _ = model(
                    obs_tensor,
                    energies,
                    battery_power_mw=battery.power_mw,
                    battery_capacity_mwh=battery.capacity_mwh,
                    degradation_aud_mwh=battery.degradation_aud_mwh,
                )
            else:
                fixed_hurdle = torch.full((batch_size, 1), 60.0, device=device)
                Q_c, P_c, Q_d, P_d = model.forward_actor_only(
                    obs_tensor,
                    energies,
                    fixed_hurdle,
                    battery_power_mw=battery.power_mw,
                    battery_capacity_mwh=battery.capacity_mwh,
                    degradation_aud_mwh=battery.degradation_aud_mwh,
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
        if enable_critic:
            for p in model.critic.parameters():
                p.requires_grad = False
            V_term_frozen, _ = model.critic(terminal_context, energies)
            for p in model.critic.parameters():
                p.requires_grad = True
            total_returns = discounted_returns_s2 + (gamma ** seq_len) * V_term_frozen
        else:
            static_term = (gamma ** seq_len) * energies * 60.0
            total_returns = discounted_returns_s2 + static_term

        returns_k = total_returns / 1000.0
        losses_k = -returns_k
        q_alpha = torch.quantile(losses_k, 1.0 - alpha_quantile)
        cvar_mask = (losses_k >= q_alpha).float()
        cvar_k = torch.sum(losses_k * cvar_mask) / (torch.sum(cvar_mask) + 1e-6)

        mean_ret_k = torch.mean(returns_k)
        loss = -mean_ret_k + beta_cvar * cvar_k

        actor_opt2.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor_params, 5.0)
        actor_opt2.step()
        actor_sched2.step()

    print(f"Seed {seed} Stage 2 finished ({time.time() - t1:.1f}s)", flush=True)
    return model_s1, model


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
    cvar_tail_aud = float(np.mean(sorted(daily_cash)[:max(1, num_days // 4)])) if daily_cash else 0.0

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
        Daily_CVaR_Tail_AUD=cvar_tail_aud,
        Spike_Discharge_MWh=spike_dis,
        Spike_Capture_Pct=spike_capture_pct,
        Infeasibility_Count=infeasibility_count,
    )


# -------------------------------------------------------------
# Baseline Bid Generators
# -------------------------------------------------------------
def build_fixed_threshold_bid(energy: float, battery: Battery, sell_price: float, buy_price: float, market_cap_aud: float) -> BDUBid:
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)
    c_bands = [BDUBand(1, avail_c, buy_price)] if avail_c > 1e-5 else []
    d_bands = [BDUBand(1, avail_d, sell_price)] if avail_d > 1e-5 else []
    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def build_soc_hurdle_bid(energy: float, battery: Battery, buy_price: float, market_cap_aud: float) -> BDUBid:
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)
    soc = max(0.0, min(1.0, energy / battery.capacity_mwh))
    sell_price = 300.0 + 1700.0 * (1.0 - soc) ** 2
    c_bands = [BDUBand(1, avail_c, buy_price)] if avail_c > 1e-5 else []
    d_bands = [BDUBand(1, avail_d, sell_price)] if avail_d > 1e-5 else []
    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def build_trailing_quantile_bid(frame: pd.DataFrame, t: int, energy: float, battery: Battery, market_cap_aud: float) -> BDUBid:
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)
    hist_len = min(t, 288)
    if hist_len > 12:
        trailing = frame.RRP.iloc[t - hist_len : t].to_numpy()
        q10, q25, q75, q90, q99 = np.percentile(trailing, [10, 25, 75, 90, 99])
    else:
        q10, q25, q75, q90, q99 = -50.0, 20.0, 150.0, 500.0, 2000.0

    p_c1 = min(0.0, float(q10))
    p_c2 = min(35.0, max(p_c1 + 1.0, float(q25)))
    p_d1 = max(p_c2 + 10.0, max(120.0, float(q75)))
    p_d2 = max(p_d1 + 10.0, max(500.0, float(q90)))
    p_d3 = max(p_d2 + 50.0, min(market_cap_aud, max(2000.0, float(q99))))

    c_bands = [BDUBand(1, 0.5 * avail_c, p_c1), BDUBand(2, 0.5 * avail_c, p_c2)] if avail_c > 1e-5 else []
    d_bands = [BDUBand(1, 0.3 * avail_d, p_d1), BDUBand(2, 0.4 * avail_d, p_d2), BDUBand(3, 0.3 * avail_d, p_d3)] if avail_d > 1e-5 else []

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def build_passive_solar_bid(energy: float, battery: Battery, market_cap_aud: float) -> BDUBid:
    return BDUBid(consumption_bands=[], generation_bands=[])


def run_v12_study():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Milestone V12 Decisive Ablation Study on {device}...")

    battery = Battery(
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

    holdouts = [
        ("July 2025 (Winter Negative)", ROOT / "data/expanded/reserve_validation_2025_07/market.csv", 6048),
        ("December 2025 (Extreme Spikes)", ROOT / "data/expanded/december_stress/market.csv", 8064),
        ("October 2026 (Calm Normal)", ROOT / "reports/mechanism_replication/calendar_01/market.csv", 6048),
    ]

    seeds = [42, 123, 999]
    all_rows = []

    # -------------------------------------------------------------
    # 1. Train and Evaluate V2 Full & V2 No-CVaR & V2 No-Critic
    # -------------------------------------------------------------
    for s in seeds:
        print(f"\n=======================================================", flush=True)
        print(f"TRAINING SEED {s}: V2 FULL & V2 NO-CVAR", flush=True)
        print(f"=======================================================", flush=True)
        m_s1, m_full = train_single_seed_v2(s, train_frame, cached, battery, device, enable_critic=True, run_stage2=True)
        torch.save(m_full.state_dict(), OUT_DIR / f"dab_net_v2_full_seed_{s}.pt")
        torch.save(m_s1.state_dict(), OUT_DIR / f"dab_net_v2_nocvar_seed_{s}.pt")

        print(f"\nTRAINING SEED {s}: V2 NO-CRITIC", flush=True)
        m_nocritic, _ = train_single_seed_v2(s, train_frame, cached, battery, device, enable_critic=False, run_stage2=False)
        torch.save(m_nocritic.state_dict(), OUT_DIR / f"dab_net_v2_nocritic_seed_{s}.pt")

        # Load Chronological V1 for seed
        v1_path = ROOT / f"reports/v10_falsification/dab_net_chronological_seed_{s}.pt"
        m_v1 = None
        if v1_path.exists():
            m_v1 = DABNet(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
            m_v1.load_state_dict(torch.load(v1_path, map_location=device))
            m_v1.eval()

        # Evaluate all neural models for this seed
        for reg_name, path, start_idx in holdouts:
            frame = pd.read_csv(path)
            frame.timestamp = pd.to_datetime(frame.timestamp)

            def make_v2_fn(net):
                def fn(f, t, e, b, cap):
                    feat = extract_causal_features(f, t)
                    feat[0] = e / b.capacity_mwh
                    return net.export_bdu_bid(feat, e, b, market_cap_aud=cap, device=device)
                return fn

            def make_v2_nocritic_fn(net):
                def fn(f, t, e, b, cap):
                    feat = extract_causal_features(f, t)
                    feat[0] = e / b.capacity_mwh
                    return net.export_bdu_bid(feat, e, b, market_cap_aud=cap, lambda_override=60.0, device=device)
                return fn

            def make_v1_fn(net):
                def fn(f, t, e, b, cap):
                    feat = extract_causal_features(f, t)
                    feat[0] = e / b.capacity_mwh
                    return net.export_bdu_bid(feat, e, b, market_cap_aud=cap, device=device)
                return fn

            # V2 Full
            res_full = evaluate_policy_generic("DAB-Net V2 Full", make_v2_fn(m_full), frame, start_idx, 2016, battery, reg_name, seed=s)
            all_rows.append(res_full)

            # V2 No-CVaR
            res_nocvar = evaluate_policy_generic("DAB-Net V2 (No CVaR)", make_v2_fn(m_s1), frame, start_idx, 2016, battery, reg_name, seed=s)
            all_rows.append(res_nocvar)

            # V2 No-Critic
            res_nocritic = evaluate_policy_generic("DAB-Net V2 (No Critic)", make_v2_nocritic_fn(m_nocritic), frame, start_idx, 2016, battery, reg_name, seed=s)
            all_rows.append(res_nocritic)

            # Chronological V1
            if m_v1 is not None:
                res_v1 = evaluate_policy_generic("Chronological DAB-Net V1", make_v1_fn(m_v1), frame, start_idx, 2016, battery, reg_name, seed=s)
                all_rows.append(res_v1)

            # Scenario Mean-CVaR LP + Concave Critic (Hybrid OR + RL)
            res_critic_lp = evaluate_policy_generic(
                "Scenario Mean-CVaR LP + Concave Critic",
                lambda f, t, e, b, cap: build_critic_scenario_lp_bid(f, t, e, b, cap, m_full.critic, device),
                frame,
                start_idx,
                2016,
                battery,
                reg_name,
                seed=s,
            )
            all_rows.append(res_critic_lp)

            print(
                f"Seed {s:3d} | {reg_name:30s} | "
                f"V2 Full: AUD {res_full['Net_Value_AUD']:10,.2f} (Inc: {res_full['Incremental_Value_AUD']:8,.2f}, CapEff: {res_full['Incremental_Capital_Efficiency_AUD_MWh']:5.1f}) | "
                f"No-CVaR: {res_nocvar['Net_Value_AUD']:10,.2f} | "
                f"No-Critic: {res_nocritic['Net_Value_AUD']:10,.2f} | "
                f"Critic-LP: {res_critic_lp['Net_Value_AUD']:10,.2f}",
                flush=True,
            )

    # -------------------------------------------------------------
    # 2. Evaluate Non-Neural Optimization and Heuristic Baselines
    # -------------------------------------------------------------
    print(f"\n=======================================================", flush=True)
    print(f"EVALUATING DETERMINISTIC OPTIMIZATION & HEURISTIC BASELINES", flush=True)
    print(f"=======================================================", flush=True)

    static_baselines = [
        ("Trailing-Quantile Heuristic (Approx. Wang & Udell 2026)", lambda f, t, e, b, cap: build_trailing_quantile_bid(f, t, e, b, cap)),
        ("Scenario Mean-CVaR LP (Wang & Udell 2026)", lambda f, t, e, b, cap: build_scenario_lp_bid(f, t, e, b, cap)),
        ("SOC-Dependent Hurdle", lambda f, t, e, b, cap: build_soc_hurdle_bid(e, b, 30.0, cap)),
        ("Fixed $500 Sell Threshold", lambda f, t, e, b, cap: build_fixed_threshold_bid(e, b, 500.0, 30.0, cap)),
        ("Passive Solar Reference", lambda f, t, e, b, cap: build_passive_solar_bid(e, b, cap)),
    ]

    for reg_name, path, start_idx in holdouts:
        frame = pd.read_csv(path)
        frame.timestamp = pd.to_datetime(frame.timestamp)
        for pol_name, pol_fn in static_baselines:
            res = evaluate_policy_generic(pol_name, pol_fn, frame, start_idx, 2016, battery, reg_name, seed=0)
            all_rows.append(res)
            print(
                f"Base    | {reg_name:30s} | {pol_name:52s} | "
                f"Net: AUD {res['Net_Value_AUD']:10,.2f} | "
                f"Inc: AUD {res['Incremental_Value_AUD']:9,.2f} | "
                f"Cycles: {res['Full_Cycles']:4.2f} | "
                f"CapEff: AUD {res['Incremental_Capital_Efficiency_AUD_MWh']:5.1f}/MWh | "
                f"SpikeCap: {res['Spike_Capture_Pct']:4.1f}%",
                flush=True,
            )

    # -------------------------------------------------------------
    # 3. Export Raw Results and Compute Summary Table
    # -------------------------------------------------------------
    df_raw = pd.DataFrame(all_rows)
    raw_csv = OUT_DIR / "v12_ablation_raw.csv"
    df_raw.to_csv(raw_csv, index=False)
    print(f"\nRaw ablation results saved to {raw_csv}", flush=True)

    agg = df_raw.groupby(["Regime", "Policy"]).agg(
        Net_Mean=("Net_Value_AUD", "mean"),
        Net_Std=("Net_Value_AUD", "std"),
        IncVal_Mean=("Incremental_Value_AUD", "mean"),
        IncVal_Std=("Incremental_Value_AUD", "std"),
        Cycles_Mean=("Full_Cycles", "mean"),
        Cycles_Std=("Full_Cycles", "std"),
        IncCapEff_Mean=("Incremental_Capital_Efficiency_AUD_MWh", "mean"),
        IncCapEff_Std=("Incremental_Capital_Efficiency_AUD_MWh", "std"),
        WorstDay_Mean=("Worst_Day_Cash_AUD", "mean"),
        CVaR_Tail_Mean=("Daily_CVaR_Tail_AUD", "mean"),
        SpikeCap_Mean=("Spike_Capture_Pct", "mean"),
        SpikeCap_Std=("Spike_Capture_Pct", "std"),
        Total_Infeas=("Infeasibility_Count", "sum"),
    ).reset_index()

    summary_csv = OUT_DIR / "v12_ablation_summary.csv"
    agg.to_csv(summary_csv, index=False)

    print("\n==========================================================================================", flush=True)
    print("MILESTONE V12 DECISIVE ABLATION BENCHMARK SUMMARY", flush=True)
    print("==========================================================================================", flush=True)
    for _, row in agg.iterrows():
        std_str = f" +/- {row['Net_Std']:6.1f}" if pd.notnull(row['Net_Std']) and row['Net_Std'] > 0 else "          "
        print(
            f"{row['Regime']:28s} | {row['Policy']:45s} | "
            f"Net: AUD {row['Net_Mean']:10,.2f}{std_str} | "
            f"Inc: AUD {row['IncVal_Mean']:9,.2f} | "
            f"Cycles: {row['Cycles_Mean']:4.2f} | "
            f"CapEff: AUD {row['IncCapEff_Mean']:5.1f}/MWh | "
            f"SpikeCap: {row['SpikeCap_Mean']:4.1f}%"
        )
    print(f"\nSummary table saved to {summary_csv}")


if __name__ == "__main__":
    run_v12_study()
