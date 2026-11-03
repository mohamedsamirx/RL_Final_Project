"""DAB-Net V2: Two-Stage Differentiable Pre-Training + RL Post-Training.

Pipeline:
1. Stage 1 (Differentiable Actor-Critic Warm-Start):
   - Trains ConcaveValueCritic V_phi(x, E) to learn storage continuation value.
   - Trains DABNetV2 Actor pi_theta(x, E) via BPTT with terminal reward gamma^H V_phi(x_{t+H}, E_{t+H}).
2. Stage 2 (RL Post-Training with Mean-CVaR Tail Optimization):
   - Fine-tunes Actor parameters under multi-scenario rollouts.
   - Optimizes risk-averse objective: E[R] - beta * CVaR_alpha(-R) to enhance spike capture.
3. Out-of-Sample Certified Benchmark across all 3 NEM regimes.
"""
import sys
from pathlib import Path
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
from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.dab_net import extract_causal_features, get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import DABNetV2, ConcaveValueCritic

OUT_DIR = ROOT / "reports/dab_net_v2_benchmark"


def precompute_cache(train_frame: pd.DataFrame, device: torch.device):
    """Precompute causal features, prices, and solar arrays for fast GPU training."""
    print("Precomputing causal feature matrix for fast GPU training...", flush=True)
    t0 = time.time()
    n = len(train_frame)
    feats = np.stack([extract_causal_features(train_frame, t) for t in range(n)])
    prices = train_frame.RRP.to_numpy(dtype=np.float32)
    solar = train_frame.solar_mw.to_numpy(dtype=np.float32)

    feats_t = torch.tensor(feats, dtype=torch.float32, device=device)
    prices_t = torch.tensor(prices, dtype=torch.float32, device=device)
    solar_t = torch.tensor(solar, dtype=torch.float32, device=device)
    print(f"Precomputed {n} intervals in {time.time() - t0:.2f}s.", flush=True)
    return feats_t, prices_t, solar_t


def train_stage1_warmstart(
    model: DABNetV2,
    train_frame: pd.DataFrame,
    cached: tuple,
    battery: Battery,
    epochs: int = 150,
    gamma: float = 0.995,
    device: torch.device = torch.device("cpu"),
):
    """Stage 1: Decoupled Actor-Critic Warm-Start (Zero Value Inflation)."""
    print("\n=======================================================", flush=True)
    print("STAGE 1: Decoupled Differentiable Actor-Critic Pre-Training", flush=True)
    print("=======================================================", flush=True)
    t0 = time.time()

    feats_t, prices_t, solar_t = cached
    train_len = len(train_frame)
    seq_len = 144  # 12-hour rollouts
    batch_size = 16

    actor_params = [p for n, p in model.named_parameters() if not n.startswith("critic")]
    critic_params = list(model.critic.parameters())

    actor_opt = optim.AdamW(actor_params, lr=5e-4, weight_decay=1e-4)
    critic_opt = optim.AdamW(critic_params, lr=1e-3, weight_decay=1e-4)

    actor_sched = optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=epochs, eta_min=5e-5)
    critic_sched = optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=epochs, eta_min=1e-4)

    # Active indices for stratified scenario sampling
    prices_np = prices_t.cpu().numpy()
    active_idx = np.where((prices_np > 120.0) | (prices_np < 15.0))[0]
    valid_active = active_idx[(active_idx >= seq_len) & (active_idx < train_len - seq_len - 1)]

    model.train()
    for ep in range(epochs):
        # 50% stratified volatile windows, 50% uniform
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

        # Temperature schedule: 25.0 -> 6.0
        tau = max(6.0, 25.0 * (1.0 - ep / epochs) + 6.0 * (ep / epochs))

        step_rewards = []

        for k in range(seq_len):
            step_times = start_indices + k
            obs_tensor = feats_t[step_times].clone()
            obs_tensor[:, 0] = energies.squeeze(-1) / battery.capacity_mwh

            p_spot = prices_t[step_times].unsqueeze(-1)
            solar_step = solar_t[step_times].unsqueeze(-1)

            # Forward pass through Actor + Critic
            Q_c, P_c, Q_d, P_d, _, _ = model(
                obs_tensor,
                energies,
                battery_power_mw=battery.power_mw,
                battery_capacity_mwh=battery.capacity_mwh,
                degradation_aud_mwh=battery.degradation_aud_mwh,
            )

            # Differentiable clearing
            c_clr, d_clr = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=tau)
            c_clr = c_clr.unsqueeze(-1)
            d_clr = d_clr.unsqueeze(-1)

            # Energy update
            next_energies = energies + battery.eta_charge * c_clr * DT - (d_clr * DT) / battery.eta_discharge
            next_energies = torch.clamp(next_energies, 0.0, battery.capacity_mwh)

            # Physical connection & recourse curtailment
            uncapped_exp = solar_step + d_clr - c_clr
            curtailed_mw = torch.clamp(uncapped_exp - battery.connection_mw, min=0.0)
            base_exp = uncapped_exp - curtailed_mw

            # Standalone solar export baseline without storage
            solar_alone_exp = torch.clamp(solar_step, max=battery.connection_mw)
            solar_alone_cash = p_spot * solar_alone_exp * DT

            # Incremental Battery Arbitrage & Spillage Absorption Cash Flow
            hybrid_cash = p_spot * base_exp * DT
            wear = battery.degradation_aud_mwh * (c_clr + d_clr) * DT
            r_t = hybrid_cash - solar_alone_cash - wear

            step_rewards.append(r_t)
            energies = next_energies

        # 1. Critic Target Evaluation (TD Learning with detached bootstrap)
        terminal_obs = feats_t[start_indices + seq_len].clone()
        terminal_obs[:, 0] = energies.squeeze(-1) / battery.capacity_mwh
        with torch.no_grad():
            V_terminal, _ = model.critic(terminal_obs, energies)

        # Discounted trajectory returns
        discounted_returns = torch.zeros(batch_size, 1, device=device)
        for k in reversed(range(seq_len)):
            discounted_returns = step_rewards[k] + gamma * discounted_returns
        critic_target = discounted_returns + (gamma ** seq_len) * V_terminal

        # Critic loss at t=0 (scaled to kAUD)
        init_obs = feats_t[start_indices].clone()
        init_obs[:, 0] = init_energies.squeeze(-1) / battery.capacity_mwh
        V_init, _ = model.critic(init_obs, init_energies)
        critic_loss = F.smooth_l1_loss(V_init / 1000.0, critic_target.detach() / 1000.0)

        # 2. Actor Objective: Maximize trajectory cash flow + marginal storage value
        # Using detached lambda_terminal so critic weights are NEVER inflated by actor gradients!
        with torch.no_grad():
            _, lambda_terminal = model.critic(terminal_obs, energies)
        storage_val_term = torch.sum(energies * lambda_terminal.detach(), dim=-1, keepdim=True)
        actor_objective = torch.sum(torch.cat(step_rewards, dim=-1), dim=-1, keepdim=True) + storage_val_term
        actor_loss = -torch.mean(actor_objective) / 1000.0

        # Step Actor Optimizer
        actor_opt.zero_grad()
        actor_loss.backward(retain_graph=True)
        nn.utils.clip_grad_norm_(actor_params, 5.0)
        actor_opt.step()
        actor_sched.step()

        # Step Critic Optimizer
        critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic_params, 5.0)
        critic_opt.step()
        critic_sched.step()

        if (ep + 1) % 25 == 0 or ep == 0:
            print(
                f"  Epoch {ep+1:3d}/{epochs:3d} | "
                f"Actor Obj: AUD {torch.mean(actor_objective).item():8.2f} | "
                f"Critic Loss: {critic_loss.item():8.4f} | "
                f"V_init Mean: AUD {torch.mean(V_init).item():6.1f} | "
                f"Tau: {tau:4.1f}",
                flush=True,
            )

    print(f"Stage 1 Warm-Start completed in {time.time() - t0:.1f}s", flush=True)


def train_stage2_rl_post_training(
    model: DABNetV2,
    train_frame: pd.DataFrame,
    cached: tuple,
    battery: Battery,
    epochs: int = 50,
    beta_cvar: float = 0.05,
    alpha_quantile: float = 0.20,
    device: torch.device = torch.device("cpu"),
):
    """Stage 2: RL Post-Training with Risk-Aware Mean-CVaR Tail Optimization."""
    print("\n=======================================================", flush=True)
    print("STAGE 2: RL Post-Training (Mean-CVaR Tail Optimization)", flush=True)
    print("=======================================================", flush=True)
    t0 = time.time()

    feats_t, prices_t, solar_t = cached
    train_len = len(train_frame)
    seq_len = 144
    batch_size = 32

    actor_params = [p for n, p in model.named_parameters() if not n.startswith("critic")]
    actor_opt = optim.AdamW(actor_params, lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=epochs, eta_min=1e-5)

    prices_np = prices_t.cpu().numpy()
    active_idx = np.where((prices_np > 120.0) | (prices_np < 15.0))[0]
    valid_active = active_idx[(active_idx >= seq_len) & (active_idx < train_len - seq_len - 1)]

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

        trajectory_cash = torch.zeros(batch_size, 1, device=device)

        # Temperature schedule in post-training: 6.0 -> 3.0
        tau = max(3.0, 6.0 * (1.0 - ep / epochs) + 3.0 * (ep / epochs))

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
            )

            c_clr, d_clr = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=tau)
            c_clr = c_clr.unsqueeze(-1)
            d_clr = d_clr.unsqueeze(-1)

            next_energies = energies + battery.eta_charge * c_clr * DT - (d_clr * DT) / battery.eta_discharge
            next_energies = torch.clamp(next_energies, 0.0, battery.capacity_mwh)

            uncapped_exp = solar_step + d_clr - c_clr
            curtailed_mw = torch.clamp(uncapped_exp - battery.connection_mw, min=0.0)
            base_exp = uncapped_exp - curtailed_mw

            # Standalone solar export baseline without storage
            solar_alone_exp = torch.clamp(solar_step, max=battery.connection_mw)
            solar_alone_cash = p_spot * solar_alone_exp * DT

            # Incremental Battery Arbitrage & Spillage Absorption Cash Flow
            hybrid_cash = p_spot * base_exp * DT
            wear = battery.degradation_aud_mwh * (c_clr + d_clr) * DT
            r_t = hybrid_cash - solar_alone_cash - wear

            trajectory_cash = trajectory_cash + r_t
            energies = next_energies

        terminal_obs = feats_t[start_indices + seq_len].clone()
        terminal_obs[:, 0] = energies.squeeze(-1) / battery.capacity_mwh
        with torch.no_grad():
            _, lambda_term = model.critic(terminal_obs, energies)
        storage_val_term = torch.sum(energies * lambda_term.detach(), dim=-1, keepdim=True)
        total_returns = trajectory_cash + storage_val_term  # [B, 1]

        # Mean-CVaR Objective (normalized to kAUD)
        returns_k = total_returns / 1000.0
        losses_k = -returns_k
        q_alpha = torch.quantile(losses_k, 1.0 - alpha_quantile)
        cvar_mask = (losses_k >= q_alpha).float()
        cvar_k = torch.sum(losses_k * cvar_mask) / (torch.sum(cvar_mask) + 1e-6)

        # Composite Loss: -Mean(Return) + beta * CVaR(Loss)
        mean_ret_k = torch.mean(returns_k)
        loss = -mean_ret_k + beta_cvar * cvar_k

        actor_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor_params, 5.0)
        actor_opt.step()
        scheduler.step()

        if (ep + 1) % 10 == 0 or ep == 0:
            print(
                f"  Post-Train Epoch {ep+1:2d}/{epochs:2d} | "
                f"Mean Ret: AUD {mean_ret_k.item() * 1000.0:8.2f} | "
                f"CVaR Loss: AUD {cvar_k.item() * 1000.0:8.2f} | "
                f"Total Loss: {loss.item():8.4f}",
                flush=True,
            )

    print(f"Stage 2 RL Post-Training completed in {time.time() - t0:.1f}s", flush=True)


def evaluate_dab_net_v2_on_holdout(
    model: DABNetV2,
    frame: pd.DataFrame,
    start_idx: int,
    test_len: int,
    battery: Battery,
    regime_name: str,
    device: torch.device,
    model_label: str = "DAB-Net V2",
) -> dict:
    """Certified evaluation of DAB-Net V2 under exact non-clipped physical simulation."""
    terminal = float(frame.RRP.iloc[:4032].median())
    rng = np.random.default_rng(1701)
    activation = (rng.uniform(size=test_len) < 0.010416666666666666).astype(float)

    energy = battery.initial_mwh
    rows = []
    infeasibility_count = 0

    model.eval()
    for i in range(test_len):
        t = start_idx + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        cap = get_market_cap_for_timestamp(ts)

        feat = extract_causal_features(frame, t)
        feat[0] = energy / battery.capacity_mwh

        bid = model.export_bdu_bid(feat, energy, battery, market_cap_aud=cap, device=device)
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
        Model=model_label,
        Net_Value_AUD=net_val,
        Cash_AUD=cash,
        Inventory_Mark_AUD=mark,
        Full_Cycles=efc,
        Wear_Cost_AUD=wear,
        Throughput_MWh=throughput_mwh,
        Capital_Efficiency_AUD_MWh=net_val / max(0.1, throughput_mwh),
        Spike_Discharge_MWh=spike_dis,
        Spike_Capture_Pct=spike_capture_pct,
        Infeasibility_Count=infeasibility_count,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running DAB-Net V2 Two-Stage Pipeline on {device}...")

    battery = Battery(
        power_mw=10.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=1.0,
        connection_mw=15.0,
    )

    # 1. Historical Training Set (Jan 2025 + Apr 2025)
    df_jan = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_01/market.csv")
    df_apr = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_04/market.csv")
    train_frame = pd.concat([df_jan, df_apr], ignore_index=True)
    train_frame.timestamp = pd.to_datetime(train_frame.timestamp)
    cached = precompute_cache(train_frame, device)

    # 2. Instantiate DAB-Net V2
    model = DABNetV2(obs_dim=10, hidden_dim=128, num_bands=10).to(device)

    # 3. Stage 1: Differentiable Warm-Start
    train_stage1_warmstart(model, train_frame, cached, battery, epochs=150, device=device)
    torch.save(model.state_dict(), OUT_DIR / "dab_net_v2_warmstart.pt")

    holdouts = [
        ("July 2025 (Winter Negative)", ROOT / "data/expanded/reserve_validation_2025_07/market.csv", 6048),
        ("December 2025 (Extreme Spikes)", ROOT / "data/expanded/december_stress/market.csv", 8064),
        ("October 2026 (Calm Normal)", ROOT / "reports/mechanism_replication/calendar_01/market.csv", 6048),
    ]

    print("\n=======================================================", flush=True)
    print("STAGE 1 INTERMEDIATE EVALUATION (WARM-START)", flush=True)
    print("=======================================================", flush=True)
    results = []
    for reg_name, path, start_idx in holdouts:
        frame = pd.read_csv(path)
        frame.timestamp = pd.to_datetime(frame.timestamp)
        res = evaluate_dab_net_v2_on_holdout(
            model, frame, start_idx, 2016, battery, reg_name, device, model_label="DAB-Net V2 (Stage 1 Warm-Start)"
        )
        results.append(res)
        print(
            f"{reg_name:32s} | Net: AUD {res['Net_Value_AUD']:10,.2f} | "
            f"Cycles: {res['Full_Cycles']:4.2f} | "
            f"CapEff: AUD {res['Capital_Efficiency_AUD_MWh']:6.1f}/MWh | "
            f"SpikeCap: {res['Spike_Capture_Pct']:4.1f}% | "
            f"Infeas: {res['Infeasibility_Count']}"
        )

    # 4. Stage 2: RL Post-Training (Mean-CVaR)
    train_stage2_rl_post_training(model, train_frame, cached, battery, epochs=50, device=device)
    torch.save(model.state_dict(), OUT_DIR / "dab_net_v2_post_trained.pt")

    print("\n=======================================================", flush=True)
    print("STAGE 2 FINAL EVALUATION (RL POST-TRAINED MEAN-CVAR)", flush=True)
    print("=======================================================", flush=True)
    for reg_name, path, start_idx in holdouts:
        frame = pd.read_csv(path)
        frame.timestamp = pd.to_datetime(frame.timestamp)
        res = evaluate_dab_net_v2_on_holdout(
            model, frame, start_idx, 2016, battery, reg_name, device, model_label="DAB-Net V2 (Stage 2 RL Post-Trained)"
        )
        results.append(res)
        print(
            f"{reg_name:32s} | Net: AUD {res['Net_Value_AUD']:10,.2f} | "
            f"Cycles: {res['Full_Cycles']:4.2f} | "
            f"CapEff: AUD {res['Capital_Efficiency_AUD_MWh']:6.1f}/MWh | "
            f"SpikeCap: {res['Spike_Capture_Pct']:4.1f}% | "
            f"Infeas: {res['Infeasibility_Count']}"
        )

    df_res = pd.DataFrame(results)
    out_csv = OUT_DIR / "dab_net_v2_evaluation_table.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nAll DAB-Net V2 benchmark results saved to {out_csv}")


if __name__ == "__main__":
    main()
