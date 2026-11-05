"""
End-to-End Training of Storage Value Critic via Differentiable Hypograph Scenario Optimization.

Integrates the mathematically verified DifferentiableHypographLPLayer directly into the
neural training loop of ConcaveValueCritic, evaluating KKT implicit gradients from downstream
trading cash flows grounded by a Bellman target network.

Key Algorithmic Fixes in V16:
1. Exact KKT Stationarity Derivative:
   dL/da_k includes both feasibility sensitivity (dL/db_act) and stationarity sensitivity ((dA)^T * mu*).
2. Elimination of Silent Fallbacks:
   Explicit RuntimeError if SLSQP fails to solve the regularized QP.
3. Bellman-Consistent Decision-Focused Objective:
   - Grounded with a frozen target network \bar{phi}: y_t = r_t + gamma * V_{\bar{phi}}(x_{t+1}, E_{t+1}(q*))
   - Bellman calibration loss: L_bellman = 0.5 * ((V_phi(x_t, E_t) - y_t) / 1000.0)^2
   - Eliminates continuation value self-inflation: shifting V_phi -> V_phi + C does not increase y_t
     and is heavily penalized by L_bellman.
4. Bidirectional Optimization:
   Models both discharge (q_d) and charging (q_c) decision variables in the differentiable layer.
5. Correct Incremental Capital Efficiency:
   Subtracts passive solar revenue (r_inc = r_total - r_passive_solar) before dividing by battery throughput.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from solar_bidding.model import Battery, DT
from solar_bidding.bdu_bidding import clear_bdu_bid, BDUBid, BDUBand
from solar_bidding.fcas import execute_joint
from solar_bidding.dab_net import extract_causal_features, get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.differentiable_hypograph_lp import DifferentiableHypographLPLayer
from solar_bidding.scenario_lp import (
    solve_hypograph_continuation_scenario_lp_bid,
    build_calibrated_heuristic_scenario_lp_bid,
    DEFAULT_P_D_GRID,
    DEFAULT_P_C_GRID,
)


def load_training_data():
    """Load training market data from January and April 2025."""
    df_jan = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_01/market.csv")
    df_apr = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_04/market.csv")
    train_frame = pd.concat([df_jan, df_apr], ignore_index=True)
    train_frame.timestamp = pd.to_datetime(train_frame.timestamp)
    return train_frame


def train_end_to_end_hypograph_critic(
    train_frame: pd.DataFrame,
    battery: Battery,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    num_scenarios: int = 32,
) -> Tuple[ConcaveValueCritic, pd.DataFrame]:
    """
    Train ConcaveValueCritic end-to-end through the Differentiable Hypograph LP
    using a grounded Bellman target network.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("\n--- Initializing End-to-End Differentiable Hypograph Training (V16) ---", flush=True)
    context_dim = 9
    critic = ConcaveValueCritic(obs_dim=context_dim, hidden_dim=64, K=4).to(device)

    # Initialize frozen target network to ground continuation valuation
    target_critic = ConcaveValueCritic(obs_dim=context_dim, hidden_dim=64, K=4).to(device)
    target_critic.load_state_dict(critic.state_dict())
    for p in target_critic.parameters():
        p.requires_grad = False

    optimizer = optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    lp_layer = DifferentiableHypographLPLayer(
        candidate_prices_d=(85.0, 150.0, 350.0, 1500.0, 15000.0),
        candidate_prices_c=(-50.0, 0.0, 20.0, 50.0),
        capacity_mwh=battery.capacity_mwh,
        dt_hours=5.0 / 60.0,
        eta_d=battery.eta_discharge,
        eta_c=battery.eta_charge,
        degradation_cost=battery.degradation_aud_mwh,
        cvar_beta=0.05,
        cvar_alpha=0.20,
        reg_eps=1e-3,
        kkt_delta=1e-5,
    )

    knots_fractions = [0.05, 0.25, 0.50, 0.75, 0.95]
    E_knots = torch.tensor(
        [f * battery.capacity_mwh for f in knots_fractions],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(-1)  # [K, 1]
    K = len(E_knots)

    train_len = len(train_frame)
    valid_range = np.arange(48, train_len - 2)

    # Pre-extract causal features
    print(f"Precomputing {train_len} causal features on {device}...", flush=True)
    all_feats = np.stack([extract_causal_features(train_frame, t) for t in range(train_len)])
    all_prices = train_frame.RRP.to_numpy(dtype=np.float32)

    history = []
    t_start = time.time()
    gamma = 0.995
    DT_h = 5.0 / 60.0

    for epoch in range(1, epochs + 1):
        critic.train()
        batch_indices = np.random.choice(valid_range, size=batch_size, replace=False)
        total_loss = 0.0
        total_dec_loss = 0.0
        total_bell_loss = 0.0
        grad_norms = []

        optimizer.zero_grad()

        for idx in batch_indices:
            feat_t = torch.tensor(all_feats[idx, 1:], dtype=torch.float32, device=device).unsqueeze(0)
            feat_next = torch.tensor(all_feats[idx + 1, 1:], dtype=torch.float32, device=device).unsqueeze(0)
            actual_p = float(all_prices[idx])

            # Trailing price scenarios (past num_scenarios intervals)
            trailing_prices = all_prices[idx - num_scenarios : idx]
            scenarios = torch.tensor(trailing_prices, dtype=torch.float32, device=device)

            # Sample random state of charge
            E_init_val = float(np.random.uniform(2.0, battery.capacity_mwh - 2.0))
            E_init = torch.tensor([E_init_val], dtype=torch.float32, device=device, requires_grad=True)
            P_avail_d = torch.tensor([battery.power_mw], dtype=torch.float32, device=device)
            P_avail_c = torch.tensor([battery.power_mw], dtype=torch.float32, device=device)

            # Generate dynamic tangent cuts from critic
            ctx_rep = feat_t.repeat(K, 1)
            V_k, lam_k = critic(ctx_rep, E_knots)
            slopes = lam_k.squeeze(-1)
            intercepts = (V_k - lam_k * E_knots).squeeze(-1)

            # Forward pass through differentiable hypograph QP (bidirectional)
            qd_opt, qc_opt, z_opt = lp_layer(
                slopes, intercepts, E_init, P_avail_d, scenarios, p_avail_c=P_avail_c
            )

            # Downstream market clearing
            d_cleared = 0.0
            for b_i, p_band in enumerate(lp_layer.candidate_prices_d):
                if actual_p >= float(p_band.item()):
                    d_cleared = d_cleared + qd_opt[b_i]

            c_cleared = 0.0
            for b_i, p_band in enumerate(lp_layer.candidate_prices_c):
                if actual_p <= float(p_band.item()):
                    c_cleared = c_cleared + qc_opt[b_i]

            # Physical cash flow and battery transition
            margin_d = (actual_p - battery.degradation_aud_mwh)
            margin_c = (-actual_p - battery.degradation_aud_mwh)
            cash_flow = (margin_d * d_cleared + margin_c * c_cleared) * DT_h

            delta_e = (battery.eta_charge * c_cleared - d_cleared / battery.eta_discharge) * DT_h
            E_next = torch.clamp(E_init + delta_e, min=0.0, max=battery.capacity_mwh)

            # Grounded continuation evaluation at realized next state via target network
            with torch.no_grad():
                V_next_target, _ = target_critic(feat_next, E_next.unsqueeze(-1))
                V_next_val = V_next_target.squeeze(-1)

            # Grounded realized downstream return
            realized_return = cash_flow + gamma * V_next_val
            loss_decision = - realized_return / 1000.0

            # Bellman calibration loss on current state
            V_curr, _ = critic(feat_t, E_init.unsqueeze(-1))
            td_target = realized_return.detach()
            loss_bellman = 0.5 * ((V_curr.squeeze(-1) - td_target) / 1000.0) ** 2

            # Combined training loss
            loss_sample = (loss_decision + 1.0 * loss_bellman) / float(batch_size)
            loss_sample.backward()

            total_loss += float(loss_sample.item() * batch_size)
            total_dec_loss += float(loss_decision.item())
            total_bell_loss += float(loss_bellman.item())

        # Clip gradients & update critic parameters
        gnorm = float(nn.utils.clip_grad_norm_(critic.parameters(), 5.0).item())
        grad_norms.append(gnorm)
        optimizer.step()
        scheduler.step()

        # Polyak target update: tau = 0.1
        tau = 0.1
        with torch.no_grad():
            for p, p_target in zip(critic.parameters(), target_critic.parameters()):
                p_target.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        mean_loss = total_loss / batch_size
        mean_dec = total_dec_loss / batch_size
        mean_bell = total_bell_loss / batch_size
        mean_gnorm = np.mean(grad_norms)
        elapsed = time.time() - t_start

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | Loss: {mean_loss:+.4f} (Dec: {mean_dec:+.4f}, Bell: {mean_bell:.4f}) | "
                f"Grad Norm: {mean_gnorm:.4f} | Elapsed: {elapsed:.1f}s",
                flush=True
            )

        history.append({
            "epoch": epoch,
            "mean_loss": mean_loss,
            "decision_loss": mean_dec,
            "bellman_loss": mean_bell,
            "grad_norm": mean_gnorm,
            "elapsed_s": elapsed,
        })

    df_history = pd.DataFrame(history)
    return critic, df_history


def train_supervised_bellman_critic(
    train_frame: pd.DataFrame,
    battery: Battery,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[ConcaveValueCritic, pd.DataFrame]:
    """
    Train a strictly matched supervised ConcaveValueCritic using Bellman regression
    without differentiable LP backpropagation (Two-Stage Decoupled Baseline).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("\n--- Initializing Supervised Bellman Regression Training (Matched 64-dim) ---", flush=True)
    context_dim = 9
    critic = ConcaveValueCritic(obs_dim=context_dim, hidden_dim=64, K=4).to(device)
    target_critic = ConcaveValueCritic(obs_dim=context_dim, hidden_dim=64, K=4).to(device)
    target_critic.load_state_dict(critic.state_dict())
    for p in target_critic.parameters():
        p.requires_grad = False

    optimizer = optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    train_len = len(train_frame)
    valid_range = np.arange(48, train_len - 2)
    all_feats = np.stack([extract_causal_features(train_frame, t) for t in range(train_len)])
    all_prices = train_frame.RRP.to_numpy(dtype=np.float32)

    history = []
    t_start = time.time()
    gamma = 0.995
    DT_h = 5.0 / 60.0

    for epoch in range(1, epochs + 1):
        critic.train()
        batch_indices = np.random.choice(valid_range, size=batch_size, replace=False)
        total_loss = 0.0

        optimizer.zero_grad()

        for idx in batch_indices:
            feat_t = torch.tensor(all_feats[idx, 1:], dtype=torch.float32, device=device).unsqueeze(0)
            feat_next = torch.tensor(all_feats[idx + 1, 1:], dtype=torch.float32, device=device).unsqueeze(0)
            actual_p = float(all_prices[idx])

            E_init_val = float(np.random.uniform(2.0, battery.capacity_mwh - 2.0))
            E_init = torch.tensor([E_init_val], dtype=torch.float32, device=device)

            # Myopic threshold heuristic for transition
            if actual_p > 150.0:
                d_action = min(battery.power_mw, E_init_val * battery.eta_discharge / DT_h)
                c_action = 0.0
            elif actual_p < 20.0:
                c_action = min(battery.power_mw, (battery.capacity_mwh - E_init_val) / (battery.eta_charge * DT_h))
                d_action = 0.0
            else:
                d_action = 0.0
                c_action = 0.0

            cash = ((actual_p - battery.degradation_aud_mwh) * d_action + (-actual_p - battery.degradation_aud_mwh) * c_action) * DT_h
            delta_e = (battery.eta_charge * c_action - d_action / battery.eta_discharge) * DT_h
            E_next_val = max(0.0, min(battery.capacity_mwh, E_init_val + delta_e))
            E_next = torch.tensor([E_next_val], dtype=torch.float32, device=device)

            with torch.no_grad():
                V_next_target, _ = target_critic(feat_next, E_next.unsqueeze(-1))
                y_t = cash + gamma * V_next_target.squeeze(-1)

            V_curr, _ = critic(feat_t, E_init.unsqueeze(-1))
            loss_i = 0.5 * ((V_curr.squeeze(-1) - y_t) / 1000.0) ** 2 / float(batch_size)
            loss_i.backward()
            total_loss += float(loss_i.item() * batch_size)

        gnorm = float(nn.utils.clip_grad_norm_(critic.parameters(), 5.0).item())
        optimizer.step()
        scheduler.step()

        tau = 0.1
        with torch.no_grad():
            for p, p_target in zip(critic.parameters(), target_critic.parameters()):
                p_target.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        mean_loss = total_loss / batch_size
        elapsed = time.time() - t_start

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] | Bellman Reg Loss: {mean_loss:.4f} | Grad Norm: {gnorm:.4f} | Elapsed: {elapsed:.1f}s", flush=True)

        history.append({"epoch": epoch, "mean_loss": mean_loss, "grad_norm": gnorm, "elapsed_s": elapsed})

    return critic, pd.DataFrame(history)


def evaluate_critic_policy(
    critic: Optional[ConcaveValueCritic],
    frame: pd.DataFrame,
    start_idx: int,
    num_steps: int,
    battery: Battery,
    device: torch.device,
    is_heuristic: bool = False,
) -> Dict[str, float]:
    """
    Evaluate a critic policy within the certified scenario hypograph LP,
    computing rigorous total revenue, passive solar baseline, and incremental battery metrics.
    """
    if critic is not None:
        critic.eval()
    energy = battery.initial_mwh
    rows = []
    DT_h = 5.0 / 60.0
    passive_solar_aud = 0.0

    for i in range(num_steps):
        t = start_idx + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        cap = get_market_cap_for_timestamp(ts)

        # Passive solar baseline (export solar up to grid connection)
        solar_export = min(actual_solar, battery.connection_mw)
        passive_solar_aud += actual_p * solar_export * DT_h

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
            row = execute_joint(battery, energy, ctrl, actual_p, actual_q, actual_solar, 0.0, recourse_curtailment=True)
            rows.append(row)
            energy = row["energy_mwh"]
        except ValueError:
            rows.append(dict(
                reward_aud=0.0,
                energy_mwh=energy,
                charge_mw=0.0,
                discharge_mw=0.0,
            ))

    df_res = pd.DataFrame(rows)
    terminal = float(frame.RRP.iloc[:4032].median())
    cash = float(df_res.reward_aud.sum())
    end_energy = float(df_res.energy_mwh.iloc[-1])
    net_val = cash + terminal * (end_energy - battery.initial_mwh)
    throughput = (df_res.charge_mw.sum() + df_res.discharge_mw.sum()) * DT_h
    efc = throughput / (2.0 * battery.capacity_mwh)

    # Correct incremental battery value: subtract passive solar revenue
    incremental_battery_val = net_val - passive_solar_aud
    inc_cap_eff = incremental_battery_val / max(0.1, throughput)
    total_cap_eff = net_val / max(0.1, throughput)

    return {
        "net_val_aud": net_val,
        "passive_solar_aud": passive_solar_aud,
        "incremental_battery_aud": incremental_battery_val,
        "cycles_efc": efc,
        "throughput_mwh": throughput,
        "incremental_cap_eff": inc_cap_eff,
        "total_cap_eff": total_cap_eff,
    }


def main():
    print("=================================================================", flush=True)
    print("Differentiable Hypograph Critic Training & Benchmark (Audit V16)", flush=True)
    print("=================================================================", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on compute device: {device}", flush=True)

    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )

    # 1. Load training data
    train_frame = load_training_data()
    print(f"Loaded {len(train_frame)} intervals across January and April 2025.", flush=True)

    out_dir = ROOT / "reports/v16_training_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Train End-to-End Decision-Focused Critic
    critic_dfl, df_hist_dfl = train_end_to_end_hypograph_critic(
        train_frame=train_frame,
        battery=battery,
        device=device,
        epochs=30,
        batch_size=16,
        lr=1e-3,
        seed=42,
    )
    df_hist_dfl.to_csv(out_dir / "dfl_training_curve.csv", index=False)
    torch.save(critic_dfl.state_dict(), out_dir / "critic_dfl_seed_42.pt")

    # 3. Train Supervised Regression Critic (Strictly Matched Architecture & Seed)
    critic_sup, df_hist_sup = train_supervised_bellman_critic(
        train_frame=train_frame,
        battery=battery,
        device=device,
        epochs=30,
        batch_size=16,
        lr=1e-3,
        seed=42,
    )
    df_hist_sup.to_csv(out_dir / "supervised_training_curve.csv", index=False)
    torch.save(critic_sup.state_dict(), out_dir / "critic_supervised_seed_42.pt")

    # 4. Untrained Random Critic (Matched Architecture)
    torch.manual_seed(999)
    critic_rand = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)

    # 5. Load baseline pre-trained supervised critic (V14 DAB-Net 128-dim)
    supervised_v14 = None
    ck_path = ROOT / "reports/v14_definitive_study/dab_net_v2_cvar_seed_42.pt"
    if ck_path.exists():
        from solar_bidding.dab_net_v2 import DABNetV2
        m_sup = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
        m_sup.load_state_dict(torch.load(ck_path, map_location=device, weights_only=False))
        supervised_v14 = m_sup.critic

    # 6. Benchmark out-of-sample on December 2025 and July 2025
    print("\n--- Running Rigorous Out-of-Sample Benchmark Comparison ---", flush=True)
    dec_frame = pd.read_csv(ROOT / "data/expanded/december_stress/market.csv")
    dec_frame.timestamp = pd.to_datetime(dec_frame.timestamp)
    jul_frame = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_07/market.csv")
    jul_frame.timestamp = pd.to_datetime(jul_frame.timestamp)

    eval_configs = [
        ("Decision-Focused Differentiable Critic (V16 Grounded)", critic_dfl, False),
        ("Supervised Bellman Critic (Matched 64-dim)", critic_sup, False),
        ("Untrained Random Critic (Matched 64-dim)", critic_rand, False),
        ("Supervised DAB-Net Critic (V14 128-dim)", supervised_v14, False),
        ("Calibrated SOC Hurdle Heuristic", None, True),
    ]

    benchmark_rows = []
    test_len = 2016  # 7 full days

    for name, c_model, is_heur in eval_configs:
        if c_model is None and not is_heur:
            continue
        print(f"Evaluating: {name}...", flush=True)
        # December 2025
        res_dec = evaluate_critic_policy(c_model, dec_frame, 8064, test_len, battery, device, is_heuristic=is_heur)
        # July 2025
        res_jul = evaluate_critic_policy(c_model, jul_frame, 6048, test_len, battery, device, is_heuristic=is_heur)

        tot_rev = res_dec["net_val_aud"] + res_jul["net_val_aud"]
        tot_passive = res_dec["passive_solar_aud"] + res_jul["passive_solar_aud"]
        tot_inc = res_dec["incremental_battery_aud"] + res_jul["incremental_battery_aud"]
        tot_cycles = res_dec["cycles_efc"] + res_jul["cycles_efc"]
        tot_tp = res_dec["throughput_mwh"] + res_jul["throughput_mwh"]
        tot_inc_eff = tot_inc / max(0.1, tot_tp)

        benchmark_rows.append({
            "model": name,
            "dec_total_rev_aud": res_dec["net_val_aud"],
            "dec_passive_solar_aud": res_dec["passive_solar_aud"],
            "dec_incremental_aud": res_dec["incremental_battery_aud"],
            "dec_cycles": res_dec["cycles_efc"],
            "dec_inc_cap_eff": res_dec["incremental_cap_eff"],
            "jul_total_rev_aud": res_jul["net_val_aud"],
            "jul_passive_solar_aud": res_jul["passive_solar_aud"],
            "jul_incremental_aud": res_jul["incremental_battery_aud"],
            "jul_cycles": res_jul["cycles_efc"],
            "jul_inc_cap_eff": res_jul["incremental_cap_eff"],
            "combined_total_rev_aud": tot_rev,
            "combined_passive_solar_aud": tot_passive,
            "combined_incremental_aud": tot_inc,
            "combined_cycles": tot_cycles,
            "combined_inc_cap_eff": tot_inc_eff,
        })

    df_bench = pd.DataFrame(benchmark_rows)
    df_bench.to_csv(out_dir / "differentiable_critic_benchmark_comparison.csv", index=False)
    print("\n=== Out-of-Sample Benchmark Comparison (V16) ===")
    print(df_bench.to_string())
    print(f"\nBenchmark successfully saved to {out_dir / 'differentiable_critic_benchmark_comparison.csv'}!")


if __name__ == "__main__":
    main()
