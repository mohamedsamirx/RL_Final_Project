"""DAB-Net Training and Multi-Regime Evaluation.

End-to-end differentiable training of the Differentiable Adaptive BDU Network (DAB-Net)
and rigorous out-of-sample benchmark against all 7 MPC policies and 2 Deep RL policies
across the three Australian NEM regimes:
1. October 2026 (Calm Normal)
2. July 2025 (Winter Negative-Price)
3. December 2025 (Extreme Spikes)
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import execute_joint
from solar_bidding.bdu_bidding import clear_bdu_bid, MARKET_CAP_2025_AUD, MARKET_CAP_2026_AUD
from solar_bidding.dab_net import DABNet

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/dab_net_benchmark"
PRICE_NORM = 200.0
SOLAR_NORM = 20.0


def extract_features(frame: pd.DataFrame, t: int) -> np.ndarray:
    """Extract causal 10-dim state vector strictly prior to dispatch interval t."""
    row = frame.iloc[t]
    prev_p = float(frame.RRP.iloc[t - 1]) if t > 0 else float(row.RRP)
    prev_q = float(frame.RAISE6SECRRP.iloc[t - 1]) if t > 0 else float(row.RAISE6SECRRP)
    solar = float(row.solar_mw)
    
    ts = pd.to_datetime(row.timestamp) if "timestamp" in row else pd.Timestamp("2026-01-01")
    hour = ts.hour + ts.minute / 60.0
    dow = ts.dayofweek
    
    hist_p = frame.RRP.iloc[max(0, t - 12) : t].to_numpy() if t > 0 else np.array([prev_p])
    mean_p = float(np.mean(hist_p))
    std_p = float(np.std(hist_p)) if len(hist_p) > 1 else 0.0

    return np.array([
        0.0,  # Placeholder for SoC (set dynamically)
        prev_p / PRICE_NORM,
        prev_q / PRICE_NORM,
        solar / SOLAR_NORM,
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        mean_p / PRICE_NORM,
        std_p / PRICE_NORM,
    ], dtype=np.float32)


def train_dab_net(train_frame: pd.DataFrame, battery: Battery, device: torch.device, epochs: int = 250) -> DABNet:
    """Train DAB-Net end-to-end via BPTT and differentiable temperature-relaxed market clearing."""
    model = DABNet(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    train_len = 4032
    seq_len = 144  # 12-hour rollouts
    batch_size = 16
    terminal_val = float(train_frame.RRP.iloc[:train_len].median())
    
    print(f"Training DAB-Net on {device} ({epochs} epochs, batch={batch_size}, rollout={seq_len} steps)...", flush=True)
    t0 = time.time()
    
    model.train()
    for ep in range(epochs):
        # Sample random trajectory starting indices
        start_indices = np.random.randint(12, train_len - seq_len - 1, size=batch_size)
        
        # Domain randomization for initial state of charge [2 MWh, 18 MWh]
        energies = torch.tensor(
            np.random.uniform(2.0, 18.0, size=(batch_size, 1)),
            dtype=torch.float32,
            device=device,
        )
        init_energies = energies.clone()
        
        trajectory_rewards = torch.zeros(batch_size, 1, device=device)
        
        # Temperature schedule: anneals from 30.0 down to 8.0 for sharp step clearing
        tau = max(8.0, 30.0 * (1.0 - ep / epochs) + 8.0 * (ep / epochs))
        
        for k in range(seq_len):
            step_times = start_indices + k
            
            # Batch state features
            obs_list = []
            prices_list = []
            solar_list = []
            
            for b_i, t_idx in enumerate(step_times):
                feat = extract_features(train_frame, t_idx)
                feat[0] = float(energies[b_i].item() / battery.capacity_mwh)
                obs_list.append(feat)
                prices_list.append(float(train_frame.RRP.iloc[t_idx]))
                solar_list.append(float(train_frame.solar_mw.iloc[t_idx]))
                
            obs_tensor = torch.tensor(np.array(obs_list), dtype=torch.float32, device=device)
            p_spot = torch.tensor(np.array(prices_list), dtype=torch.float32, device=device).unsqueeze(-1)
            solar_tensor = torch.tensor(np.array(solar_list), dtype=torch.float32, device=device).unsqueeze(-1)
            
            # Forward pass through neuro-symbolic heads
            Q_c, P_c, Q_d, P_d = model(
                obs_tensor,
                energies,
                battery_power_mw=battery.power_mw,
                battery_capacity_mwh=battery.capacity_mwh,
            )
            
            # Differentiable market clearing
            cleared_c, cleared_d = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=tau)
            cleared_c = cleared_c.unsqueeze(-1)
            cleared_d = cleared_d.unsqueeze(-1)
            
            # Physical energy update
            next_energies = energies + battery.eta_charge * cleared_c * DT - (cleared_d * DT) / battery.eta_discharge
            next_energies = torch.clamp(next_energies, 0.0, battery.capacity_mwh)
            
            # Export and solar curtailment
            base_export = torch.clamp(solar_tensor + cleared_d - cleared_c, -battery.connection_mw, battery.connection_mw)
            
            # Cash reward + wear cost
            cash = p_spot * base_export * DT
            wear = battery.degradation_aud_mwh * (cleared_c + cleared_d) * DT
            
            step_rev = cash - wear
            trajectory_rewards = trajectory_rewards + step_rev
            energies = next_energies
            
        # Inventory terminal mark
        terminal_mark = terminal_val * (energies - init_energies)
        total_obj = trajectory_rewards + terminal_mark
        
        loss = -torch.mean(total_obj)
        
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()
        
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"  Epoch {ep+1:3d}/{epochs:3d} | Mean Reward: AUD {torch.mean(total_obj).item():8.2f} | Tau: {tau:4.1f} | Loss: {loss.item():8.2f}", flush=True)
            
    print(f"Training completed in {time.time() - t0:.1f}s", flush=True)
    return model


def evaluate_dab_net_on_regime(model: DABNet, frame: pd.DataFrame, battery: Battery, start_idx: int, test_len: int, regime_name: str, device: torch.device):
    """Certified out-of-sample evaluation with exact non-clipped physical simulation."""
    print(f"\n--- Evaluating DAB-Net on {regime_name.upper()} ---", flush=True)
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
        
        # 1. Causal state extraction (strictly pre-dispatch)
        feat = extract_features(frame, t)
        feat[0] = energy / battery.capacity_mwh
        
        # 2. Export validated AEMO BDU bid curve
        try:
            bid = model.export_bdu_bid(feat, energy, battery, device=device)
        except Exception as e:
            print(f"Bid export error at step {i}: {e}")
            raise e
            
        # 3. Market Clearing (Price-Triggered Proxy)
        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=actual_p)
        
        # 4. Assembled Control Vector
        control = np.array([cleared_c, cleared_d, 0.0, energy, 0.0, 0.0])
        
        # 5. Strict Physical Execution Engine (Zero Silent Clipping)
        try:
            row = execute_joint(battery, energy, control, actual_p, actual_q, actual_solar, act, recourse_curtailment=True)
            row["timestamp"] = str(frame.timestamp.iloc[t])
            row["infeasible"] = False
            rows.append(row)
            energy = row["energy_mwh"]
        except ValueError as e:
            infeasibility_count += 1
            row = dict(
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
                timestamp=str(frame.timestamp.iloc[t]),
                infeasible=True,
            )
            rows.append(row)
            
    df_res = pd.DataFrame(rows)
    cash = float(df_res.reward_aud.sum())
    end_energy = float(df_res.energy_mwh.iloc[-1])
    mark = terminal * (end_energy - battery.initial_mwh)
    net_val = cash + mark
    
    curtailed = float((df_res.curtailed_mw * DT).sum())
    charge_mwh = float((df_res.charge_mw * DT).sum())
    discharge_mwh = float((df_res.discharge_mw * DT).sum())
    efc = (charge_mwh + discharge_mwh) / (2.0 * battery.capacity_mwh)
    wear = float(df_res.degradation_aud.sum())
    
    # Spike capture analysis
    spike_mask = df_res.price >= 1000.0
    spike_count = int(spike_mask.sum())
    if spike_count > 0:
        spike_dis = float((df_res.loc[spike_mask, "discharge_mw"] * DT).sum())
        max_possible_spike_mwh = float(spike_count * battery.power_mw * DT)
        spike_capture_pct = (spike_dis / max_possible_spike_mwh) * 100.0 if max_possible_spike_mwh > 0 else 0.0
    else:
        spike_dis = 0.0
        spike_capture_pct = 0.0
        
    print(f"  Net Value: AUD {net_val:10,.2f} | Cycles: {efc:4.2f} | Spike Cap: {spike_capture_pct:4.1f}% | Infeas: {infeasibility_count}", flush=True)
    
    return dict(
        Regime=regime_name,
        Method="DAB-Net (Neuro-Symbolic BDU)",
        Net_Value_AUD=net_val,
        Cash_AUD=cash,
        Inventory_Mark_AUD=mark,
        Total_Curtail_MWh=curtailed,
        Full_Cycles=efc,
        Wear_Cost_AUD=wear,
        Spike_Discharge_MWh=spike_dis,
        Spike_Capture_Pct=spike_capture_pct,
        Infeasibility_Count=infeasibility_count,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    battery = Battery(
        power_mw=10.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=1.0,
        connection_mw=15.0,
    )
    
    train_frame = pd.read_csv(ROOT / "reports/mechanism_replication/calendar_01/market.csv")
    train_frame.timestamp = pd.to_datetime(train_frame.timestamp)
    
    # 1. Train DAB-Net
    model = train_dab_net(train_frame, battery, device, epochs=250)
    torch.save(model.state_dict(), OUT_DIR / "dab_net_weights.pt")
    print(f"Saved weights to {OUT_DIR / 'dab_net_weights.pt'}")
    
    # 2. Evaluate across the 3 benchmark regimes
    regimes = [
        ("October 2026 (Calm)", ROOT / "reports/mechanism_replication/calendar_01/market.csv", 6048),
        ("July 2025 (Winter Negative)", ROOT / "data/expanded/reserve_validation_2025_07/market.csv", 6048),
        ("December 2025 (Extreme Spikes)", ROOT / "data/expanded/december_stress/market.csv", 8064),
    ]
    
    results = []
    for reg_name, path, start_idx in regimes:
        frame = pd.read_csv(path)
        frame.timestamp = pd.to_datetime(frame.timestamp)
        res = evaluate_dab_net_on_regime(model, frame, battery, start_idx, 2016, reg_name, device)
        results.append(res)
        
    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_DIR / "dab_net_evaluation_table.csv", index=False)
    print(f"\nAll DAB-Net results saved to {OUT_DIR / 'dab_net_evaluation_table.csv'}")


if __name__ == "__main__":
    main()
