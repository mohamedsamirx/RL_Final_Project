"""Forward Chronological Training and Multi-Seed Evaluation for DAB-Net.

V10 Correctness & Reproducibility Audit (Stage 3 & 4):
1. Historical Training Period: January 2025 + April 2025 (16,128 intervals, strictly ending 2025-04-28).
2. True Forward Holdout Evaluation:
   - Holdout 1: July 2025 (Winter Negative-Price)
   - Holdout 2: December 2025 (Summer Heatwave Spikes)
   - Holdout 3: October 2026 (18-Month Forward Calendar Block 1)
3. Multi-Seed Protocol: Seeds {42, 123, 999}.
4. Strict Causal Inputs: Lagged solar telemetry s_{t-1}, lagged prices p_{t-1}, zero future leakage.
5. Autograd Tracking: Preserves gradient computational graph from state-of-charge to observation tensor.
"""
import sys
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import execute_joint
from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.dab_net import (
    DABNet,
    extract_causal_features,
    get_market_cap_for_timestamp,
)

OUT_DIR = ROOT / "reports/v10_falsification"


def precompute_training_cache(train_frame: pd.DataFrame, device: torch.device):
    """Precompute causal state features and market arrays on device for 100x training speedup."""
    print("Precomputing causal feature matrix for fast vectorized training...", flush=True)
    t0 = time.time()
    n = len(train_frame)
    feats = np.stack([extract_causal_features(train_frame, t) for t in range(n)])
    prices = train_frame.RRP.to_numpy(dtype=np.float32)
    solar = train_frame.solar_mw.to_numpy(dtype=np.float32)

    feats_tensor = torch.tensor(feats, dtype=torch.float32, device=device)
    prices_tensor = torch.tensor(prices, dtype=torch.float32, device=device)
    solar_tensor = torch.tensor(solar, dtype=torch.float32, device=device)
    print(f"Precomputed {n} intervals in {time.time() - t0:.2f}s.", flush=True)
    return feats_tensor, prices_tensor, solar_tensor


def train_single_seed(
    train_frame: pd.DataFrame,
    cached_tensors: tuple,
    battery: Battery,
    seed: int,
    epochs: int = 150,
    device: torch.device = torch.device("cpu"),
) -> DABNet:
    """Train DAB-Net with strict reproducibility seed and causal inputs."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    feats_tensor, prices_tensor, solar_tensor = cached_tensors

    model = DABNet(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_len = len(train_frame)
    seq_len = 144  # 12-hour rollouts
    batch_size = 16
    terminal_val = float(train_frame.RRP.median())

    print(f"\n--- Training DAB-Net (Seed {seed}) on {device} ({epochs} epochs, train_len={train_len}) ---", flush=True)
    t0 = time.time()

    model.train()
    for ep in range(epochs):
        # Sample random rollout starting points strictly within training bounds
        start_indices = np.random.randint(12, train_len - seq_len - 1, size=batch_size)

        energies = torch.tensor(
            np.random.uniform(2.0, 18.0, size=(batch_size, 1)),
            dtype=torch.float32,
            device=device,
        )
        init_energies = energies.clone()
        trajectory_rewards = torch.zeros(batch_size, 1, device=device)

        # Temperature schedule: 30.0 -> 8.0
        tau = max(8.0, 30.0 * (1.0 - ep / epochs) + 8.0 * (ep / epochs))

        for k in range(seq_len):
            step_times = start_indices + k

            # Instantaneous vectorized tensor indexing
            obs_tensor = feats_tensor[step_times].clone()
            # Preserve gradient tracking through SoC:
            obs_tensor[:, 0] = energies.squeeze(-1) / battery.capacity_mwh

            p_spot = prices_tensor[step_times].unsqueeze(-1)
            solar_t = solar_tensor[step_times].unsqueeze(-1)

            # Forward pass
            Q_c, P_c, Q_d, P_d = model(
                obs_tensor,
                energies,
                battery_power_mw=battery.power_mw,
                battery_capacity_mwh=battery.capacity_mwh,
            )

            # Differentiable clearing
            cleared_c, cleared_d = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=tau)
            cleared_c = cleared_c.unsqueeze(-1)
            cleared_d = cleared_d.unsqueeze(-1)

            # Energy update
            next_energies = energies + battery.eta_charge * cleared_c * DT - (cleared_d * DT) / battery.eta_discharge
            next_energies = torch.clamp(next_energies, 0.0, battery.capacity_mwh)

            # Connection and recourse curtailment
            uncapped_export = solar_t + cleared_d - cleared_c
            curtailed_mw = torch.clamp(uncapped_export - battery.connection_mw, min=0.0)
            base_export = uncapped_export - curtailed_mw

            # Rewards
            cash = p_spot * base_export * DT
            wear = battery.degradation_aud_mwh * (cleared_c + cleared_d) * DT
            trajectory_rewards = trajectory_rewards + (cash - wear)
            energies = next_energies

        terminal_mark = terminal_val * (energies - init_energies)
        total_obj = trajectory_rewards + terminal_mark
        loss = -torch.mean(total_obj)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"  Seed {seed} | Epoch {ep+1:3d}/{epochs:3d} | Mean Reward: AUD {torch.mean(total_obj).item():8.2f} | Tau: {tau:4.1f}", flush=True)

    print(f"Training completed in {time.time() - t0:.1f}s", flush=True)
    return model


def evaluate_model_on_holdout(
    model: DABNet,
    frame: pd.DataFrame,
    start_idx: int,
    test_len: int,
    battery: Battery,
    regime_name: str,
    seed: int,
    device: torch.device,
) -> dict:
    """Evaluate trained model on holdout under exact non-clipped execution."""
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

        # Causal state extraction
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
        Seed=seed,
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


def run_chronological_multiseed():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Forward Chronological Multi-Seed Protocol on {device}...")

    battery = Battery(
        power_mw=10.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=1.0,
        connection_mw=15.0,
    )

    # 1. Historical Training Data (Jan 2025 + Apr 2025, ending 2025-04-28)
    df_jan = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_01/market.csv")
    df_apr = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_04/market.csv")
    train_frame = pd.concat([df_jan, df_apr], ignore_index=True)
    train_frame.timestamp = pd.to_datetime(train_frame.timestamp)
    print(f"Loaded Historical Training Dataset: {len(train_frame)} intervals ({train_frame.timestamp.iloc[0]} to {train_frame.timestamp.iloc[-1]})")

    # 2. Forward Evaluation Holdouts
    holdouts = [
        ("July 2025 (Winter Negative)", ROOT / "data/expanded/reserve_validation_2025_07/market.csv", 6048),
        ("December 2025 (Extreme Spikes)", ROOT / "data/expanded/december_stress/market.csv", 8064),
        ("October 2026 (Calm Normal)", ROOT / "reports/mechanism_replication/calendar_01/market.csv", 6048),
    ]

    # Precompute cache once for all seeds
    cached_tensors = precompute_training_cache(train_frame, device)

    seeds = [42, 123, 999]
    all_results = []

    for seed in seeds:
        model = train_single_seed(train_frame, cached_tensors, battery, seed=seed, epochs=150, device=device)
        torch.save(model.state_dict(), OUT_DIR / f"dab_net_chronological_seed_{seed}.pt")

        for reg_name, path, start_idx in holdouts:
            frame = pd.read_csv(path)
            frame.timestamp = pd.to_datetime(frame.timestamp)
            res = evaluate_model_on_holdout(model, frame, start_idx, 2016, battery, reg_name, seed, device)
            all_results.append(res)
            print(
                f"Seed {seed:3d} | {reg_name:30s} | "
                f"Net: AUD {res['Net_Value_AUD']:10,.2f} | "
                f"Cycles: {res['Full_Cycles']:4.2f} | "
                f"SpikeCap: {res['Spike_Capture_Pct']:4.1f}%"
            )

    df_res = pd.DataFrame(all_results)
    csv_path = OUT_DIR / "dab_net_chronological_multiseed_table.csv"
    df_res.to_csv(csv_path, index=False)
    print(f"\nAll multi-seed forward chronological results saved to {csv_path}")

    # Summary table (mean +/- std)
    summary = df_res.groupby("Regime").agg({
        "Net_Value_AUD": ["mean", "std"],
        "Full_Cycles": ["mean", "std"],
        "Capital_Efficiency_AUD_MWh": ["mean", "std"],
        "Spike_Capture_Pct": ["mean", "std"],
        "Infeasibility_Count": "sum",
    }).reset_index()
    print("\n================ MULTI-SEED SUMMARY (MEAN +/- STD) ================")
    print(summary)
    summary.to_csv(OUT_DIR / "dab_net_chronological_summary.csv", index=False)


if __name__ == "__main__":
    run_chronological_multiseed()
