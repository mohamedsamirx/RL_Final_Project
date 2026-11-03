"""Deep Reinforcement Learning (SAC & PPO) vs Model Predictive Control Benchmark.

Directly tests the research hypothesis of course IFT6162 and literature (Li et al. 2024):
'Can model-free deep RL (SAC, PPO) outperform risk-aware rolling MPC under strict
physical constraint safety in Australian NEM energy and reserve arbitrage?'

Evaluates:
1. SAC with Action Projection (Guaranteed Feasibility)
2. PPO with Action Projection (Guaranteed Feasibility)
3. SAC Unconstrained (Tests constraint violation rate under hard market penalties)
4. Head-to-head comparison against V9 MPC and AEMO BDU curves across 3 regimes.
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch

from stable_baselines3 import SAC, PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from solar_bidding.model import Battery, DT
from solar_bidding.rl_env import SolarBatteryEnv
from solar_bidding.bdu_bidding import MARKET_CAP_2025_AUD, MARKET_CAP_2026_AUD

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/rl_benchmark"


def evaluate_policy_on_regime(model, frame, b, start_idx, test_len, action_mode, terminal, regime_name, model_name):
    """Run deterministic evaluation of trained RL model on a full regime test block."""
    env = SolarBatteryEnv(
        frame=frame,
        battery=b,
        start_idx=start_idx,
        episode_length=test_len,
        action_mode=action_mode,
        terminal_value_aud=terminal,
        reserve_limit_mw=0.0,
    )
    
    obs, _ = env.reset()
    done = False
    infeasibility_count = 0
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if info["infeasible"]:
            infeasibility_count += 1
        done = terminated or truncated

    df_hist = pd.DataFrame(env.history)
    cash = float(df_hist["reward_aud"].sum())
    end_energy = float(df_hist["energy_mwh"].iloc[-1])
    mark = terminal * (end_energy - b.initial_mwh)
    net_val = cash + mark
    
    curtailed = float((df_hist["curtailed_mw"] * DT).sum())
    charge_mwh = float((df_hist["charge_mw"] * DT).sum())
    discharge_mwh = float((df_hist["discharge_mw"] * DT).sum())
    efc = (charge_mwh + discharge_mwh) / (2.0 * b.capacity_mwh)
    wear = float(df_hist["degradation_aud"].sum())
    
    # Robust spike capture analysis matching exact length of history
    test_slice = frame.iloc[start_idx : start_idx + len(df_hist)]
    spike_mask = test_slice.RRP.to_numpy() >= 1000.0
    spike_count = int(np.sum(spike_mask))
    if spike_count > 0:
        spike_dis = float((df_hist.loc[spike_mask, "discharge_mw"] * DT).sum())
        max_possible_spike_mwh = float(spike_count * b.power_mw * DT)
        spike_capture_pct = (spike_dis / max_possible_spike_mwh) * 100.0 if max_possible_spike_mwh > 0 else 0.0
    else:
        spike_dis = 0.0
        spike_capture_pct = 0.0

    return dict(
        Regime=regime_name,
        Method=model_name,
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


def train_and_evaluate():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    b = Battery(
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
    terminal_calm = float(train_frame.RRP.iloc[:4032].median())

    # --- 1. Action-Projected SAC ---
    sac_p_path = OUT_DIR / "sac_projected_model.zip"
    if sac_p_path.exists():
        print("Loading pre-trained Safe SAC model...", flush=True)
        sac_proj = SAC.load(OUT_DIR / "sac_projected_model", device=device)
    else:
        print("\n--- 1. Training Action-Projected SAC (Safe Continuous Actor-Critic) ---", flush=True)
        env_sac_proj = DummyVecEnv([lambda: SolarBatteryEnv(
            frame=train_frame,
            battery=b,
            start_idx=0,
            episode_length=4032,
            action_mode="projected",
            terminal_value_aud=terminal_calm,
        )])
        sac_proj = SAC(
            "MlpPolicy",
            env_sac_proj,
            learning_rate=3e-4,
            buffer_size=50000,
            batch_size=256,
            ent_coef="auto",
            gamma=0.99,
            tau=0.005,
            train_freq=4,
            gradient_steps=4,
            learning_starts=1000,
            device=device,
            seed=42,
            verbose=0,
        )
        t0 = time.time()
        sac_proj.learn(total_timesteps=40000)
        sac_proj.save(OUT_DIR / "sac_projected_model")
        print(f"SAC Projected training completed in {time.time() - t0:.1f}s", flush=True)

    # --- 2. Action-Projected PPO ---
    ppo_p_path = OUT_DIR / "ppo_projected_model.zip"
    if ppo_p_path.exists():
        print("Loading pre-trained Safe PPO model...", flush=True)
        ppo_proj = PPO.load(OUT_DIR / "ppo_projected_model", device="cpu")
    else:
        print("\n--- 2. Training Action-Projected PPO (Safe On-Policy Gradient) ---", flush=True)
        env_ppo_proj = DummyVecEnv([lambda: SolarBatteryEnv(
            frame=train_frame,
            battery=b,
            start_idx=0,
            episode_length=4032,
            action_mode="projected",
            terminal_value_aud=terminal_calm,
        )])
        ppo_proj = PPO(
            "MlpPolicy",
            env_ppo_proj,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            device="cpu",
            seed=42,
            verbose=0,
        )
        t0 = time.time()
        ppo_proj.learn(total_timesteps=40000)
        ppo_proj.save(OUT_DIR / "ppo_projected_model")
        print(f"PPO Projected training completed in {time.time() - t0:.1f}s", flush=True)

    # --- 3. Unconstrained SAC ---
    sac_u_path = OUT_DIR / "sac_unconstrained_model.zip"
    if sac_u_path.exists():
        print("Loading pre-trained Naive Unconstrained SAC model...", flush=True)
        sac_uncon = SAC.load(OUT_DIR / "sac_unconstrained_model", device=device)
    else:
        print("\n--- 3. Training Unconstrained SAC (Testing Constraint Learning Failure) ---", flush=True)
        env_sac_uncon = DummyVecEnv([lambda: SolarBatteryEnv(
            frame=train_frame,
            battery=b,
            start_idx=0,
            episode_length=4032,
            action_mode="unconstrained",
            terminal_value_aud=terminal_calm,
        )])
        sac_uncon = SAC(
            "MlpPolicy",
            env_sac_uncon,
            learning_rate=3e-4,
            buffer_size=50000,
            batch_size=256,
            ent_coef="auto",
            gamma=0.99,
            tau=0.005,
            train_freq=4,
            gradient_steps=4,
            learning_starts=1000,
            device=device,
            seed=42,
            verbose=0,
        )
        t0 = time.time()
        sac_uncon.learn(total_timesteps=40000)
        sac_uncon.save(OUT_DIR / "sac_unconstrained_model")
        print(f"SAC Unconstrained training completed in {time.time() - t0:.1f}s", flush=True)

    # 4. Out-of-Sample Evaluation across all 3 Regimes
    print("\n=======================================================", flush=True)
    print("EVALUATING TRAINED RL MODELS ACROSS 3 MARKET REGIMES", flush=True)
    print("=======================================================", flush=True)

    regimes_to_eval = [
        ("October 2026 (Calm)", ROOT / "reports/mechanism_replication/calendar_01/market.csv", 6048, 4032),
        ("July 2025 (Winter Negative)", ROOT / "data/expanded/reserve_validation_2025_07/market.csv", 6048, 4032),
        ("December 2025 (Extreme Spikes)", ROOT / "data/expanded/december_stress/market.csv", 8064, 4032),
    ]

    rl_results = []
    for reg_name, fpath, t_start, t_end in regimes_to_eval:
        frame = pd.read_csv(fpath)
        frame.timestamp = pd.to_datetime(frame.timestamp)
        term = float(frame.RRP.iloc[:t_end].median())
        
        print(f"\nRegime: {reg_name}", flush=True)
        # Evaluate SAC Projected
        res_sac_p = evaluate_policy_on_regime(sac_proj, frame, b, t_start, 2016, "projected", term, reg_name, "Safe SAC (Projected)")
        print(f"  Safe SAC (Projected): Net: AUD {res_sac_p['Net_Value_AUD']:10,.2f} | Cycles: {res_sac_p['Full_Cycles']:4.2f} | Spike Cap: {res_sac_p['Spike_Capture_Pct']:4.1f}% | Infeas: {res_sac_p['Infeasibility_Count']}", flush=True)
        rl_results.append(res_sac_p)
        
        # Evaluate PPO Projected
        res_ppo_p = evaluate_policy_on_regime(ppo_proj, frame, b, t_start, 2016, "projected", term, reg_name, "Safe PPO (Projected)")
        print(f"  Safe PPO (Projected): Net: AUD {res_ppo_p['Net_Value_AUD']:10,.2f} | Cycles: {res_ppo_p['Full_Cycles']:4.2f} | Spike Cap: {res_ppo_p['Spike_Capture_Pct']:4.1f}% | Infeas: {res_ppo_p['Infeasibility_Count']}", flush=True)
        rl_results.append(res_ppo_p)

        # Evaluate SAC Unconstrained
        res_sac_u = evaluate_policy_on_regime(sac_uncon, frame, b, t_start, 2016, "unconstrained", term, reg_name, "Naive SAC (Unconstrained)")
        print(f"  Naive SAC (Unconstrained): Net: AUD {res_sac_u['Net_Value_AUD']:10,.2f} | Cycles: {res_sac_u['Full_Cycles']:4.2f} | Spike Cap: {res_sac_u['Spike_Capture_Pct']:4.1f}% | Infeas: {res_sac_u['Infeasibility_Count']}", flush=True)
        rl_results.append(res_sac_u)

    df_rl = pd.DataFrame(rl_results)
    df_rl.to_csv(OUT_DIR / "rl_evaluation_table.csv", index=False)
    
    print(f"\nSaved RL evaluation results to {OUT_DIR / 'rl_evaluation_table.csv'}")


if __name__ == "__main__":
    train_and_evaluate()
