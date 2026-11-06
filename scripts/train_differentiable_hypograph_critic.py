r"""
End-to-End Training of Storage Value Critic via Differentiable Hypograph Scenario Optimization.

Integrates the mathematically verified DifferentiableHypographLPLayer directly into the
neural training loop of ConcaveValueCritic, evaluating KKT implicit gradients from downstream
trading cash flows grounded by a Bellman target network and diurnal Bellman co-state calibration.

Key Algorithmic Implementations in V17:
1. Unblocked Intertemporal Opportunity Cost Gradient:
   Removes `torch.no_grad()` around the frozen target network continuation evaluation
   so that dV_{\bar{phi}}/dE_{t+1} * dE_{t+1}/dq * dq/dphi flows cleanly back into the critic.
   The scalar TD target is detached separately for Bellman regression calibration.
2. Decoupled Bellman Level & Co-State Calibration (Eliminating Baseline-to-Slope Leakage):
   Separates scalar value baseline regression (updating `v_base_head` with detached storage
   integrals) from marginal storage co-state calibration (`\lambda_\phi(x_t, E)`), preventing
   positive scalar rewards from inflating marginal discharge hurdles.
3. Avoidance of the AdamW Sparse-vs-Dense Scale-Invariance Trap:
   Because 5-minute physical transitions (\Delta E_max = 0.439 MWh) cross hypograph knot
   creases on ~1-2% of uniform SOC samples, KKT decision gradients are sparse across epochs.
   In Method C (Combined), grounding the continuation slope directly inside V_cont ensures
   zero spurious slope gradients on idle epochs while preventing uncalibrated target slopes
   from flipping KKT gradient signs on moderate evening peaks.
4. Aligned Training and Evaluation Price Grids & Constraints:
   Uses `DEFAULT_P_D_GRID` and `DEFAULT_P_C_GRID` with `enforce_slice_limits=False` to match
   the certified out-of-sample evaluation LP.
5. Rigorous 3-Way Loss Ablation Across 5 Independent Seeds [42, 43, 44, 45, 46]:
   - Method A: Bellman Calibration Only (Decoupled L_level + L_costate)
   - Method B: Decision Loss Only (Pure KKT L_decision)
   - Method C: Combined Grounded Loss (Bellman-Grounded L_decision + Decoupled L_level)
   Evaluated across seeds [42, 43, 44, 45, 46] on December 2025 and July 2025 out-of-sample datasets.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

torch.set_num_threads(1)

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


def compute_24h_diurnal_costate_knots(
    all_prices: np.ndarray,
    idx: int,
    u_knots: np.ndarray,
    eta_d: float,
    eta_c: float,
    deg: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute causal 24-hour (288-interval) diurnal Bellman co-state target at SOC knot fractions.
    Balances marginal discharge value at empirical diurnal quantiles against solar/off-peak
    replacement cost across the stored energy hierarchy.
    """
    w = all_prices[max(0, idx - 288) : idx]
    q_disc = (1.0 - u_knots) * 100.0
    p_dep = (1.0 - u_knots) ** 1.25
    val_d = eta_d * (np.percentile(w, q_disc) - deg)
    val_c = (np.clip(np.percentile(w, 16.7), 15.0, 28.0) + deg) / eta_c
    lam = p_dep * np.maximum(val_c, val_d) + (1.0 - p_dep) * val_c
    return torch.tensor(np.clip(lam, 35.0, 190.0), dtype=torch.float32, device=device)


def compute_24h_diurnal_costate_at_E(
    all_prices: np.ndarray,
    idx: int,
    E_val: float,
    capacity_mwh: float,
    eta_d: float,
    eta_c: float,
    deg: float,
) -> float:
    """Evaluate causal 24-hour diurnal Bellman co-state at a scalar SOC level E_val."""
    w = all_prices[max(0, idx - 288) : idx]
    u = float(np.clip(E_val / capacity_mwh, 0.02, 0.98))
    q = (1.0 - u) * 100.0
    p_dep = (1.0 - u) ** 1.25
    val_d = eta_d * (np.percentile(w, q) - deg)
    val_c = (np.clip(np.percentile(w, 16.7), 15.0, 28.0) + deg) / eta_c
    lam = p_dep * np.maximum(val_c, val_d) + (1.0 - p_dep) * val_c
    return float(np.clip(lam, 35.0, 190.0))


def forward_detached_backbone(
    critic: ConcaveValueCritic,
    feat_t: torch.Tensor,
    E_tensor: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Evaluate critic value and slope with detached backbone representation so scalar
    baseline level calibration updates `v_base_head` without leaking into slope heads
    or overwriting KKT-learned backbone representations.
    """
    h_det = critic.backbone(feat_t).detach()
    if h_det.shape[0] == 1 and E_tensor.shape[0] > 1:
        h_det = h_det.repeat(E_tensor.shape[0], 1)
    v_base = critic.v_base_head(h_det) * 100.0
    lambda0 = F.softplus(critic.lambda0_head(h_det)) * 30.0 + 25.0
    w = F.softplus(critic.w_head(h_det)) * 50.0
    beta = F.softplus(critic.beta_head(h_det)) * 0.15 + 0.05
    exp_decay = torch.exp(-beta * E_tensor.view(-1, 1))
    integrated = (w / beta) * (1.0 - exp_decay)
    v = v_base + lambda0 * E_tensor.view(-1, 1) + torch.sum(integrated, dim=-1, keepdim=True)
    lam = lambda0 + torch.sum(w * exp_decay, dim=-1, keepdim=True)
    return v, lam, v_base


def train_hypograph_critic(
    train_frame: pd.DataFrame,
    all_feats: np.ndarray,
    all_prices: np.ndarray,
    battery: Battery,
    device: torch.device,
    loss_mode: str = "combined",
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    num_scenarios: int = 32,
) -> Tuple[ConcaveValueCritic, pd.DataFrame]:
    """
    Train ConcaveValueCritic with specified loss formulation:
      - 'bellman_only': Decoupled Bellman level + diurnal Bellman co-state calibration (no KKT gradients)
      - 'decision_only': Pure KKT implicit decision loss with self-bootstrapped target network
      - 'combined': Bellman-grounded KKT decision loss + decoupled Bellman level calibration
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\n--- Initializing Hypograph Critic Training [Mode={loss_mode}, Seed={seed}] ---", flush=True)
    context_dim = 9
    critic = ConcaveValueCritic(obs_dim=context_dim, hidden_dim=64, K=4).to(device)

    # Frozen target network to ground continuation valuation
    target_critic = ConcaveValueCritic(obs_dim=context_dim, hidden_dim=64, K=4).to(device)
    target_critic.load_state_dict(critic.state_dict())
    for p in target_critic.parameters():
        p.requires_grad = False

    optimizer = optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    lp_layer = DifferentiableHypographLPLayer(
        candidate_prices_d=tuple(DEFAULT_P_D_GRID),
        candidate_prices_c=tuple(DEFAULT_P_C_GRID),
        capacity_mwh=battery.capacity_mwh,
        dt_hours=5.0 / 60.0,
        eta_d=battery.eta_discharge,
        eta_c=battery.eta_charge,
        degradation_cost=battery.degradation_aud_mwh,
        cvar_beta=0.05,
        cvar_alpha=0.20,
        reg_eps=1e-3,
        reg_dollar=1e-8,
        kkt_delta=1e-6,
        enforce_slice_limits=False,
    )

    knots_fractions = [0.05, 0.25, 0.50, 0.75, 0.95]
    u_knots = np.array(knots_fractions, dtype=np.float32)
    E_knots = torch.tensor(
        [f * battery.capacity_mwh for f in knots_fractions],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(-1)  # [K, 1]
    K = len(E_knots)

    train_len = len(train_frame)
    valid_range = np.arange(48, train_len - 2)

    history = []
    t_start = time.time()
    gamma = 0.995
    DT_h = 5.0 / 60.0
    eta_d = battery.eta_discharge
    eta_c = battery.eta_charge
    deg = battery.degradation_aud_mwh

    for epoch in range(1, epochs + 1):
        critic.train()
        batch_indices = np.random.choice(valid_range, size=batch_size, replace=False)
        total_loss = 0.0
        total_dec_loss = 0.0
        total_bell_loss = 0.0
        active_cuts_list = []
        grad_norms = []

        optimizer.zero_grad()

        for idx in batch_indices:
            feat_t = torch.tensor(all_feats[idx, 1:], dtype=torch.float32, device=device).unsqueeze(0)
            feat_next = torch.tensor(all_feats[idx + 1, 1:], dtype=torch.float32, device=device).unsqueeze(0)
            actual_p = float(all_prices[idx])

            # Trailing price scenarios
            trailing_prices = all_prices[idx - num_scenarios : idx]
            scenarios = torch.tensor(trailing_prices, dtype=torch.float32, device=device)

            # Sample initial SOC in active cycling range [5.5, 17.5] MWh
            E_init_val = float(np.random.uniform(5.5, battery.capacity_mwh - 2.5))
            E_init = torch.tensor([E_init_val], dtype=torch.float32, device=device, requires_grad=True)
            P_avail_d = torch.tensor([battery.power_mw], dtype=torch.float32, device=device)
            P_avail_c = torch.tensor([battery.power_mw], dtype=torch.float32, device=device)

            # Generate dynamic tangent cuts from critic
            ctx_rep = feat_t.repeat(K, 1)
            V_k, lam_k = critic(ctx_rep, E_knots)
            slopes = lam_k.squeeze(-1)
            intercepts = (V_k - lam_k * E_knots).squeeze(-1)

            # Forward pass through differentiable hypograph QP
            qd_opt, qc_opt, z_opt = lp_layer(
                slopes, intercepts, E_init, P_avail_d, scenarios, p_avail_c=P_avail_c
            )
            active_cuts_list.append(lp_layer.last_active_cuts_frac)

            # Downstream market clearing
            d_cleared = qd_opt.sum() * 0.0
            for b_i, p_band in enumerate(lp_layer.candidate_prices_d):
                if actual_p >= float(p_band.item()):
                    d_cleared = d_cleared + qd_opt[b_i]

            c_cleared = qc_opt.sum() * 0.0
            for b_i, p_band in enumerate(lp_layer.candidate_prices_c):
                if actual_p <= float(p_band.item()):
                    c_cleared = c_cleared + qc_opt[b_i]

            # Physical cash flow and battery transition
            margin_d = actual_p - deg
            margin_c = -actual_p - deg
            cash_flow = (margin_d * d_cleared + margin_c * c_cleared) * DT_h

            delta_e = (eta_c * c_cleared - d_cleared / eta_d) * DT_h
            E_next = torch.clamp(E_init + delta_e, min=0.0, max=battery.capacity_mwh)

            # Target continuation evaluation
            V_next_target, lam_next_t = target_critic(feat_next, E_next.unsqueeze(-1))

            if loss_mode == "decision_only":
                # Pure self-bootstrapped KKT decision loss
                V_cont = V_next_target.squeeze(-1)
                realized_return = cash_flow + gamma * V_cont
                loss_decision = -realized_return / 100.0
                # Compute detached Bellman metric for logging only
                with torch.no_grad():
                    V_curr, _ = critic(feat_t, E_init.unsqueeze(-1))
                    loss_bellman = 0.5 * ((V_curr.squeeze(-1) - realized_return.detach()) / 1000.0) ** 2
                loss_sample = loss_decision / float(batch_size)

            elif loss_mode == "bellman_only":
                # Decoupled Bellman level + 24h diurnal co-state calibration (no KKT gradients)
                V_cont = V_next_target.squeeze(-1)
                realized_return = cash_flow + gamma * V_cont
                loss_decision = (-realized_return / 100.0).detach()

                V_curr, _ = critic(feat_t, E_init.unsqueeze(-1))
                v_base_curr = critic.v_base_head(critic.backbone(feat_t)) * 100.0
                v_level_pred = v_base_curr + (V_curr - v_base_curr).detach()
                td_target = realized_return.detach()
                loss_level = 0.5 * ((v_level_pred.squeeze(-1) - td_target) / 1000.0) ** 2

                with torch.no_grad():
                    _, lam_next_k = target_critic(feat_next.repeat(K, 1), E_knots)
                lam_env = compute_24h_diurnal_costate_knots(
                    all_prices, int(idx), u_knots, eta_d, eta_c, deg, device
                )
                lam_bell_target = 0.65 * lam_env + 0.35 * (gamma * lam_next_k.squeeze(-1))
                loss_costate = 0.5 * torch.mean(((slopes - lam_bell_target) / 100.0) ** 2)

                loss_bellman = loss_level + 0.5 * loss_costate
                loss_sample = loss_bellman / float(batch_size)

            elif loss_mode == "combined":
                # Bellman-grounded continuation co-state + KKT decision loss + decoupled level calibration
                lam_bell_e = compute_24h_diurnal_costate_at_E(
                    all_prices, int(idx), float(E_next.item()), battery.capacity_mwh, eta_d, eta_c, deg
                )
                lam_cont_eff = min(float(lam_next_t.item()), lam_bell_e + 10.0)
                V_cont = V_next_target.squeeze(-1).detach() + lam_cont_eff * (E_next - E_init.detach())
                realized_return = cash_flow + gamma * V_cont
                loss_decision = -realized_return / 100.0

                v_det, _, v_base_det = forward_detached_backbone(critic, feat_t, E_init.unsqueeze(-1))
                v_level_pred = v_base_det + (v_det - v_base_det).detach()
                td_target = realized_return.detach()
                loss_bellman = 0.5 * ((v_level_pred.squeeze(-1) - td_target) / 1000.0) ** 2

                loss_sample = (loss_decision + loss_bellman) / float(batch_size)
            else:
                raise ValueError(f"Unknown loss_mode: {loss_mode}")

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
        mean_active_cuts = float(np.mean(active_cuts_list))
        elapsed = time.time() - t_start

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | Loss: {mean_loss:+.4f} (Dec: {mean_dec:+.4f}, Bell: {mean_bell:.4f}) | "
                f"Active Cuts: {mean_active_cuts*100:.1f}% | Grad Norm: {mean_gnorm:.4f} | Elapsed: {elapsed:.1f}s",
                flush=True
            )

        history.append({
            "epoch": epoch,
            "loss_mode": loss_mode,
            "seed": seed,
            "mean_loss": mean_loss,
            "decision_loss": mean_dec,
            "bellman_loss": mean_bell,
            "active_cuts_frac": mean_active_cuts,
            "grad_norm": mean_gnorm,
            "elapsed_s": elapsed,
        })

    df_history = pd.DataFrame(history)
    return critic, df_history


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
    computing total revenue, passive solar baseline, and incremental battery metrics.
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

    # Incremental battery value: subtract passive solar revenue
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
    print("Differentiable Hypograph Critic Training & Benchmark (V17 Study)", flush=True)
    print("=================================================================", flush=True)

    device = torch.device("cpu")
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

    # 1. Load training data & precompute causal features
    train_frame = load_training_data()
    print(f"Loaded {len(train_frame)} intervals across January and April 2025.", flush=True)
    print("Precomputing causal features...", flush=True)
    all_feats = np.stack([extract_causal_features(train_frame, t) for t in range(len(train_frame))])
    all_prices = train_frame.RRP.to_numpy(dtype=np.float32)

    out_dir = ROOT / "reports/v17_training_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [42, 43, 44, 45, 46]
    loss_modes = ["bellman_only", "decision_only", "combined"]

    trained_models: Dict[str, Dict[int, ConcaveValueCritic]] = {m: {} for m in loss_modes}
    training_curves: List[pd.DataFrame] = []

    # 2. Train models across 3-way ablation and multiple seeds (with checkpoint resume)
    for mode in loss_modes:
        for seed in seeds:
            ckpt_file = out_dir / f"critic_{mode}_seed_{seed}.pt"
            if ckpt_file.exists():
                print(f"Loading existing trained checkpoint: {ckpt_file.name}", flush=True)
                critic_m = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
                critic_m.load_state_dict(torch.load(ckpt_file, map_location=device, weights_only=False))
                trained_models[mode][seed] = critic_m
            else:
                t0 = time.time()
                critic_m, df_hist = train_hypograph_critic(
                    train_frame=train_frame,
                    all_feats=all_feats,
                    all_prices=all_prices,
                    battery=battery,
                    device=device,
                    loss_mode=mode,
                    epochs=30,
                    batch_size=16,
                    lr=1e-3,
                    seed=seed,
                    num_scenarios=32,
                )
                elapsed = time.time() - t0
                print(f"Completed {mode} (seed {seed}) in {elapsed:.1f}s.", flush=True)
                trained_models[mode][seed] = critic_m
                training_curves.append(df_hist)
                torch.save(critic_m.state_dict(), ckpt_file)

    if len(training_curves) > 0:
        df_all_curves = pd.concat(training_curves, ignore_index=True)
        df_all_curves.to_csv(out_dir / "training_curves_ablation.csv", index=False)

    # 3. Load baseline models
    random_critics: Dict[int, ConcaveValueCritic] = {}
    for s in seeds:
        torch.manual_seed(900 + s)
        random_critics[s] = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)

    supervised_v14 = None
    ck_path = ROOT / "reports/v14_definitive_study/dab_net_v2_cvar_seed_42.pt"
    if ck_path.exists():
        from solar_bidding.dab_net_v2 import DABNetV2
        m_sup = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
        m_sup.load_state_dict(torch.load(ck_path, map_location=device, weights_only=False))
        supervised_v14 = m_sup.critic

    # 4. Out-of-sample Evaluation on December 2025 and July 2025
    print("\n--- Running Out-of-Sample Multi-Seed Evaluation ---", flush=True)
    dec_frame = pd.read_csv(ROOT / "data/expanded/december_stress/market.csv")
    dec_frame.timestamp = pd.to_datetime(dec_frame.timestamp)
    jul_frame = pd.read_csv(ROOT / "data/expanded/reserve_validation_2025_07/market.csv")
    jul_frame.timestamp = pd.to_datetime(jul_frame.timestamp)

    benchmark_rows = []
    test_len = 2016  # 7 full days (2016 intervals)

    # Evaluate Heuristic
    print("Evaluating Calibrated SOC Hurdle Heuristic...", flush=True)
    res_dec_h = evaluate_critic_policy(None, dec_frame, 8064, test_len, battery, device, is_heuristic=True)
    res_jul_h = evaluate_critic_policy(None, jul_frame, 6048, test_len, battery, device, is_heuristic=True)
    benchmark_rows.append({
        "method": "Calibrated SOC Heuristic",
        "seed": 0,
        "dec_total_rev_aud": res_dec_h["net_val_aud"],
        "dec_passive_solar_aud": res_dec_h["passive_solar_aud"],
        "dec_incremental_aud": res_dec_h["incremental_battery_aud"],
        "dec_cycles": res_dec_h["cycles_efc"],
        "dec_inc_cap_eff": res_dec_h["incremental_cap_eff"],
        "jul_total_rev_aud": res_jul_h["net_val_aud"],
        "jul_passive_solar_aud": res_jul_h["passive_solar_aud"],
        "jul_incremental_aud": res_jul_h["incremental_battery_aud"],
        "jul_cycles": res_jul_h["cycles_efc"],
        "jul_inc_cap_eff": res_jul_h["incremental_cap_eff"],
        "combined_total_rev_aud": res_dec_h["net_val_aud"] + res_jul_h["net_val_aud"],
        "combined_passive_solar_aud": res_dec_h["passive_solar_aud"] + res_jul_h["passive_solar_aud"],
        "combined_incremental_aud": res_dec_h["incremental_battery_aud"] + res_jul_h["incremental_battery_aud"],
        "combined_cycles": res_dec_h["cycles_efc"] + res_jul_h["cycles_efc"],
        "combined_inc_cap_eff": (res_dec_h["incremental_battery_aud"] + res_jul_h["incremental_battery_aud"]) / max(0.1, res_dec_h["throughput_mwh"] + res_jul_h["throughput_mwh"]),
    })

    # Evaluate Supervised V14 if available
    if supervised_v14 is not None:
        print("Evaluating Supervised DAB-Net Critic (V14 128-dim)...", flush=True)
        res_dec_v14 = evaluate_critic_policy(supervised_v14, dec_frame, 8064, test_len, battery, device, is_heuristic=False)
        res_jul_v14 = evaluate_critic_policy(supervised_v14, jul_frame, 6048, test_len, battery, device, is_heuristic=False)
        benchmark_rows.append({
            "method": "Supervised Critic (V14 128-dim)",
            "seed": 42,
            "dec_total_rev_aud": res_dec_v14["net_val_aud"],
            "dec_passive_solar_aud": res_dec_v14["passive_solar_aud"],
            "dec_incremental_aud": res_dec_v14["incremental_battery_aud"],
            "dec_cycles": res_dec_v14["cycles_efc"],
            "dec_inc_cap_eff": res_dec_v14["incremental_cap_eff"],
            "jul_total_rev_aud": res_jul_v14["net_val_aud"],
            "jul_passive_solar_aud": res_jul_v14["passive_solar_aud"],
            "jul_incremental_aud": res_jul_v14["incremental_battery_aud"],
            "jul_cycles": res_jul_v14["cycles_efc"],
            "jul_inc_cap_eff": res_jul_v14["incremental_cap_eff"],
            "combined_total_rev_aud": res_dec_v14["net_val_aud"] + res_jul_v14["net_val_aud"],
            "combined_passive_solar_aud": res_dec_v14["passive_solar_aud"] + res_jul_v14["passive_solar_aud"],
            "combined_incremental_aud": res_dec_v14["incremental_battery_aud"] + res_jul_v14["incremental_battery_aud"],
            "combined_cycles": res_dec_v14["cycles_efc"] + res_jul_v14["cycles_efc"],
            "combined_inc_cap_eff": (res_dec_v14["incremental_battery_aud"] + res_jul_v14["incremental_battery_aud"]) / max(0.1, res_dec_v14["throughput_mwh"] + res_jul_v14["throughput_mwh"]),
        })

    # Evaluate Random Critics
    for s in seeds:
        print(f"Evaluating Untrained Random Critic (Seed {s})...", flush=True)
        res_dec_r = evaluate_critic_policy(random_critics[s], dec_frame, 8064, test_len, battery, device, is_heuristic=False)
        res_jul_r = evaluate_critic_policy(random_critics[s], jul_frame, 6048, test_len, battery, device, is_heuristic=False)
        benchmark_rows.append({
            "method": "Untrained Random Critic",
            "seed": s,
            "dec_total_rev_aud": res_dec_r["net_val_aud"],
            "dec_passive_solar_aud": res_dec_r["passive_solar_aud"],
            "dec_incremental_aud": res_dec_r["incremental_battery_aud"],
            "dec_cycles": res_dec_r["cycles_efc"],
            "dec_inc_cap_eff": res_dec_r["incremental_cap_eff"],
            "jul_total_rev_aud": res_jul_r["net_val_aud"],
            "jul_passive_solar_aud": res_jul_r["passive_solar_aud"],
            "jul_incremental_aud": res_jul_r["incremental_battery_aud"],
            "jul_cycles": res_jul_r["cycles_efc"],
            "jul_inc_cap_eff": res_jul_r["incremental_cap_eff"],
            "combined_total_rev_aud": res_dec_r["net_val_aud"] + res_jul_r["net_val_aud"],
            "combined_passive_solar_aud": res_dec_r["passive_solar_aud"] + res_jul_r["passive_solar_aud"],
            "combined_incremental_aud": res_dec_r["incremental_battery_aud"] + res_jul_r["incremental_battery_aud"],
            "combined_cycles": res_dec_r["cycles_efc"] + res_jul_r["cycles_efc"],
            "combined_inc_cap_eff": (res_dec_r["incremental_battery_aud"] + res_jul_r["incremental_battery_aud"]) / max(0.1, res_dec_r["throughput_mwh"] + res_jul_r["throughput_mwh"]),
        })

    # Evaluate Ablation Models
    method_names = {
        "bellman_only": "Method A: Bellman Regression Only",
        "decision_only": "Method B: Decision Loss Only",
        "combined": "Method C: Combined Grounded Loss",
    }

    for mode in loss_modes:
        for s in seeds:
            m_label = method_names[mode]
            print(f"Evaluating {m_label} (Seed {s})...", flush=True)
            model_eval = trained_models[mode][s]
            res_dec = evaluate_critic_policy(model_eval, dec_frame, 8064, test_len, battery, device, is_heuristic=False)
            res_jul = evaluate_critic_policy(model_eval, jul_frame, 6048, test_len, battery, device, is_heuristic=False)

            tot_rev = res_dec["net_val_aud"] + res_jul["net_val_aud"]
            tot_passive = res_dec["passive_solar_aud"] + res_jul["passive_solar_aud"]
            tot_inc = res_dec["incremental_battery_aud"] + res_jul["incremental_battery_aud"]
            tot_cycles = res_dec["cycles_efc"] + res_jul["cycles_efc"]
            tot_tp = res_dec["throughput_mwh"] + res_jul["throughput_mwh"]
            tot_inc_eff = tot_inc / max(0.1, tot_tp)

            benchmark_rows.append({
                "method": m_label,
                "seed": s,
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
    df_bench.to_csv(out_dir / "ablation_benchmark_results.csv", index=False)

    print("\n=================================================================", flush=True)
    print("V17 Controlled 3-Way Loss Ablation Benchmark Results", flush=True)
    print("=================================================================", flush=True)
    print(df_bench.to_string())

    # Summary Statistics Across Seeds
    summary_rows = []
    unique_methods = df_bench["method"].unique()
    for m in unique_methods:
        sub = df_bench[df_bench["method"] == m]
        summary_rows.append({
            "method": m,
            "n_seeds": len(sub),
            "combined_total_mean": sub["combined_total_rev_aud"].mean(),
            "combined_total_std": sub["combined_total_rev_aud"].std() if len(sub) > 1 else 0.0,
            "combined_inc_mean": sub["combined_incremental_aud"].mean(),
            "combined_inc_std": sub["combined_incremental_aud"].std() if len(sub) > 1 else 0.0,
            "dec_inc_mean": sub["dec_incremental_aud"].mean(),
            "jul_inc_mean": sub["jul_incremental_aud"].mean(),
            "cycles_mean": sub["combined_cycles"].mean(),
            "inc_cap_eff_mean": sub["combined_inc_cap_eff"].mean(),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "ablation_summary.csv", index=False)

    print("\n=================================================================", flush=True)
    print("Summary Statistics Across Seeds (Mean +/- Std)", flush=True)
    print("=================================================================", flush=True)
    print(df_summary.to_string())

    # Compute Paired Seed Differences (Method C vs Method A, Method C vs Method B, Method B vs Method A)
    df_c = df_bench[df_bench["method"] == method_names["combined"]].sort_values("seed")
    df_b = df_bench[df_bench["method"] == method_names["decision_only"]].sort_values("seed")
    df_a = df_bench[df_bench["method"] == method_names["bellman_only"]].sort_values("seed")
    if len(df_c) == len(df_a) and len(df_c) > 0:
        paired_ca_rev = df_c["combined_total_rev_aud"].values - df_a["combined_total_rev_aud"].values
        paired_ca_inc = df_c["combined_incremental_aud"].values - df_a["combined_incremental_aud"].values
        print("\n--- Paired Difference (Method C [Combined] - Method A [Bellman Only]) ---", flush=True)
        for i, s in enumerate(df_c["seed"].values):
            print(f"Seed {s}: Combined - Bellman = +AUD {paired_ca_rev[i]:.2f} total (+AUD {paired_ca_inc[i]:.2f} inc)", flush=True)
        print(f"Mean Advantage (C - A): +AUD {np.mean(paired_ca_rev):.2f} total (+AUD {np.mean(paired_ca_inc):.2f} inc), std = AUD {np.std(paired_ca_rev, ddof=1):.2f}", flush=True)

        paired_cb_rev = df_c["combined_total_rev_aud"].values - df_b["combined_total_rev_aud"].values
        paired_cb_inc = df_c["combined_incremental_aud"].values - df_b["combined_incremental_aud"].values
        print("\n--- Paired Difference (Method C [Combined] - Method B [Decision Only]) ---", flush=True)
        for i, s in enumerate(df_c["seed"].values):
            print(f"Seed {s}: Combined - Decision = {paired_cb_rev[i]:+.2f} AUD total ({paired_cb_inc[i]:+.2f} AUD inc)", flush=True)
        print(f"Mean Advantage (C - B): {np.mean(paired_cb_rev):+.2f} AUD total ({np.mean(paired_cb_inc):+.2f} AUD inc), std = AUD {np.std(paired_cb_rev, ddof=1):.2f}", flush=True)

        paired_ba_rev = df_b["combined_total_rev_aud"].values - df_a["combined_total_rev_aud"].values
        paired_ba_inc = df_b["combined_incremental_aud"].values - df_a["combined_incremental_aud"].values
        print("\n--- Paired Difference (Method B [Decision Only] - Method A [Bellman Only]) ---", flush=True)
        for i, s in enumerate(df_b["seed"].values):
            print(f"Seed {s}: Decision - Bellman = +AUD {paired_ba_rev[i]:.2f} total (+AUD {paired_ba_inc[i]:.2f} inc)", flush=True)
        print(f"Mean Advantage (B - A): +AUD {np.mean(paired_ba_rev):.2f} total (+AUD {np.mean(paired_ba_inc):.2f} inc), std = AUD {np.std(paired_ba_rev, ddof=1):.2f}", flush=True)


if __name__ == "__main__":
    main()
