"""
Ablation Study: Hypograph Continuation Scenario LP With vs. Without Per-Band Capacity Limits.

Evaluates whether the performance uplift from Tier 4 ($278,140) to Continuation Hypograph LP
($317,102) is due to removing per-band capacity constraints or the nonlinear concave
continuation hypograph formulation.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from solar_bidding.model import Battery
from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.fcas import execute_joint
from solar_bidding.scenario_lp import (
    solve_hypograph_continuation_scenario_lp_bid,
    build_critic_scenario_lp_bid,
    build_sliced_linear_scenario_lp_bid,
    build_calibrated_heuristic_scenario_lp_bid,
)
from solar_bidding.dab_net import get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import DABNetV2


def evaluate_policy_clean(policy_fn, frame, start_idx, test_len, battery):
    DT = 5.0 / 60.0
    terminal = float(frame.RRP.iloc[:4032].median())
    rng = np.random.default_rng(1701)
    activation = (rng.uniform(size=test_len) < 0.010416666666666666).astype(float)
    energy = battery.initial_mwh
    rows = []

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
            rows.append(row)
            energy = row["energy_mwh"]
        except ValueError:
            rows.append(dict(
                charge_mw=0.0,
                discharge_mw=0.0,
                degradation_aud=0.0,
                reward_aud=0.0,
                energy_mwh=energy,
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

    return net_val, efc


def run_ablation():
    print("=== Starting Hypograph Per-Band Capacity Bounds Ablation Study ===", flush=True)
    device = torch.device("cpu")

    ck_path = Path("reports/v14_definitive_study/dab_net_v2_cvar_seed_42.pt")
    if not ck_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ck_path}")

    model = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    model.load_state_dict(ck)
    model.eval()
    critic = model.critic
    print(f"Loaded trained critic from {ck_path}", flush=True)

    base_battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )

    regimes = [
        ("December 2025 (Extreme Spikes)", "data/expanded/december_stress/market.csv", 8064, 2016),
        ("July 2025 (Winter Negative)", "data/expanded/reserve_validation_2025_07/market.csv", 6048, 2016),
    ]

    records = []

    for reg_name, path_str, start_idx, test_len in regimes:
        print(f"\n--- Regime: {reg_name} (2,016 intervals = 7 days) ---", flush=True)
        frame = pd.read_csv(path_str)
        frame.timestamp = pd.to_datetime(frame.timestamp)

        # 1. Hypograph LP Global Bounds (No per-band limit)
        rev_h_global, cyc_h_global = evaluate_policy_clean(
            lambda f, t, e, b, cap: solve_hypograph_continuation_scenario_lp_bid(
                f, t, e, b, cap, critic=critic, device=device, beta_cvar=0.05, enforce_slice_limits=False
            ),
            frame, start_idx, test_len, base_battery
        )
        print(f"  [1] Hypograph LP (Global bounds, no slice limits): Revenue = AUD {rev_h_global:,.2f}, Cycles = {cyc_h_global:.2f}")

        # 2. Hypograph LP Sliced Bounds (Per-band limit q_b <= Pmax / B)
        rev_h_sliced, cyc_h_sliced = evaluate_policy_clean(
            lambda f, t, e, b, cap: solve_hypograph_continuation_scenario_lp_bid(
                f, t, e, b, cap, critic=critic, device=device, beta_cvar=0.05, enforce_slice_limits=True
            ),
            frame, start_idx, test_len, base_battery
        )
        print(f"  [2] Hypograph LP (With per-band slice limits):     Revenue = AUD {rev_h_sliced:,.2f}, Cycles = {cyc_h_sliced:.2f}")

        # 3. Tier 4: Sliced Critic-Grounded LP
        rev_t4, cyc_t4 = evaluate_policy_clean(
            lambda f, t, e, b, cap: build_critic_scenario_lp_bid(
                f, t, e, b, cap, critic=critic, device=device, beta_cvar=0.05
            ),
            frame, start_idx, test_len, base_battery
        )
        print(f"  [3] Tier 4 (Sliced Critic LP):                     Revenue = AUD {rev_t4:,.2f}, Cycles = {cyc_t4:.2f}")

        # 4. Tier 2: Sliced Linear Scenario LP
        rev_t2, cyc_t2 = evaluate_policy_clean(
            lambda f, t, e, b, cap: build_sliced_linear_scenario_lp_bid(
                f, t, e, b, cap, terminal_val_aud_mwh=60.0, beta_cvar=0.05
            ),
            frame, start_idx, test_len, base_battery
        )
        print(f"  [4] Tier 2 (Sliced Linear LP):                     Revenue = AUD {rev_t2:,.2f}, Cycles = {cyc_t2:.2f}")

        # 5. Tier 3: Calibrated SOC Heuristic LP
        rev_t3, cyc_t3 = evaluate_policy_clean(
            lambda f, t, e, b, cap: build_calibrated_heuristic_scenario_lp_bid(
                f, t, e, b, cap, beta_cvar=0.05
            ),
            frame, start_idx, test_len, base_battery
        )
        print(f"  [5] Tier 3 (Calibrated Heuristic SOC LP):          Revenue = AUD {rev_t3:,.2f}, Cycles = {cyc_t3:.2f}")

        records.append({
            "regime": reg_name,
            "hypo_global_rev": rev_h_global,
            "hypo_global_cycles": cyc_h_global,
            "hypo_sliced_rev": rev_h_sliced,
            "hypo_sliced_cycles": cyc_h_sliced,
            "tier4_critic_rev": rev_t4,
            "tier4_critic_cycles": cyc_t4,
            "tier2_linear_rev": rev_t2,
            "tier2_linear_cycles": cyc_t2,
            "tier3_soc_rev": rev_t3,
            "tier3_soc_cycles": cyc_t3,
        })

    df = pd.DataFrame(records)
    out_path = Path("reports/v14_definitive_study/hypograph_slice_ablation.csv")
    df.to_csv(out_path, index=False)
    print("\n=== Ablation Summary Table ===")
    print(df.to_string())


if __name__ == "__main__":
    run_ablation()
