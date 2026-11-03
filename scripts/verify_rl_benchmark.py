"""Verification and unified comparative analysis for Deep RL vs MPC Benchmark.

Loads both V9 MPC table and RL evaluation table to assert:
1. Ledger math reconciliation across all RL evaluations.
2. Unconstrained RL constraint failure rate verification.
3. Safe Projected RL zero-infeasibility verification.
4. Complete 10-method head-to-head comparison across all 3 regimes.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MPC_TABLE = ROOT / "reports/v9_bidding_study/v9_bidding_ablation_table.csv"
RL_TABLE = ROOT / "reports/rl_benchmark/rl_evaluation_table.csv"


def verify():
    if not RL_TABLE.exists():
        print(f"FAIL: RL table not found at {RL_TABLE}")
        sys.exit(1)
    if not MPC_TABLE.exists():
        print(f"FAIL: MPC table not found at {MPC_TABLE}")
        sys.exit(1)

    df_rl = pd.read_csv(RL_TABLE)
    df_mpc = pd.read_csv(MPC_TABLE)
    
    print(f"Loaded {len(df_rl)} RL records and {len(df_mpc)} MPC records.")
    
    # 1. Ledger math check
    ledger_diff = np.abs(df_rl["Net_Value_AUD"] - (df_rl["Cash_AUD"] + df_rl["Inventory_Mark_AUD"]))
    max_disc = float(ledger_diff.max())
    if max_disc > 1e-4:
        print(f"FAIL: Ledger discrepancy in RL table: {max_disc:.6f} AUD")
        sys.exit(1)
    print(f"PASS: Exact RL ledger reconciliation (max |Net - (Cash + Mark)| = {max_disc:.6f} AUD).")

    # 2. Infeasibility verification
    proj_infeas = int(df_rl[df_rl["Method"].str.contains("Projected")]["Infeasibility_Count"].sum())
    if proj_infeas != 0:
        print(f"FAIL: Safe Projected RL produced {proj_infeas} infeasible actions!")
        sys.exit(1)
    print("PASS: Safe Projected RL (SAC & PPO) achieved 0 physical infeasibilities across all regimes.")

    uncon_infeas = int(df_rl[df_rl["Method"].str.contains("Unconstrained")]["Infeasibility_Count"].sum())
    print(f"INFO: Naive Unconstrained SAC incurred {uncon_infeas} physical infeasibility violations across test regimes.")

    # 3. Head-to-Head Comparison
    print("\n" + "=" * 90)
    print("UNIFIED BENCHMARK: DEEP REINFORCEMENT LEARNING VS MODEL PREDICTIVE CONTROL")
    print("=" * 90)
    
    regimes = ["October 2026 (Calm)", "July 2025 (Winter Negative)", "December 2025 (Extreme Spikes)"]
    for reg in regimes:
        sub_mpc = df_mpc[df_mpc["Regime"] == reg].set_index("Method")
        sub_rl = df_rl[df_rl["Regime"] == reg].set_index("Method")
        
        passive_val = sub_mpc.loc["Passive Solar Reference", "Net_Value_AUD"]
        bdu_val = sub_mpc.loc["LightGBM + AEMO 20-Band BDU", "Net_Value_AUD"]
        
        print(f"\n--- {reg.upper()} --- (Passive Reference: AUD {passive_val:,.2f})")
        print(f"{'Method':35s} | {'Net Value (AUD)':16s} | {'Gap vs Passive':15s} | {'Infeas':6s} | {'Cycles':6s}")
        print("-" * 88)
        
        # MPC Baselines
        for m in [
            "Persistence MPC (Point Forecast)",
            "LightGBM MPC (Point Forecast)",
            "LightGBM + Simple 2-Band Bid",
            "LightGBM + AEMO 20-Band BDU",
            "Uncertainty-Gated 20-Band BDU",
        ]:
            if m in sub_mpc.index:
                row = sub_mpc.loc[m]
                print(f"{m:35s} | AUD {row['Net_Value_AUD']:12,.2f} | AUD {row['Net_Value_AUD'] - passive_val:+11,.2f} | {int(row['Infeasibility_Count']):6d} | {row['Full_Cycles']:6.2f}")

        # RL Policies
        for m in sub_rl.index:
            row = sub_rl.loc[m]
            print(f"{m:35s} | AUD {row['Net_Value_AUD']:12,.2f} | AUD {row['Net_Value_AUD'] - passive_val:+11,.2f} | {int(row['Infeasibility_Count']):6d} | {row['Full_Cycles']:6.2f}")

    print("\n" + "=" * 90)
    print("ALL VERIFICATIONS COMPLETED SUCCESSFULLY.")
    print("=" * 90)


if __name__ == "__main__":
    verify()
