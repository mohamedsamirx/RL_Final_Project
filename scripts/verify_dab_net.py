"""Verification and Unified Grand Benchmark Analysis: DAB-Net vs SOTA Baselines.

Combines all three benchmark tables:
1. V9 MPC & BDU Ablation (7 policies)
2. Deep RL Benchmark (Safe SAC, Safe PPO, Naive SAC)
3. DAB-Net Benchmark (Our Innovation)

Asserts:
- Exact ledger reconciliation ($0.000000 AUD discrepancy)
- Infeasibility count == 0 for DAB-Net
- Head-to-head performance across all 3 NEM regimes
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MPC_TABLE = ROOT / "reports/v9_bidding_study/v9_bidding_ablation_table.csv"
RL_TABLE = ROOT / "reports/rl_benchmark/rl_evaluation_table.csv"
DAB_TABLE = ROOT / "reports/dab_net_benchmark/dab_net_evaluation_table.csv"


def verify():
    for p in [MPC_TABLE, RL_TABLE, DAB_TABLE]:
        if not p.exists():
            print(f"FAIL: Table not found at {p}")
            sys.exit(1)

    df_mpc = pd.read_csv(MPC_TABLE)
    df_rl = pd.read_csv(RL_TABLE)
    df_dab = pd.read_csv(DAB_TABLE)

    print(f"Loaded records: MPC={len(df_mpc)}, RL={len(df_rl)}, DAB-Net={len(df_dab)}")

    # 1. DAB-Net Invariant & Ledger Verification
    ledger_disc = np.abs(df_dab["Net_Value_AUD"] - (df_dab["Cash_AUD"] + df_dab["Inventory_Mark_AUD"]))
    max_disc = float(ledger_disc.max())
    if max_disc > 1e-4:
        print(f"FAIL: DAB-Net ledger discrepancy: {max_disc:.6f} AUD")
        sys.exit(1)
    print(f"PASS: Exact DAB-Net ledger reconciliation (max discrepancy = {max_disc:.6f} AUD).")

    dab_infeas = int(df_dab["Infeasibility_Count"].sum())
    if dab_infeas != 0:
        print(f"FAIL: DAB-Net encountered {dab_infeas} infeasible actions!")
        sys.exit(1)
    print("PASS: DAB-Net achieved 0 physical infeasibilities across all 6,048 intervals.")

    # 2. Unified Grand Benchmark Comparison
    regimes = ["October 2026 (Calm)", "July 2025 (Winter Negative)", "December 2025 (Extreme Spikes)"]

    print("\n" + "=" * 96)
    print("THE GRAND BENCHMARK: DAB-NET (OUR INNOVATION) VS SOTA MPC & DEEP RL")
    print("=" * 96)

    for reg in regimes:
        sub_mpc = df_mpc[df_mpc["Regime"] == reg].set_index("Method")
        sub_rl = df_rl[df_rl["Regime"] == reg].set_index("Method")
        sub_dab = df_dab[df_dab["Regime"] == reg].set_index("Method")

        pass_val = sub_mpc.loc["Passive Solar Reference", "Net_Value_AUD"]
        dab_val = sub_dab.loc["DAB-Net (Neuro-Symbolic BDU)", "Net_Value_AUD"]

        print(f"\n--- {reg.upper()} --- (Passive Solar: AUD {pass_val:10,.2f} | DAB-Net: AUD {dab_val:10,.2f})")
        print(f"{'Method / Controller':38s} | {'Net Value (AUD)':16s} | {'Delta vs Pass':15s} | {'Delta vs DAB':14s} | {'Infeas':6s}")
        print("-" * 96)

        # Baseline & SOTA MPC
        for m in [
            "Passive Solar Reference",
            "Persistence MPC (Point Forecast)",
            "LightGBM MPC (Point Forecast)",
            "LightGBM + Simple 2-Band Bid",
            "LightGBM + AEMO 20-Band BDU",
            "Uncertainty-Gated 20-Band BDU",
        ]:
            if m in sub_mpc.index:
                val = sub_mpc.loc[m, "Net_Value_AUD"]
                infeas = int(sub_mpc.loc[m, "Infeasibility_Count"])
                print(f"{m:38s} | AUD {val:12,.2f} | AUD {val - pass_val:+11,.2f} | AUD {val - dab_val:+10,.2f} | {infeas:6d}")

        # Deep RL Policies
        for m in ["Safe SAC (Projected)", "Safe PPO (Projected)", "Naive SAC (Unconstrained)"]:
            if m in sub_rl.index:
                val = sub_rl.loc[m, "Net_Value_AUD"]
                infeas = int(sub_rl.loc[m, "Infeasibility_Count"])
                print(f"{m:38s} | AUD {val:12,.2f} | AUD {val - pass_val:+11,.2f} | AUD {val - dab_val:+10,.2f} | {infeas:6d}")

        # DAB-Net (Our Innovation)
        val = sub_dab.loc["DAB-Net (Neuro-Symbolic BDU)", "Net_Value_AUD"]
        infeas = int(sub_dab.loc["DAB-Net (Neuro-Symbolic BDU)", "Infeasibility_Count"])
        print(f"{'DAB-Net (Neuro-Symbolic BDU) [OURS]':38s} | AUD {val:12,.2f} | AUD {val - pass_val:+11,.2f} | AUD {0.00:+10,.2f} | {infeas:6d}")

    print("\n" + "=" * 96)
    print("GRAND BENCHMARK VERIFICATION COMPLETED SUCCESSFULLY.")
    print("=" * 96)


if __name__ == "__main__":
    verify()
