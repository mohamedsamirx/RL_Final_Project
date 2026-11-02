"""Independent verification for Distributionally Robust SPI and BDU Bidding Study."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "reports/distributionally_robust_study/bdu_dr_spi_table.csv"


def verify():
    print("=" * 60)
    print("VERIFYING BDU & DISTRIBUTIONALLY ROBUST SPI STUDY")
    print("=" * 60)
    
    if not TABLE_PATH.exists():
        raise FileNotFoundError(f"Missing {TABLE_PATH}")
        
    df = pd.read_csv(TABLE_PATH)
    print(f"Loaded {len(df)} records from {TABLE_PATH.name}")
    
    # 1. Check all 3 regimes present
    regimes = set(df.Regime.unique())
    expected_regimes = {"October 2026 (Calm)", "July 2025 (Winter Negative)", "December 2025 (Extreme Spikes)"}
    assert regimes == expected_regimes, f"Regime mismatch: {regimes} != {expected_regimes}"
    print("PASS: All 3 expected market regimes present.")
    
    # 2. Check all 7 methods per regime
    methods = set(df.Method.unique())
    expected_methods = {
        "Passive Solar Reference",
        "Persistence + Recourse",
        "Standard LightGBM + Recourse",
        "Quantile EV-LGBM + Recourse",
        "Standard SPI Meta-Selector",
        "Distributionally Robust SPI",
        "AEMO IESS BDU DR-SPI (20-Band)",
    }
    assert methods == expected_methods, f"Method mismatch: {methods} != {expected_methods}"
    assert len(df) == 21, f"Expected 21 records, found {len(df)}"
    print("PASS: All 7 methods present across all 3 regimes (21 records total).")
    
    # 3. Exact Accounting & Ledger Balance
    # Net_Value = Cash + Inventory_Mark
    discrepancy = np.abs(df.Net_Value_AUD - (df.Cash_AUD + df.Inventory_Mark_AUD))
    max_disc = float(discrepancy.max())
    assert max_disc < 1e-4, f"Ledger discrepancy detected: {max_disc:.6f} AUD"
    print(f"PASS: Ledger balances exactly (max discrepancy: {max_disc:.6f} AUD).")
    
    # 4. Check Passive Solar baseline invariants
    passive_rows = df[df.Method == "Passive Solar Reference"]
    for _, row in passive_rows.iterrows():
        assert abs(row.Inventory_Mark_AUD) < 1e-5, f"Passive inventory mark non-zero: {row.Inventory_Mark_AUD}"
        assert abs(row.Full_Cycles) < 1e-5, f"Passive cycling non-zero: {row.Full_Cycles}"
        assert abs(row.Wear_Cost_AUD) < 1e-5, f"Passive wear cost non-zero: {row.Wear_Cost_AUD}"
        assert abs(row.Gap_vs_Passive_AUD) < 1e-5, f"Passive gap non-zero: {row.Gap_vs_Passive_AUD}"
    print("PASS: Passive solar baseline strictly respects zero-battery invariants.")
    
    # 5. Check BDU physical feasibility
    bdu_rows = df[df.Method == "AEMO IESS BDU DR-SPI (20-Band)"]
    for _, row in bdu_rows.iterrows():
        assert row.BDU_Infeasibility_Count == 0, f"BDU infeasibility violations in {row.Regime}: {row.BDU_Infeasibility_Count}"
    print("PASS: AEMO IESS 20-band BDU bid curves cleared with zero physical infeasibilities.")
    
    # 6. Safety check: In Calm regime, SPI must not suffer severe degradation
    calm_bdu = df[(df.Regime == "October 2026 (Calm)") & (df.Method == "AEMO IESS BDU DR-SPI (20-Band)")].iloc[0]
    assert calm_bdu.Net_Value_AUD > 53000.0, f"Calm DR-SPI return degraded: {calm_bdu.Net_Value_AUD}"
    print(f"PASS: Calm DR-SPI safely gated trading (earned AUD {calm_bdu.Net_Value_AUD:,.2f}).")
    
    # 7. Spike Performance: In December 2025, DR-SPI must capture massive positive return
    spike_dr = df[(df.Regime == "December 2025 (Extreme Spikes)") & (df.Method == "Distributionally Robust SPI")].iloc[0]
    assert spike_dr.Gap_vs_Passive_AUD > 30000.0, f"Spike DR-SPI failed to capture return: {spike_dr.Gap_vs_Passive_AUD}"
    print(f"PASS: December 2025 DR-SPI captured massive surplus (+AUD {spike_dr.Gap_vs_Passive_AUD:,.2f} over passive).")

    print("\n" + "=" * 60)
    print("ALL BDU & DR-SPI VERIFICATION CHECKS PASSED (100% OK)")
    print("=" * 60)


if __name__ == "__main__":
    verify()
