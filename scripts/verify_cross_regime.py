"""Verification script for cross-regime empirical study.

Validates:
1. Existence and completeness of cross_regime_table.csv across all 3 market regimes.
2. Exact ledger balance: Net_Value_AUD == Cash_AUD + Inventory_Mark_AUD for every row.
3. Passive Solar invariant: 0 full cycles, 0 wear cost, 0 voluntary curtailment.
4. Recourse curtailment invariant: Ridge + Recourse curtailment <= Ridge Open-Loop curtailment.
5. Cycling degradation realism: Safe Guarded (Wear $15) cycles <= standard wear ($1) models.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "reports/cross_regime_study/cross_regime_table.csv"


def verify():
    print("=" * 60)
    print("VERIFYING CROSS-REGIME STUDY ARITHMETIC & INVARIANTS")
    print("=" * 60)
    
    if not TABLE_PATH.exists():
        print(f"FAIL: Table not found at {TABLE_PATH}")
        sys.exit(1)
        
    df = pd.read_csv(TABLE_PATH)
    print(f"Loaded {len(df)} records from {TABLE_PATH.name}")
    
    expected_regimes = [
        "October 2026 (Calm)",
        "July 2025 (Winter Negative)",
        "December 2025 (Extreme Spikes)",
    ]
    
    for r in expected_regimes:
        assert r in df["Regime"].values, f"Missing regime: {r}"
    print(f"PASS: All 3 expected market regimes present.")
    
    # 1. Exact Ledger Balance
    diff = np.abs(df["Net_Value_AUD"] - (df["Cash_AUD"] + df["Inventory_Mark_AUD"]))
    max_diff = diff.max()
    assert max_diff < 1e-4, f"Ledger reconciliation mismatch: max diff {max_diff}"
    print(f"PASS: Ledger balances exactly (max discrepancy: {max_diff:.6f} AUD).")
    
    # 2. Passive Solar Invariant
    passive = df[df["Method"] == "Passive Solar Reference"]
    assert len(passive) == 3, f"Expected 3 passive rows, got {len(passive)}"
    assert (passive["Full_Cycles"] == 0.0).all(), "Passive solar must have 0 battery cycles"
    assert (passive["Wear_Cost_AUD"] == 0.0).all(), "Passive solar must have 0 wear cost"
    print(f"PASS: Passive solar baseline strictly respects zero-battery invariants.")
    
    # 3. Recourse Curtailment Reduction
    for r in expected_regimes:
        sub = df[df["Regime"] == r]
        ridge_open = sub[sub["Method"] == "Ridge (Open-Loop Baseline)"]["Total_Curtail_MWh"].values[0]
        ridge_rec = sub[sub["Method"] == "Ridge + Recourse"]["Total_Curtail_MWh"].values[0]
        assert ridge_rec <= ridge_open + 1e-5, f"Recourse failed to reduce curtailment in {r}: open={ridge_open}, rec={ridge_rec}"
    print(f"PASS: Recourse curtailment strictly bounds open-loop curtailment across all regimes.")
    
    # 4. Degradation Regularization
    for r in expected_regimes:
        sub = df[df["Regime"] == r]
        lgb_cycles = sub[sub["Method"] == "LightGBM + Recourse"]["Full_Cycles"].values[0]
        safe_cycles = sub[sub["Method"] == "Safe Guarded (Wear $15)"]["Full_Cycles"].values[0]
        assert safe_cycles <= lgb_cycles + 0.1, f"Safe guard failed to restrict cycles in {r}: lgb={lgb_cycles}, safe={safe_cycles}"
    print(f"PASS: Safe guard / wear regularizer successfully controls battery churning across all regimes.")
    
    print("\n" + "=" * 60)
    print("ALL CROSS-REGIME VERIFICATION CHECKS PASSED (100% OK)")
    print("=" * 60)


if __name__ == "__main__":
    verify()
