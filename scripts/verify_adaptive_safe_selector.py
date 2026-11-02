"""Verification script for Adaptive Safe Policy Improvement (SPI) Meta-Selector."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "reports/adaptive_safe_selector/adaptive_spi_table.csv"


def verify():
    print("=" * 60)
    print("VERIFYING ADAPTIVE SPI META-SELECTOR STUDY")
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
    
    # 3. SPI Safety Property in Calm Regime
    calm = df[df["Regime"] == "October 2026 (Calm)"]
    ridge_net = calm[calm["Method"] == "Ridge (Open-Loop Baseline)"]["Net_Value_AUD"].values[0]
    spi_pass_net = calm[calm["Method"] == "SPI Meta-Selector (Base: Passive)"]["Net_Value_AUD"].values[0]
    pass_net = calm[calm["Method"] == "Passive Solar Reference"]["Net_Value_AUD"].values[0]
    
    assert spi_pass_net > ridge_net + 5000.0, f"SPI failed to protect against Ridge deficit: ridge={ridge_net}, spi={spi_pass_net}"
    print(f"PASS: SPI Meta-Selector successfully protects against catastrophic baseline policy degradation in calm markets.")
    
    # 4. Spike Headroom Value
    spike = df[df["Regime"] == "December 2025 (Extreme Spikes)"]
    pass_net_spk = spike[spike["Method"] == "Passive Solar Reference"]["Net_Value_AUD"].values[0]
    spi_spk_net = spike[spike["Method"] == "SPI Meta-Selector + Spike Guard"]["Net_Value_AUD"].values[0]
    assert spi_spk_net > pass_net_spk + 20000.0, f"SPI Spike Guard failed to capture spike surplus: {spi_spk_net} vs {pass_net_spk}"
    print(f"PASS: SPI Meta-Selector + Spike Guard captures massive positive arbitrage surplus (+AUD {spi_spk_net - pass_net_spk:,.2f}) during extreme price spikes.")
    
    print("\n" + "=" * 60)
    print("ALL ADAPTIVE SPI VERIFICATION CHECKS PASSED (100% OK)")
    print("=" * 60)


if __name__ == "__main__":
    verify()
