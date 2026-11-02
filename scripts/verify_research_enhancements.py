"""Independent numerical verifier for method enhancements study."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/research_enhancements"


def verify_arithmetic():
    csv_file = OUT_DIR / "comparison_table.csv"
    assert csv_file.exists(), f"Missing file: {csv_file}"
    df = pd.read_csv(csv_file)
    assert len(df) >= 7, f"Expected at least 7 experiments, got {len(df)}"
    
    for idx, row in df.iterrows():
        # Reconcile net value = cash + mark
        reconciled_net = row["Cash_AUD"] + row["Inventory_Mark_AUD"]
        assert abs(row["Net_Value_AUD"] - reconciled_net) < 1e-6, (
            f"Arithmetic mismatch on {row['Method']}: net={row['Net_Value_AUD']}, sum={reconciled_net}"
        )
        
        # Check that extra curtailment is non-negative and <= total curtailment
        assert row["Extra_Curtail_MWh"] >= -1e-6, f"Negative extra curtailment on {row['Method']}"
        assert row["Total_Curtail_MWh"] >= row["Extra_Curtail_MWh"] - 1e-6, (
            f"Extra curtailment exceeds total on {row['Method']}"
        )
        
        # Check cycles are non-negative
        assert row["Full_Cycles"] >= 0, f"Negative full cycles on {row['Method']}"

    print(f"Verified arithmetic on all {len(df)} methods.")


def verify_manifest():
    json_file = OUT_DIR / "summary.json"
    assert json_file.exists(), f"Missing file: {json_file}"
    data = json.loads(json_file.read_text())
    assert isinstance(data, list) and len(data) >= 7
    print(f"Verified manifest JSON ({len(data)} entries).")


def main():
    print("Running independent verification of research enhancements...")
    verify_arithmetic()
    verify_manifest()
    
    verification_record = {
        "status": "PASSED",
        "verified_file": str(OUT_DIR / "comparison_table.csv"),
        "checks": [
            "net_value_reconciliation",
            "curtailment_bounds",
            "cycle_nonnegativity",
            "json_manifest_integrity"
        ]
    }
    (OUT_DIR / "verification.json").write_text(json.dumps(verification_record, indent=2) + "\n")
    print("Verification successfully passed! Wrote verification.json.")


if __name__ == "__main__":
    main()
