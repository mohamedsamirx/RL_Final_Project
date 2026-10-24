"""Use the same independent audit on the full-month extension."""

from pathlib import Path
import verify_expanded

if __name__ == "__main__":
    verify_expanded.OUT = Path(__file__).resolve().parents[1] / "reports/full_months"
    verify_expanded.main()
