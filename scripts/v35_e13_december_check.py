"""V35 E13: December 2026 prospective-window provenance check.

The window does not exist yet.  This script does not touch any market data; it
records the frozen window, the freeze date, a SHA-256 of the pre-registration
file, and the no-FWER/no-blind-holdout labels.  It is a provenance check, not an
experiment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "reports/v35"
PREREG = Path(__file__).resolve().parents[1] / "reports/v27/preregistration.md"


def main() -> None:
    text = PREREG.read_text()
    required = [
        "2026-12-01 00:05",
        "2026-12-07 24:00",
        "FROZEN: 2026-11-09",
        "The V26 test panel is reused",
    ]
    missing = [item for item in required if item not in text]
    if missing:
        raise SystemExit(f"pre-registration missing: {missing}")
    digest = hashlib.sha256(text.encode()).hexdigest()
    payload = dict(
        window="2026-12-01 00:05 through 2026-12-07 24:00 (Etc/GMT-10)",
        frozen="2026-11-09",
        preregistration_sha256=digest,
        data_available=False,
        reason="window is in the future; no AEMO archive data exists at check time",
        fwer_claim=False,
        panel_label="reused V26 test panel; December window is the only prospective test",
        note=(
            "No parameter, candidate, or rule may change after the freeze. This "
            "script only records provenance; it does not fetch or modify data."
        ),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v35_e13_december_check.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
