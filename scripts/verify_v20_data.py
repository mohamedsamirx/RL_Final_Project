"""Verify the V20 data-provenance record against the local expanded CSVs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "reports/v20_data_provenance.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    record = json.loads(RECORD.read_text())
    failures = []
    for name, entry in record["datasets"].items():
        market = ROOT / entry["market_csv"]
        manifest = ROOT / entry["manifest"]
        quality = ROOT / entry["quality"]
        if not market.exists():
            failures.append(f"{name}: missing {market}")
            continue
        checks = {
            "market_sha256": (sha(market), entry["market_sha256"]),
            "manifest_sha256": (sha(manifest), entry["manifest_sha256"]),
            "quality_sha256": (sha(quality), entry["quality_sha256"]),
        }
        for key, (actual, expected) in checks.items():
            if actual != expected:
                failures.append(f"{name}: {key} mismatch ({actual} != {expected})")
        frame = pd.read_csv(market, usecols=["timestamp"])
        if len(frame) != entry["rows"]:
            failures.append(f"{name}: rows {len(frame)} != {entry['rows']}")
        if str(frame.timestamp.iloc[0]) != entry["first"]:
            failures.append(f"{name}: first timestamp mismatch")
        if str(frame.timestamp.iloc[-1]) != entry["last"]:
            failures.append(f"{name}: last timestamp mismatch")
        if not market.exists() or not manifest.exists() or not quality.exists():
            failures.append(f"{name}: missing provenance file")
    if failures:
        print("FAIL")
        for failure in failures:
            print(" -", failure)
        raise SystemExit(1)
    print("PASS: V20 data provenance verified for", ", ".join(record["datasets"]))


if __name__ == "__main__":
    main()
