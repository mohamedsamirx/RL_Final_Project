"""Build the V20 data-provenance record for the stress and fresh windows."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v20_data_provenance.json"

DATASETS = {
    "october_recent": dict(
        acquisition="scripts/download_expanded.py via configs/expanded.json",
        instructions=[
            "Place the daily NEMWEB DispatchIS and Dispatch_SCADA archives in data/raw/",
            "Run: PYTHONPATH=src:scripts python scripts/download_expanded.py",
            "The resulting data/expanded/october_recent/market.csv must match the SHA256 below.",
        ],
    ),
    "inventory_june_2025": dict(
        acquisition="scripts/download_inventory_value.py",
        instructions=[
            "Acquire the June 2025 consolidated DISPATCHPRICE and DISPATCH_UNIT_SCADA archives.",
            "Run: PYTHONPATH=src:scripts python scripts/download_inventory_value.py",
            "The resulting data/expanded/inventory_june_2025/market.csv must match the SHA256 below.",
        ],
    ),
    "november_fresh_2026": dict(
        acquisition="scripts/download_v18_fresh.py",
        instructions=[
            "Run: PYTHONPATH=src:scripts python scripts/download_v18_fresh.py",
            "The fresh window spec is reports/v18_validation/fresh_window_spec.json.",
            "The resulting data/expanded/november_fresh_2026/market.csv must match the SHA256 below.",
        ],
    ),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    datasets = {}
    for name, meta in DATASETS.items():
        target = ROOT / "data/expanded" / name
        market = target / "market.csv"
        if not market.exists():
            raise FileNotFoundError(
                f"{market} is not present; follow the acquisition instructions first"
            )
        import pandas as pd

        frame = pd.read_csv(market, usecols=["timestamp"])
        manifest = target / "manifest.json"
        quality = target / "quality.json"
        manifest_data = json.loads(manifest.read_text())
        urls = [entry.get("url", "") for entry in manifest_data]
        datasets[name] = dict(
            market_csv=str(market.relative_to(ROOT)),
            market_sha256=sha(market),
            rows=int(len(frame)),
            first=str(frame.timestamp.iloc[0]),
            last=str(frame.timestamp.iloc[-1]),
            manifest=str(manifest.relative_to(ROOT)),
            manifest_sha256=sha(manifest),
            quality=str(quality.relative_to(ROOT)),
            quality_sha256=sha(quality),
            source_count=len(urls),
            source_urls=urls,
            acquisition=meta["acquisition"],
            instructions=meta["instructions"],
        )
    record = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),
        purpose=(
            "Reproducibility record for the V19/V20 stress and fresh windows. "
            "The expanded market CSVs are intentionally gitignored; the hashes "
            "and source manifests allow independent verification after acquisition."
        ),
        datasets=datasets,
        verification_command="PYTHONPATH=src:scripts python scripts/verify_v20_data.py",
        notes=[
            "No market CSV is committed to git.",
            "The source manifests and quality files are committed.",
            "Historical publication vintages are not reconstructed.",
        ],
    )
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(dict(output=str(OUT), datasets=list(datasets)), indent=2))


if __name__ == "__main__":
    main()
