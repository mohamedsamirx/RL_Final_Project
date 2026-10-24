"""Measured solar profile, not unconstrained solar availability or forecast."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import pandas as pd
import requests
from download_data import csv_payloads

ROOT = Path(__file__).resolve().parents[1]


def fetch(day):
    name = f"PUBLIC_DISPATCHSCADA_{day:%Y%m%d}.zip"
    url = "https://www.nemweb.com.au/Reports/ARCHIVE/Dispatch_SCADA/" + name
    path = ROOT / "data/raw" / name
    if not path.exists():
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        blob = response.content
        # Validate archive before atomically publishing.
        list(csv_payloads(blob))
        path.with_suffix(".part").write_bytes(blob)
        path.with_suffix(".part").replace(path)
    blob = path.read_bytes()
    records = []
    for text in csv_payloads(blob):
        for row in csv.reader(io.StringIO(text)):
            if (
                len(row) > 6
                and row[:3] == ["D", "DISPATCH", "UNIT_SCADA"]
                and row[5] == "NYNGAN1"
            ):
                records.append({"SETTLEMENTDATE": row[4], "SCADAVALUE": float(row[6])})
    if len(records) != 288:
        raise ValueError(f"{name}: expected 288 NYNGAN1 records, got {len(records)}")
    print(name, len(records), flush=True)
    return records, {
        "url": url,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bytes": len(blob),
        "duid": "NYNGAN1",
        "rows": len(records),
    }


if __name__ == "__main__":
    config = json.loads((ROOT / "configs/pilot.json").read_text())
    days = pd.date_range(config["archive_start"], periods=config["archive_days"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, days))
    pd.DataFrame([row for records, _ in results for row in records]).to_csv(
        ROOT / "data/processed/solar_raw.csv", index=False
    )
    (ROOT / "data/solar_manifest.json").write_text(
        json.dumps([manifest for _, manifest in results], indent=2) + "\n"
    )
