"""Download bounded daily AEMO archives; retain exact bytes and SHA256 manifest."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]


def csv_payloads(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for name in archive.namelist():
            data = archive.read(name)
            if name.lower().endswith(".zip"):
                yield from csv_payloads(data)
            elif name.lower().endswith(".csv"):
                yield data.decode("utf-8-sig")


def parse_prices(blob, region):
    records = []
    for text in csv_payloads(blob):
        headers = {}
        for row in csv.reader(io.StringIO(text)):
            if len(row) < 5:
                continue
            key = tuple(row[1:4])
            if row[0] == "I":
                headers[key] = row[4:]
            elif row[0] == "D" and row[1:3] == ["DISPATCH", "PRICE"]:
                if key not in headers:
                    raise ValueError("Price data precedes schema")
                record = dict(zip(headers[key], row[4:]))
                if record["REGIONID"] == region:
                    records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.days <= 31:
        parser.error("Use 1–31 days per bounded download")
    config = json.loads((ROOT / "configs/pilot.json").read_text())
    records, manifest = [], []
    for day in pd.date_range(config["archive_start"], periods=args.days):
        name = f"PUBLIC_DISPATCHIS_{day:%Y%m%d}.zip"
        url = "https://www.nemweb.com.au/Reports/ARCHIVE/DispatchIS_Reports/" + name
        path = ROOT / "data/raw" / name
        if not path.exists():
            for attempt in range(3):
                try:
                    response = requests.get(url, timeout=90)
                    response.raise_for_status()
                    blob = response.content
                    if not zipfile.is_zipfile(io.BytesIO(blob)):
                        raise ValueError("Response is not a ZIP archive")
                    path.with_suffix(".part").write_bytes(blob)
                    path.with_suffix(".part").replace(path)
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        blob = path.read_bytes()
        rows = parse_prices(blob, config["region"])
        if not rows:
            raise ValueError(f"No prices in {name}")
        records.extend(rows)
        manifest.append(
            {
                "url": url,
                "file": str(path.relative_to(ROOT)),
                "sha256": hashlib.sha256(blob).hexdigest(),
                "bytes": len(blob),
                "region_rows": len(rows),
            }
        )
        print(name, len(rows), flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(ROOT / "data/processed/prices_raw.csv", index=False)
    (ROOT / "data/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
