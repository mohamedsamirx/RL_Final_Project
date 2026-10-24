"""Acquire predeclared historical windows without replacing pilot artifacts."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import pandas as pd
import requests

from download_data import csv_payloads, parse_prices
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]


def acquire(job):
    day, kind, region, duid = job
    prefix, directory = (
        ("PUBLIC_DISPATCHIS", "DispatchIS_Reports")
        if kind == "prices"
        else ("PUBLIC_DISPATCHSCADA", "Dispatch_SCADA")
    )
    name = f"{prefix}_{day:%Y%m%d}.zip"
    url = f"https://www.nemweb.com.au/Reports/ARCHIVE/{directory}/{name}"
    path = ROOT / "data/raw" / name
    if not path.exists():
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=(15, 90))
                response.raise_for_status()
                blob = response.content
                if not zipfile.is_zipfile(io.BytesIO(blob)):
                    raise ValueError(f"Not ZIP: {url}")
                path.with_suffix(".part").write_bytes(blob)
                path.with_suffix(".part").replace(path)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    blob = path.read_bytes()
    if kind == "prices":
        rows = parse_prices(blob, region)
    else:
        rows = []
        for text in csv_payloads(blob):
            for row in csv.reader(io.StringIO(text)):
                if (
                    len(row) > 6
                    and row[:3] == ["D", "DISPATCH", "UNIT_SCADA"]
                    and row[5] == duid
                ):
                    rows.append({"SETTLEMENTDATE": row[4], "SCADAVALUE": float(row[6])})
    if not rows:
        raise ValueError(f"No selected records: {url}")
    return (
        kind,
        rows,
        {
            "url": url,
            "file": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "bytes": len(blob),
            "selected_rows": len(rows),
        },
    )


def main():
    config = json.loads((ROOT / "configs/expanded.json").read_text())
    out = ROOT / "data/expanded"
    out.mkdir(exist_ok=True)
    for window in config["windows"]:
        target = out / window["name"]
        target.mkdir(exist_ok=True)
        jobs = [
            (day, kind, config["region"], config["duid"])
            for day in pd.date_range(window["start"], periods=window["days"])
            for kind in ["prices", "solar"]
        ]
        records = {"prices": [], "solar": []}
        manifest = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(acquire, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), 1):
                kind, rows, entry = future.result()
                records[kind].extend(rows)
                manifest.append(entry)
                if index % 8 == 0 or index == len(jobs):
                    print(window["name"], f"{index}/{len(jobs)} archives", flush=True)
        frame = clean_prices(pd.DataFrame(records["prices"]))
        solar = pd.DataFrame(records["solar"])
        solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
            "Etc/GMT-10"
        )
        if solar.timestamp.duplicated().any():
            raise ValueError("Duplicate solar timestamps")
        frame = frame.drop(columns="solar_mw").merge(
            solar[["timestamp", "SCADAVALUE"]],
            on="timestamp",
            how="left",
            validate="one_to_one",
        )
        if frame.SCADAVALUE.isna().any():
            raise ValueError("Missing solar telemetry")
        if len(frame) != window["days"] * 288:
            raise ValueError("Unexpected interval count")
        frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * 20 / 102
        frame.to_csv(target / "market.csv", index=False)
        (target / "manifest.json").write_text(
            json.dumps(sorted(manifest, key=lambda x: x["url"]), indent=2) + "\n"
        )
        quality = {
            "rows": len(frame),
            "start": str(frame.timestamp.iloc[0]),
            "end": str(frame.timestamp.iloc[-1]),
            "missing_intervals": 0,
            "duplicates": 0,
            "negative_scada_clipped": int((frame.SCADAVALUE < 0).sum()),
            "config_sha256": hashlib.sha256(
                (ROOT / "configs/expanded.json").read_bytes()
            ).hexdigest(),
        }
        (target / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
        print(window["name"], "validated", len(frame), "intervals", flush=True)


if __name__ == "__main__":
    main()
