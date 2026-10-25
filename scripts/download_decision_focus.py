"""Acquire the frozen calibration/stress-study windows; reuse existing archive cache."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import csv
import io
import zipfile
from download_data import parse_prices
from download_expanded import acquire
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]


def repair_missing_prices(records, window, region, target):
    daily = pd.DataFrame(records)
    daily_time = pd.to_datetime(daily.SETTLEMENTDATE)
    valid = pd.to_numeric(daily.INTERVENTION) == 0
    expected = pd.date_range(
        pd.Timestamp(window["start"]) + pd.Timedelta(minutes=5),
        periods=window["days"] * 288,
        freq="5min",
    )
    missing = expected.difference(daily_time[valid])
    repairs = []
    provenance = []
    for month in sorted(set(missing.to_period("M"))):
        filename = f"PUBLIC_ARCHIVE_DISPATCHPRICE_{month.year}{month.month:02d}.zip"
        path = ROOT / "data/raw" / filename
        url = f"https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{month.year}/MMSDM_{month.year}_{month.month:02d}/MMSDM_Historical_Data_SQLLoader/DATA/PUBLIC_ARCHIVE%23DISPATCHPRICE%23FILE01%23{month.year}{month.month:02d}010000.zip"
        if not path.exists():
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            path.write_bytes(response.content)
        monthly = pd.DataFrame(parse_prices(path.read_bytes(), region))
        monthly = monthly[pd.to_numeric(monthly.INTERVENTION) == 0].copy()
        monthly["_time"] = pd.to_datetime(monthly.SETTLEMENTDATE)
        if monthly._time.duplicated().any():
            raise ValueError("Duplicate consolidated prices")
        original = daily[pd.to_numeric(daily.INTERVENTION) == 0].copy()
        original["_time"] = pd.to_datetime(original.SETTLEMENTDATE)
        overlap = original.merge(monthly, on="_time", suffixes=("_daily", "_monthly"))
        if not len(overlap):
            raise ValueError("No daily/monthly overlap available for concordance")
        maximum = 0.0
        for col in ["RRP", "RAISE6SECRRP"]:
            delta = np.abs(
                pd.to_numeric(overlap[col + "_daily"])
                - pd.to_numeric(overlap[col + "_monthly"])
            )
            maximum = max(maximum, float(delta.max()))
            if (delta > 1e-6).any():
                raise ValueError(
                    "Daily/monthly price revisions differ; manual resolution required"
                )
        needed = missing[missing.to_period("M") == month]
        filled = monthly[monthly._time.isin(needed)].copy()
        if len(filled) != len(needed):
            raise ValueError("Consolidated archive does not cover missing intervals")
        for row in filled.itertuples():
            repairs.append(
                {
                    "timestamp": str(row._asdict().get("_time", row.SETTLEMENTDATE)),
                    "RRP": row.RRP,
                    "RAISE6SECRRP": row.RAISE6SECRRP,
                    "source_url": url,
                }
            )
        daily = pd.concat([daily, filled.drop(columns="_time")], ignore_index=True)
        provenance.append(
            {
                "url": url,
                "file": str(path.relative_to(ROOT)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
                "selected_rows": len(filled),
                "repair_only": True,
                "compared_overlap_rows": len(overlap),
                "max_overlap_price_difference": maximum,
            }
        )
    if repairs:
        pd.DataFrame(repairs).to_csv(target / "price_repairs.csv", index=False)
    return daily, provenance, len(missing)


def repair_missing_solar(records, window, duid, target):
    solar = pd.DataFrame(records)
    stamp = pd.to_datetime(solar.SETTLEMENTDATE)
    expected = pd.date_range(
        pd.Timestamp(window["start"]) + pd.Timedelta(minutes=5),
        periods=window["days"] * 288,
        freq="5min",
    )
    missing = expected.difference(stamp)
    entries = []
    repair_rows = []
    for month in sorted(set(missing.to_period("M"))):
        path = (
            ROOT
            / "data/raw"
            / f"PUBLIC_ARCHIVE_DISPATCH_UNIT_SCADA_{month.year}{month.month:02d}.zip"
        )
        url = f"https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{month.year}/MMSDM_{month.year}_{month.month:02d}/MMSDM_Historical_Data_SQLLoader/DATA/PUBLIC_ARCHIVE%23DISPATCH_UNIT_SCADA%23FILE01%23{month.year}{month.month:02d}010000.zip"
        if not path.exists():
            with requests.get(url, timeout=(15, 90), stream=True) as response:
                response.raise_for_status()
                with path.with_suffix(".part").open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
            path.with_suffix(".part").replace(path)
        selected = []
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                headers = {}
                with archive.open(member) as raw:
                    for row in csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
                        if len(row) < 6:
                            continue
                        key = tuple(row[1:4])
                        if row[0] == "I":
                            headers[key] = row[4:]
                        elif (
                            row[0] == "D"
                            and row[1:3] == ["DISPATCH", "UNIT_SCADA"]
                            and row[5] == duid
                        ):
                            selected.append(dict(zip(headers[key], row[4:])))
        monthly = pd.DataFrame(selected)
        monthly["_time"] = pd.to_datetime(monthly.SETTLEMENTDATE)
        if monthly._time.duplicated().any():
            raise ValueError("Duplicate consolidated SCADA")
        original = solar.copy()
        original["_time"] = pd.to_datetime(original.SETTLEMENTDATE)
        overlap = original.merge(monthly, on="_time", suffixes=("_daily", "_monthly"))
        if not len(overlap):
            raise ValueError("No daily/monthly SCADA overlap")
        delta = np.abs(
            pd.to_numeric(overlap.SCADAVALUE_daily)
            - pd.to_numeric(overlap.SCADAVALUE_monthly)
        )
        if (delta > 1e-6).any():
            raise ValueError("Daily/monthly SCADA differ; manual resolution required")
        needed = missing[missing.to_period("M") == month]
        filled = monthly[monthly._time.isin(needed)].copy()
        if len(filled) != len(needed):
            raise ValueError("Consolidated SCADA does not cover missing rows")
        for row in filled.itertuples():
            repair_rows.append(
                {
                    "timestamp": row.SETTLEMENTDATE,
                    "SCADAVALUE": row.SCADAVALUE,
                    "DUID": duid,
                    "source_url": url,
                }
            )
        solar = pd.concat(
            [solar, filled[["SETTLEMENTDATE", "SCADAVALUE"]]], ignore_index=True
        )
        entries.append(
            {
                "url": url,
                "file": str(path.relative_to(ROOT)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
                "selected_rows": len(filled),
                "repair_only": True,
                "compared_overlap_rows": len(overlap),
                "max_overlap_scada_difference": float(delta.max()),
            }
        )
    if repair_rows:
        pd.DataFrame(repair_rows).to_csv(target / "solar_repairs.csv", index=False)
    solar["SCADAVALUE"] = pd.to_numeric(solar.SCADAVALUE, errors="raise")
    return solar, entries, len(missing)


def main():
    config = json.loads((ROOT / "configs/decision_focus.json").read_text())
    for window in config["windows"]:
        target = ROOT / "data/expanded" / window["name"]
        target.mkdir(parents=True, exist_ok=True)
        jobs = [
            (day, kind, config["region"], config["duid"])
            for day in pd.date_range(window["start"], periods=window["days"])
            for kind in ["prices", "solar"]
        ]
        records = {"prices": [], "solar": []}
        manifest = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(acquire, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                kind, rows, entry = future.result()
                records[kind].extend(rows)
                manifest.append(entry)
                if i % 14 == 0 or i == len(jobs):
                    print(window["name"], f"{i}/{len(jobs)} archives", flush=True)
        price_frame, repair_provenance, missing_count = repair_missing_prices(
            records["prices"], window, config["region"], target
        )
        manifest.extend(repair_provenance)
        frame = clean_prices(price_frame)
        solar, solar_provenance, missing_solar = repair_missing_solar(
            records["solar"], window, config["duid"], target
        )
        manifest.extend(solar_provenance)
        solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
            "Etc/GMT-10"
        )
        if solar.timestamp.duplicated().any():
            raise ValueError("Duplicate solar")
        frame = frame.drop(columns="solar_mw").merge(
            solar[["timestamp", "SCADAVALUE"]],
            on="timestamp",
            how="left",
            validate="one_to_one",
        )
        if (
            not np.isfinite(frame.SCADAVALUE).all()
            or len(frame) != window["days"] * 288
        ):
            raise ValueError("Invalid joined data")
        frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * 20 / 102
        frame.to_csv(target / "market.csv", index=False)
        (target / "manifest.json").write_text(
            json.dumps(sorted(manifest, key=lambda r: r["url"]), indent=2) + "\n"
        )
        (target / "quality.json").write_text(
            json.dumps(
                {
                    "rows": len(frame),
                    "first": str(frame.timestamp.iloc[0]),
                    "last": str(frame.timestamp.iloc[-1]),
                    "missing_intervals": 0,
                    "daily_archive_missing_before_repair": missing_count,
                    "consolidated_price_rows_recovered": missing_count,
                    "consolidated_solar_rows_recovered": missing_solar,
                    "solar_interpolation_used": False,
                    "price_interpolation_used": False,
                    "vintage_note": "Daily-archive gaps use exact consolidated MMSDM values after overlap concordance. Event-time causality assumes prior interval prices observable; publication vintage is not reconstructed.",
                    "duplicate_intervals": 0,
                    "negative_scada_clipped": int((frame.SCADAVALUE < 0).sum()),
                    "config_sha256": hashlib.sha256(
                        (ROOT / "configs/decision_focus.json").read_bytes()
                    ).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )
        print(window["name"], "validated", len(frame), "intervals", flush=True)


if __name__ == "__main__":
    main()
