"""Acquire the new calendar block from consolidated AEMO MMSDM archives.

Daily DispatchIS archives no longer cover September 2025 at acquisition time.
Monthly consolidated observations are used explicitly; no vintage reconstruction.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import io
import json
import zipfile
import numpy as np
import pandas as pd
import requests
from download_data import parse_prices
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]


def monthly(job):
    month, table, region, duid = job
    filename = f"PUBLIC_ARCHIVE_{table}_{month.year}{month.month:02d}.zip"
    path = ROOT / "data/raw" / filename
    url = f"https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{month.year}/MMSDM_{month.year}_{month.month:02d}/MMSDM_Historical_Data_SQLLoader/DATA/PUBLIC_ARCHIVE%23{table}%23FILE01%23{month.year}{month.month:02d}010000.zip"
    if not path.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.with_suffix(".part").write_bytes(response.content)
        path.with_suffix(".part").replace(path)
    if table == "DISPATCHPRICE":
        records = parse_prices(path.read_bytes(), region)
    else:
        records = []
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.lower().endswith(".csv"):
                    continue
                with archive.open(name) as stream:
                    for row in csv.reader(
                        io.TextIOWrapper(stream, encoding="utf-8-sig")
                    ):
                        if (
                            len(row) > 6
                            and row[:3] == ["D", "DISPATCH", "UNIT_SCADA"]
                            and row[5] == duid
                        ):
                            records.append(
                                dict(SETTLEMENTDATE=row[4], SCADAVALUE=float(row[6]))
                            )
    return (
        table,
        records,
        dict(
            url=url,
            file=str(path.relative_to(ROOT)),
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source_kind="consolidated_monthly",
        ),
    )


def main():
    source = ROOT / "configs/fcas.json"
    c = json.loads(source.read_text())
    for w in c["windows"]:
        target = ROOT / "data/expanded" / w["name"]
        if (target / "market.csv").exists():
            cached = pd.read_csv(target / "market.csv")
            expected_cache = pd.date_range(
                pd.Timestamp(w["start"]) + pd.Timedelta(minutes=5),
                periods=w["days"] * 288,
                freq="5min",
            )
            if len(cached) != len(expected_cache) or not np.array_equal(
                pd.to_datetime(cached.timestamp).dt.tz_localize(None), expected_cache
            ):
                raise ValueError("Cached data dates differ from requested window")
            if not np.isfinite(
                cached[["RRP", "RAISE6SECRRP", "solar_mw"]].to_numpy()
            ).all():
                raise ValueError("Nonfinite cached signals")
            if (
                not (target / "manifest.json").exists()
                or not (target / "quality.json").exists()
            ):
                raise ValueError("Incomplete cached provenance")
            print(w["name"], "validated cached dataset", flush=True)
            continue
        target.mkdir(parents=True, exist_ok=True)
        start = pd.Timestamp(w["start"])
        expected = pd.date_range(
            start + pd.Timedelta(minutes=5), periods=w["days"] * 288, freq="5min"
        )
        months = expected.to_period("M").unique()
        jobs = [
            (m, table, c["region"], c["duid"])
            for m in months
            for table in ["DISPATCHPRICE", "DISPATCH_UNIT_SCADA"]
        ]
        records = {"DISPATCHPRICE": [], "DISPATCH_UNIT_SCADA": []}
        manifest = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for table, rows, entry in pool.map(monthly, jobs):
                records[table].extend(rows)
                manifest.append(entry)
                print(
                    w["name"],
                    entry["file"],
                    len(rows),
                    "selected-asset rows",
                    flush=True,
                )
        prices = pd.DataFrame(records["DISPATCHPRICE"])
        prices = prices[pd.to_datetime(prices.SETTLEMENTDATE).isin(expected)].copy()
        solar = pd.DataFrame(records["DISPATCH_UNIT_SCADA"])
        solar = solar[pd.to_datetime(solar.SETTLEMENTDATE).isin(expected)].copy()
        solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
            "Etc/GMT-10"
        )
        f = (
            clean_prices(prices)
            .drop(columns="solar_mw")
            .merge(
                solar[["timestamp", "SCADAVALUE"]],
                on="timestamp",
                how="left",
                validate="one_to_one",
            )
        )
        if (
            len(f) != w["days"] * 288
            or not np.isfinite(f.SCADAVALUE).all()
            or not np.array_equal(f.timestamp.dt.tz_localize(None), expected)
        ):
            raise ValueError("Incomplete FCAS dataset")
        f["solar_mw"] = f.SCADAVALUE.clip(lower=0) * c["solar_capacity_mw"] / 102
        f.to_csv(target / "market.csv", index=False)
        (target / "manifest.json").write_text(
            json.dumps(sorted(manifest, key=lambda x: x["url"]), indent=2) + "\n"
        )
        quality = {
            "rows": len(f),
            "first": str(f.timestamp.iloc[0]),
            "last": str(f.timestamp.iloc[-1]),
            "missing_intervals": 0,
            "negative_scada_clipped": int((f.SCADAVALUE < 0).sum()),
            "price_interpolation_used": False,
            "solar_interpolation_used": False,
            "config_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_kind": "consolidated_monthly",
            "vintage_note": "event-time observations; contemporaneous publication vintages not reconstructed; daily archive retention excluded these dates",
        }
        (target / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
        print(w["name"], "validated", len(f), "intervals", flush=True)


if __name__ == "__main__":
    main()
