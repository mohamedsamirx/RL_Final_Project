"""Build the V26 strictly pre-February training panel.

Months: September, October, November, December 2024 and January 2025.
All data precede 2025-02-01.  Monthly MMSDM archives are the AEMO source.
Missing NYNGAN1 SCADA intervals are linearly interpolated and flagged; prices
are complete in the source archives.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from download_fcas import monthly
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data/expanded/v26_train_pre_feb_2025"
MONTHS = ["2024-09", "2024-10", "2024-11", "2024-12", "2025-01"]
REGION = "NSW1"
DUID = "NYNGAN1"
SOLAR_CAPACITY_MW = 20.0


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    jobs = [
        (pd.Period(month, freq="M"), table, REGION, DUID)
        for month in MONTHS
        for table in ("DISPATCHPRICE", "DISPATCH_UNIT_SCADA")
    ]
    records = {"DISPATCHPRICE": [], "DISPATCH_UNIT_SCADA": []}
    manifest = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for table, rows, entry in pool.map(monthly, jobs):
            records[table].extend(rows)
            manifest.append(entry)
            print(table, entry["file"], len(rows), flush=True)
    prices = pd.DataFrame(records["DISPATCHPRICE"])
    prices["SETTLEMENTDATE"] = pd.to_datetime(prices["SETTLEMENTDATE"])
    prices = prices[
        pd.to_numeric(prices["INTERVENTION"], errors="raise") == 0
    ].copy()
    prices = prices.sort_values("SETTLEMENTDATE").drop_duplicates("SETTLEMENTDATE")
    frame = clean_prices(prices).drop(columns="solar_mw")
    solar = pd.DataFrame(records["DISPATCH_UNIT_SCADA"])
    solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
        "Etc/GMT-10"
    )
    solar = solar.sort_values("timestamp").drop_duplicates("timestamp")
    frame = frame.merge(
        solar[["timestamp", "SCADAVALUE"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    missing_solar = int((~np.isfinite(frame.SCADAVALUE)).sum())
    frame["SCADAVALUE"] = frame.SCADAVALUE.interpolate(
        method="linear", limit_direction="both"
    )
    if not np.isfinite(frame[["RRP", "RAISE6SECRRP", "SCADAVALUE"]]).all().all():
        raise ValueError("Nonfinite price or solar after interpolation")
    frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * SOLAR_CAPACITY_MW / 102
    frame["panel_month"] = (
        pd.to_datetime(frame.timestamp) - pd.Timedelta(minutes=5)
    ).dt.strftime("%Y-%m")
    frame.to_csv(TARGET / "market.csv", index=False)

    valid_ranges = []
    for month, group in frame.groupby("panel_month", sort=False):
        positions = group.index.to_numpy()
        start = int(positions[0]) + 288
        end = int(positions[-1]) - 1
        valid_ranges.append([start, end, month])
    quality = dict(
        rows=len(frame),
        first=str(frame.timestamp.iloc[0]),
        last=str(frame.timestamp.iloc[-1]),
        months=MONTHS,
        region=REGION,
        duid=DUID,
        missing_solar_intervals=missing_solar,
        solar_interpolation="linear, both directions, flagged",
        price_rows=int(len(prices)),
        valid_ranges=valid_ranges,
        severe_5k_intervals=int((frame.RRP >= 5000).sum()),
        severe_15k_intervals=int((frame.RRP >= 15000).sum()),
        max_price=float(frame.RRP.max()),
        source="AEMO MMSDM consolidated monthly archives",
    )
    (TARGET / "manifest.json").write_text(
        json.dumps(sorted(manifest, key=lambda row: row["url"]), indent=2) + "\n"
    )
    (TARGET / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
