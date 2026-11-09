"""V29: QLD1 scarcity catalog from cached monthly and daily AEMO archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from download_data import parse_prices

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "reports/v29"
REGION = "QLD1"


def _monthly_price_path(month: str) -> Path | None:
    year, mon = month.split("-")
    candidates = [
        RAW / f"PUBLIC_DVD_DISPATCHPRICE_{year}{mon}010000.zip",
        RAW / f"PUBLIC_DVD_DISPATCHPRICE_{year}{mon}.zip",
        RAW / f"PUBLIC_ARCHIVE_DISPATCHPRICE_{year}{mon}.zip",
        RAW / f"PUBLIC_ARCHIVE%23DISPATCHPRICE%23FILE01%23{year}{mon}010000.zip",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _monthly_frame(month: str) -> pd.DataFrame | None:
    path = _monthly_price_path(month)
    if path is None:
        return None
    records = parse_prices(path.read_bytes(), REGION)
    if not records:
        return None
    frame = pd.DataFrame(records)
    frame["timestamp"] = pd.to_datetime(frame.SETTLEMENTDATE).dt.tz_localize(
        "Etc/GMT-10"
    )
    frame["RRP"] = frame.RRP.astype(float)
    return frame[["timestamp", "RRP"]].drop_duplicates("timestamp").sort_values("timestamp")


def _daily_frame(path: Path) -> pd.DataFrame:
    records = parse_prices(path.read_bytes(), REGION)
    if not records:
        return pd.DataFrame(columns=["timestamp", "RRP"])
    frame = pd.DataFrame(records)
    frame["timestamp"] = pd.to_datetime(frame.SETTLEMENTDATE).dt.tz_localize(
        "Etc/GMT-10"
    )
    frame["RRP"] = frame.RRP.astype(float)
    return frame[["timestamp", "RRP"]].drop_duplicates("timestamp")


def _episodes(frame: pd.DataFrame, gap_min: int = 30) -> list[dict]:
    severe = frame[frame.RRP >= 5000.0].sort_values("timestamp")
    if severe.empty:
        return []
    groups = []
    current = [severe.iloc[0]]
    for row in severe.iloc[1:].itertuples(index=False):
        if (row.timestamp - current[-1].timestamp) <= pd.Timedelta(minutes=gap_min):
            current.append(row)
        else:
            groups.append(current)
            current = [row]
    groups.append(current)
    episodes = []
    for group in groups:
        prices = [float(row.RRP) for row in group]
        start = group[0].timestamp - pd.Timedelta(minutes=5)
        end = group[-1].timestamp
        episodes.append(
            dict(
                start=str(start),
                end=str(end),
                event_date=str(start.date()),
                duration_min=float((end - start).total_seconds() / 60.0),
                n_intervals=len(group),
                n_15k=int(sum(price >= 15000 for price in prices)),
                max_price=max(prices),
                mean_price=float(sum(prices) / len(prices)),
            )
        )
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="QLD1")
    parser.add_argument("--prefix", default="qld1")
    args = parser.parse_args()
    global REGION
    REGION = args.region
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    months = []
    for year in (2021, 2022, 2023, 2024, 2025):
        for mon in range(1, 13):
            month = f"{year}-{mon:02d}"
            frame = _monthly_frame(month)
            if frame is None:
                continue
            frames.append(frame)
            months.append(month)
    monthly = pd.concat(frames).drop_duplicates("timestamp").sort_values("timestamp")
    daily = []
    for path in sorted(RAW.glob("PUBLIC_DISPATCHIS_*.zip")):
        stamp = path.stem.rsplit("_", 1)[-1]
        try:
            day = pd.Timestamp(stamp)
        except ValueError:
            continue
        if day < pd.Timestamp("2025-11-01") or day > pd.Timestamp("2026-11-07"):
            continue
        frame = _daily_frame(path)
        if not frame.empty:
            daily.append(frame)
    daily_frame = (
        pd.concat(daily).drop_duplicates("timestamp").sort_values("timestamp")
        if daily
        else pd.DataFrame(columns=["timestamp", "RRP"])
    )
    panel = pd.concat([monthly, daily_frame]).drop_duplicates("timestamp")
    panel = panel.sort_values("timestamp").reset_index(drop=True)
    panel.to_parquet(OUT / f"{args.prefix}_prices_2021_2026.parquet", index=False)
    catalog = _episodes(panel)
    pd.DataFrame(catalog).to_csv(OUT / f"{args.prefix}_catalog.csv", index=False)
    payload = dict(
        region=REGION,
        monthly_months=months,
        monthly_rows=len(monthly),
        daily_files=len(daily),
        daily_rows=len(daily_frame),
        panel_rows=len(panel),
        episodes=len(catalog),
        severe_intervals=int((panel.RRP >= 5000).sum()),
        severe_15k_intervals=int((panel.RRP >= 15000).sum()),
        first=str(panel.timestamp.iloc[0]),
        last=str(panel.timestamp.iloc[-1]),
    )
    (OUT / f"{args.prefix}_catalog.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if catalog:
        frame = pd.DataFrame(catalog)
        print(frame.sort_values("event_date").tail(30).to_string(index=False))


if __name__ == "__main__":
    main()
