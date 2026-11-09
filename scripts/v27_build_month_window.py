"""Build a V27 validation window from a consolidated monthly MMSDM archive.

Supports both the 2021-01..2024-07 DVD filename pattern and the 2024-08+
ARCHIVE pattern.  The output is a 2,304-row frame: 288 warm-up intervals plus
2,016 evaluation intervals (seven days).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import requests

from download_data import parse_prices
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]
WARMUP = 288
STEPS = 2016
ROWS = WARMUP + STEPS


def _month_parts(month: str) -> tuple[int, int]:
    year, mon = month.split("-")
    return int(year), int(mon)


def _urls(month: str, table: str) -> tuple[str, str]:
    year, mon = _month_parts(month)
    stamp = f"{year}{mon:02d}"
    base = (
        "https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/"
        f"{year}/MMSDM_{year}_{mon:02d}/MMSDM_Historical_Data_SQLLoader/DATA/"
    )
    if month <= "2024-07":
        name = f"PUBLIC_DVD_{table}_{stamp}010000.zip"
        kind = "consolidated_monthly_dvd"
    else:
        name = f"PUBLIC_ARCHIVE%23{table}%23FILE01%23{stamp}010000.zip"
        kind = "consolidated_monthly_archive"
    return base + name, kind


def _download(month: str, table: str) -> tuple[Path, dict]:
    url, kind = _urls(month, table)
    name = url.rsplit("/", 1)[-1].replace("#", "_")
    path = ROOT / "data/raw" / name
    if not path.exists():
        response = requests.get(url, timeout=180)
        response.raise_for_status()
        blob = response.content
        if not zipfile.is_zipfile(io.BytesIO(blob)):
            raise ValueError(f"not a zip: {url}")
        path.with_suffix(".part").write_bytes(blob)
        path.with_suffix(".part").replace(path)
    blob = path.read_bytes()
    return path, dict(
        table=table,
        month=month,
        url=url,
        file=str(path.relative_to(ROOT)),
        bytes=len(blob),
        sha256=hashlib.sha256(blob).hexdigest(),
        source_kind=kind,
    )


def _scada(path: Path, duid: str = "NYNGAN1") -> list[dict]:
    records = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".csv"):
                continue
            with archive.open(name) as stream:
                for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                    if (
                        len(row) > 6
                        and row[:3] == ["D", "DISPATCH", "UNIT_SCADA"]
                        and row[5] == duid
                    ):
                        records.append(
                            dict(SETTLEMENTDATE=row[4], SCADAVALUE=float(row[6]))
                        )
    return records


def build(
    month: str,
    name: str,
    eval_start: str,
    event: dict | None,
    region: str = "NSW1",
    duid: str = "NYNGAN1",
    allow_missing_solar: bool = False,
) -> dict:
    target = ROOT / "data/expanded/v27_events" / name
    price_path, price_manifest = _download(month, "DISPATCHPRICE")
    scada_path, scada_manifest = _download(month, "DISPATCH_UNIT_SCADA")
    prices = pd.DataFrame(parse_prices(price_path.read_bytes(), region))
    solar = pd.DataFrame(_scada(scada_path, duid))
    solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
        "Etc/GMT-10"
    )
    if solar.timestamp.duplicated().any():
        raise ValueError("duplicate solar timestamps")
    frame = clean_prices(prices).drop(columns="solar_mw").merge(
        solar[["timestamp", "SCADAVALUE"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    missing_solar = int(frame.SCADAVALUE.isna().sum())
    if missing_solar:
        if not allow_missing_solar:
            raise ValueError("missing solar telemetry")
        frame["SCADAVALUE"] = (
            frame.SCADAVALUE.interpolate(limit_direction="both").fillna(0.0)
        )
    frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * 20 / 102
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    start_ts = pd.Timestamp(eval_start, tz="Etc/GMT-10")
    first = start_ts - pd.Timedelta(minutes=5 * WARMUP)
    match = frame.index[frame.timestamp >= first]
    if not len(match):
        raise ValueError("window start not in data")
    start = int(match[0])
    window = frame.iloc[start : start + ROWS].reset_index(drop=True)
    if len(window) != ROWS:
        raise ValueError(f"expected {ROWS} rows, got {len(window)}")
    expected = pd.date_range(first, periods=ROWS, freq="5min", tz="Etc/GMT-10")
    mismatches = pd.DatetimeIndex(window.timestamp) != expected
    if mismatches.any():
        first_bad = int(mismatches.argmax())
        raise ValueError(
            f"non-contiguous window at row {first_bad}: "
            f"{window.timestamp.iloc[first_bad]} != {expected[first_bad]}"
        )
    target.mkdir(parents=True, exist_ok=True)
    window.to_csv(target / "market.csv", index=False)
    (target / "manifest.json").write_text(
        json.dumps([price_manifest, scada_manifest], indent=2) + "\n"
    )
    price = window.RRP.to_numpy(float)
    quality = dict(
        rows=len(window),
        first=str(window.timestamp.iloc[0]),
        last=str(window.timestamp.iloc[-1]),
        warmup_rows=WARMUP,
        eval_rows=STEPS,
        eval_start=str(window.timestamp.iloc[WARMUP]),
        eval_end=str(window.timestamp.iloc[-1]),
        months=[month],
        region=region,
        duid=duid,
        missing_solar_intervals=missing_solar,
        solar_interpolation="linear" if missing_solar else "none",
        negative_scada_clipped=int((window.SCADAVALUE < 0).sum()),
        event=event,
        eval_price=dict(
            n_5k=int((price >= 5000).sum()),
            n_15k=int((price >= 15000).sum()),
            max_price=float(price.max()),
            mean_price=float(price.mean()),
            pre24_mean=float(price[:WARMUP].mean()),
        ),
    )
    (target / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--eval-start", required=True)
    parser.add_argument("--event-date", default="")
    parser.add_argument("--episode-id", type=int, default=-1)
    parser.add_argument("--label", default="")
    parser.add_argument("--region", default="NSW1")
    parser.add_argument("--duid", default="NYNGAN1")
    parser.add_argument("--allow-missing-solar", action="store_true")
    args = parser.parse_args()
    event = None
    if args.event_date:
        event = dict(
            name=args.name,
            event_date=args.event_date,
            primary_episode_id=args.episode_id,
            type_label=args.label or "validation",
        )
    print(json.dumps(build(args.month, args.name, args.eval_start, event, args.region, args.duid, args.allow_missing_solar), indent=2))


if __name__ == "__main__":
    main()
