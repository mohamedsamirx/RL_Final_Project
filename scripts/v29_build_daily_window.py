"""V29: build a 7-day window from daily AEMO archives for an arbitrary region."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from solar_bidding.data import clean_prices
from download_expanded import acquire

ROOT = Path(__file__).resolve().parents[1]
WARMUP = 288
STEPS = 2016


def build(name: str, eval_start: str, region: str, duid: str) -> dict:
    target = ROOT / "data/expanded" / name
    first = pd.Timestamp(eval_start) - pd.Timedelta(days=1)
    days = pd.date_range(first, periods=8)
    jobs = [(day, kind, region, duid) for day in days for kind in ("prices", "solar")]
    records = {"prices": [], "solar": []}
    manifest = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for kind, rows, entry in pool.map(acquire, jobs):
            records[kind].extend(rows)
            manifest.append(entry)
    prices = clean_prices(pd.DataFrame(records["prices"])).drop(columns="solar_mw")
    solar = pd.DataFrame(records["solar"])
    solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
        "Etc/GMT-10"
    )
    frame = prices.merge(
        solar[["timestamp", "SCADAVALUE"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    expected = pd.date_range(
        first,
        periods=WARMUP + STEPS,
        freq="5min",
        tz="Etc/GMT-10",
    )
    frame = (
        frame.set_index("timestamp")
        .reindex(expected)
        .rename_axis("timestamp")
        .reset_index()
    )
    if frame.RRP.isna().any():
        raise ValueError("missing RRP intervals in the daily window")
    missing_solar = int(frame.SCADAVALUE.isna().sum())
    if missing_solar:
        frame["SCADAVALUE"] = (
            frame.SCADAVALUE.interpolate(limit_direction="both").fillna(0.0)
        )
    frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * 20 / 102
    target.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target / "market.csv", index=False)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    price = frame.RRP.to_numpy(float)
    quality = dict(
        rows=len(frame),
        first=str(frame.timestamp.iloc[0]),
        last=str(frame.timestamp.iloc[-1]),
        warmup_rows=WARMUP,
        eval_rows=STEPS,
        eval_start=eval_start,
        region=region,
        duid=duid,
        missing_solar_intervals=missing_solar,
        negative_scada_clipped=int((frame.SCADAVALUE < 0).sum()),
        event=dict(name=name, eval_start=eval_start, type_label="validation"),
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
    parser.add_argument("--name", required=True)
    parser.add_argument("--eval-start", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--duid", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.name, args.eval_start, args.region, args.duid), indent=2))


if __name__ == "__main__":
    main()
