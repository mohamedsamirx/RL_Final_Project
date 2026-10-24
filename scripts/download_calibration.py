"""Acquire the frozen calibration/stress-study windows; reuse existing archive cache."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from download_expanded import acquire
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads((ROOT / "configs/calibration.json").read_text())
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
        frame = clean_prices(pd.DataFrame(records["prices"]))
        solar = pd.DataFrame(records["solar"])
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
                    "duplicate_intervals": 0,
                    "negative_scada_clipped": int((frame.SCADAVALUE < 0).sum()),
                    "config_sha256": hashlib.sha256(
                        (ROOT / "configs/calibration.json").read_bytes()
                    ).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )
        print(window["name"], "validated", len(frame), "intervals", flush=True)


if __name__ == "__main__":
    main()
