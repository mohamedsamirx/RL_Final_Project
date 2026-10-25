"""Acquire exactly the locked periods, with strict coverage and source hashes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from download_fcas import monthly
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]


def main():
    config_path = ROOT / "configs/confirmatory_execution.json"
    c = json.loads(config_path.read_text())
    for w in c["windows"]:
        target = ROOT / "data/expanded" / w["name"]
        target.mkdir(parents=True, exist_ok=True)
        expected = pd.date_range(
            pd.Timestamp(w["start"]) + pd.Timedelta(minutes=5),
            periods=w["days"] * 288,
            freq="5min",
        )
        if (target / "market.csv").exists():
            frame = pd.read_csv(target / "market.csv")
            assert np.array_equal(
                pd.to_datetime(frame.timestamp).dt.tz_localize(None), expected
            )
            assert np.isfinite(
                frame[["RRP", "RAISE6SECRRP", "solar_mw"]].to_numpy()
            ).all()
            assert (target / "manifest.json").exists() and (
                target / "quality.json"
            ).exists()
            print(w["name"], "validated cached observations", flush=True)
            continue
        months = (expected - pd.Timedelta(minutes=5)).to_period("M").unique()
        jobs = [
            (month, table, c["region"], c["duid"])
            for month in months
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
                    "asset observations",
                    flush=True,
                )
        prices = pd.DataFrame(records["DISPATCHPRICE"])
        prices = prices[pd.to_datetime(prices.SETTLEMENTDATE).isin(expected)]
        solar = pd.DataFrame(records["DISPATCH_UNIT_SCADA"])
        solar = solar[pd.to_datetime(solar.SETTLEMENTDATE).isin(expected)].copy()
        solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
            "Etc/GMT-10"
        )
        frame = (
            clean_prices(prices)
            .drop(columns="solar_mw")
            .merge(
                solar[["timestamp", "SCADAVALUE"]],
                on="timestamp",
                how="left",
                validate="one_to_one",
            )
        )
        assert len(frame) == len(expected) and np.array_equal(
            frame.timestamp.dt.tz_localize(None), expected
        ), "Incomplete locked observations; never interpolate or change dates"
        assert np.isfinite(
            frame[["RRP", "RAISE6SECRRP", "SCADAVALUE"]].to_numpy()
        ).all()
        frame["solar_mw"] = (
            frame.SCADAVALUE.clip(lower=0) * c["solar_capacity_mw"] / 102
        )
        (target / "manifest.json").write_text(
            json.dumps(sorted(manifest, key=lambda r: r["url"]), indent=2) + "\n"
        )
        quality = dict(
            rows=len(frame),
            first=str(frame.timestamp.iloc[0]),
            last=str(frame.timestamp.iloc[-1]),
            missing_intervals=0,
            duplicate_intervals=0,
            price_interpolation_used=False,
            solar_interpolation_used=False,
            negative_scada_clipped=int((frame.SCADAVALUE < 0).sum()),
            config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
            vintage_note="Consolidated event-time observations; publication vintages not reconstructed. Test dates fixed before evaluation.",
        )
        (target / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
        frame.to_csv(target / "market.csv", index=False)
        print(w["name"], "validated", len(frame), "intervals", flush=True)


if __name__ == "__main__":
    main()
