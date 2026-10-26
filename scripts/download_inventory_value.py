"""Acquire only the prelocked inventory-value windows, with exact coverage."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import numpy as np
import pandas as pd
from download_fcas import monthly
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "configs/inventory_value.json"
    c = json.loads(path.read_text())
    lock = json.loads((ROOT / "reports/inventory_value/design_lock.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == lock["config_sha256"]
    assert hashlib.sha256((ROOT / "docs/inventory_value_protocol.md").read_bytes()).hexdigest() == lock["protocol_sha256"]
    for w in c["windows"]:
        target = ROOT / "data/expanded" / w["name"]
        target.mkdir(exist_ok=True)
        expected = pd.date_range(pd.Timestamp(w["start"])+pd.Timedelta(minutes=5), periods=w["days"]*288, freq="5min")
        if (target / "market.csv").exists():
            x = pd.read_csv(target / "market.csv")
            assert np.array_equal(pd.to_datetime(x.timestamp).dt.tz_localize(None), expected)
            assert (target / "manifest.json").exists() and (target / "quality.json").exists()
            continue
        months = (expected-pd.Timedelta(minutes=5)).to_period("M").unique()
        jobs = [(m, table, c["region"], c["duid"]) for m in months for table in ["DISPATCHPRICE", "DISPATCH_UNIT_SCADA"]]
        records, manifest = {"DISPATCHPRICE":[], "DISPATCH_UNIT_SCADA":[]}, []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for table, rows, entry in pool.map(monthly, jobs):
                records[table].extend(rows)
                manifest.append(entry)
                print(w["name"], entry["file"], len(rows), flush=True)
        prices = pd.DataFrame(records["DISPATCHPRICE"])
        prices = prices[pd.to_datetime(prices.SETTLEMENTDATE).isin(expected)]
        solar = pd.DataFrame(records["DISPATCH_UNIT_SCADA"])
        solar = solar[pd.to_datetime(solar.SETTLEMENTDATE).isin(expected)].copy()
        solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize("Etc/GMT-10")
        frame = clean_prices(prices).drop(columns="solar_mw").merge(solar[["timestamp", "SCADAVALUE"]], on="timestamp", how="left", validate="one_to_one")
        assert len(frame) == len(expected) and np.array_equal(frame.timestamp.dt.tz_localize(None), expected), "Missing data; never shift dates or interpolate"
        assert np.isfinite(frame[["RRP", "RAISE6SECRRP", "SCADAVALUE"]]).all().all()
        frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0)*c["solar_capacity_mw"]/102
        (target / "manifest.json").write_text(json.dumps(sorted(manifest, key=lambda r:r["url"]), indent=2)+"\n")
        quality = dict(rows=len(frame), first=str(frame.timestamp.iloc[0]), last=str(frame.timestamp.iloc[-1]),
                       missing_intervals=0, duplicate_intervals=0, interpolation=False,
                       negative_scada_clipped=int((frame.SCADAVALUE<0).sum()), config_sha256=lock["config_sha256"],
                       source="Consolidated monthly observations; no historical publication-vintage reconstruction")
        (target / "quality.json").write_text(json.dumps(quality, indent=2)+"\n")
        frame.to_csv(target / "market.csv", index=False)
        print(w["name"], "validated", len(frame), flush=True)


if __name__ == "__main__":
    main()
