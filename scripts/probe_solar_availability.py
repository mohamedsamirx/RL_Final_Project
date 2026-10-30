"""Probe AEMO regional solar UIGF/availability against the NYNGAN1 proxy.

This is a data-availability investigation, not a controller experiment.  It does
not scale the regional series into a plant-level availability series or run any
policy with it.
"""
from __future__ import annotations

from pathlib import Path
import csv
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/solar_availability"
REGION = "NSW1"
DAYS = pd.date_range("2026-10-22", "2026-10-28")


def parse_region_solar(text, region=REGION):
    rows = []
    header = None
    for line in text.splitlines():
        if line.startswith("I,DISPATCH,REGIONSUM"):
            header = next(csv.reader([line]))
            continue
        if header is None or not line.startswith("D,DISPATCH,REGIONSUM"):
            continue
        values = next(csv.reader([line]))
        if len(values) != len(header):
            continue
        row = dict(zip(header, values))
        if row.get("REGIONID") != region:
            continue
        rows.append({key: row.get(key) for key in (
            "SETTLEMENTDATE", "SS_SOLAR_UIGF", "SS_SOLAR_AVAILABILITY",
            "SS_SOLAR_CLEAREDMW", "TOTALINTERMITTENTGENERATION", "UIGF")})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "solar_availability_probe.csv"
    if target.exists():
        raise RuntimeError("Solar probe already exists; preserve it")
    records = []
    sources = {}
    for day in DAYS:
        path = ROOT / "data/raw" / f"PUBLIC_DISPATCHIS_{day:%Y%m%d}.zip"
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        outer = zipfile.ZipFile(path)
        for name in outer.namelist():
            inner = zipfile.ZipFile(io.BytesIO(outer.read(name)))
            text = inner.read(inner.namelist()[0]).decode("latin1", errors="replace")
            records.extend(parse_region_solar(text))
    data = pd.DataFrame(records)
    data["timestamp"] = pd.to_datetime(data.SETTLEMENTDATE)
    for column in ("SS_SOLAR_UIGF", "SS_SOLAR_AVAILABILITY", "SS_SOLAR_CLEAREDMW",
                   "TOTALINTERMITTENTGENERATION", "UIGF"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    market = pd.read_csv(ROOT / "reports/mechanism_replication/calendar_01/market.csv").iloc[6048:].reset_index(drop=True)
    expected = pd.date_range("2026-10-22 00:05:00+10:00", periods=2016, freq="5min")
    if len(data) != 2016 or not np.array_equal(data.timestamp.dt.tz_localize("Etc/GMT-10").to_numpy(), expected.to_numpy()):
        raise ValueError("UIGF timestamps do not match the block-1 test grid")
    data["plant_mw"] = market.solar_mw.to_numpy(float)
    data["uigf_share_of_cleared"] = data.SS_SOLAR_UIGF / data.SS_SOLAR_CLEAREDMW.replace(0, np.nan)
    data["plant_share_of_uigf"] = data.plant_mw / data.SS_SOLAR_UIGF.replace(0, np.nan)
    data["plant_share_of_cleared"] = data.plant_mw / data.SS_SOLAR_CLEAREDMW.replace(0, np.nan)
    data.to_csv(target, index=False)
    valid = data.dropna(subset=["SS_SOLAR_UIGF", "SS_SOLAR_CLEAREDMW"])
    nonnegative_uigf = valid[valid.SS_SOLAR_UIGF > 0]
    ratio = nonnegative_uigf.plant_mw / nonnegative_uigf.SS_SOLAR_UIGF
    summary = dict(
        status="regional_uigf_probe_complete",
        scope="Data investigation only; no policy run and no plant-level availability claim",
        region=REGION,
        days=[str(day.date()) for day in DAYS],
        intervals=len(data),
        first=str(data.timestamp.iloc[0]),
        last=str(data.timestamp.iloc[-1]),
        source_hashes=sources,
        uigf_mean_mw=float(valid.SS_SOLAR_UIGF.mean()),
        availability_mean_mw=float(valid.SS_SOLAR_AVAILABILITY.mean()),
        cleared_mean_mw=float(valid.SS_SOLAR_CLEAREDMW.mean()),
        plant_mean_mw=float(valid.plant_mw.mean()),
        correlation_plant_uigf=float(valid.plant_mw.corr(valid.SS_SOLAR_UIGF)),
        correlation_plant_cleared=float(valid.plant_mw.corr(valid.SS_SOLAR_CLEAREDMW)),
        intervals_uigf_below_cleared=int((valid.SS_SOLAR_UIGF + 1e-6 < valid.SS_SOLAR_CLEAREDMW).sum()),
        uigf_to_cleared_sum_ratio=float(valid.SS_SOLAR_UIGF.sum() / valid.SS_SOLAR_CLEAREDMW.sum()),
        plant_uigf_ratio_mean=float(ratio.mean()),
        plant_uigf_ratio_median=float(ratio.median()),
        plant_uigf_ratio_min=float(ratio.min()),
        plant_uigf_ratio_max=float(ratio.max()),
        plant_uigf_ratio_std=float(ratio.std()),
        interpretation=[
            "SS_SOLAR_UIGF and SS_SOLAR_AVAILABILITY are NSW1 regional aggregates.",
            "They are not NYNGAN1 unit-level availability and cannot replace the plant SCADA series without a defensible capacity/share model.",
            "The plant/UIGF ratio varies widely, so a constant scaling is not supported.",
            "The current experiment remains a dispatched-output profile model; no UIGF-based controller is run.",
            "A unit-level UIGF or availability feed, or an explicit nameplate/share model, is required for a second solar-availability experiment.",
        ],
    )
    (OUT / "solar_availability_probe.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
