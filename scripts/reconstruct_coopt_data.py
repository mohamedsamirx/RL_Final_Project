"""Reconstruct and verify all 25 Joint Co-Opt market.csv datasets from committed manifests.

Reads committed `manifest.json` (archived AEMO URLs + SHA-256 digests) and
`quality.json` (exact `rows`, `first`, `last`, `region`, `duid`) for:
  - `v26_train_pre_feb_2025` (44,064 rows, NSW1, NYNGAN1)
  - 6x `v27_events/v27_val_2025_*` (2,304 rows each, NSW1, NYNGAN1)
  - `november_fresh_2026` (1,728 rows = 288 warmup + 1,440 eval, NSW1, NYNGAN1)
  - 9x `sa1_val_*` (2,304 rows each, SA1, CLARESF1)
  - 8x `sa1_test_*` (2,304 rows each, SA1, CLARESF1)

Default `--check` mode validates all 25 manifests and quality metadata without
network access (and verifies local `market.csv` files when present).
`--run` mode downloads any missing raw AEMO ZIPs to `data/raw/`, verifies every
SHA-256 digest, and writes missing `market.csv` files to exact timestamp spans.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]

COOPT_DATASETS: tuple[str, ...] = (
    "data/expanded/v26_train_pre_feb_2025",
    "data/expanded/v27_events/v27_val_2025_02_short",
    "data/expanded/v27_events/v27_val_2025_03_cluster",
    "data/expanded/v27_events/v27_val_2025_04_short",
    "data/expanded/v27_events/v27_val_2025_05_long",
    "data/expanded/v27_events/v27_val_2025_06_long_highopp",
    "data/expanded/v27_events/v27_val_2025_10_single20k",
    "data/expanded/november_fresh_2026",
    "data/expanded/sa1_val_2024_02_21",
    "data/expanded/sa1_val_2024_07_28",
    "data/expanded/sa1_val_2024_08_05",
    "data/expanded/sa1_val_2024_08_06",
    "data/expanded/sa1_val_2024_09_23",
    "data/expanded/sa1_val_2025_02_12",
    "data/expanded/sa1_val_2025_04_calm",
    "data/expanded/sa1_val_2025_06_12",
    "data/expanded/sa1_val_2025_06_26",
    "data/expanded/sa1_test_2026_01_06",
    "data/expanded/sa1_test_2026_01_18",
    "data/expanded/sa1_test_2026_01_26",
    "data/expanded/sa1_test_2026_02_07",
    "data/expanded/sa1_test_2026_03_calm",
    "data/expanded/sa1_test_2026_05_calm",
    "data/expanded/sa1_test_2026_06_22",
    "data/expanded/sa1_test_2026_07_08",
)


def _infer_region_and_duid(rel_dir: str, quality: dict[str, Any]) -> tuple[str, str]:
    region = quality.get("region")
    duid = quality.get("duid")
    if region and duid:
        return str(region), str(duid)
    if "sa1_" in rel_dir:
        return "SA1", "CLARESF1"
    return "NSW1", "NYNGAN1"


def _expected_index(quality: dict[str, Any]) -> pd.DatetimeIndex:
    first = pd.Timestamp(quality["first"])
    last = pd.Timestamp(quality["last"])
    if first.tzinfo is None:
        first = first.tz_localize("Etc/GMT-10")
    if last.tzinfo is None:
        last = last.tz_localize("Etc/GMT-10")
    return pd.date_range(first, last, freq="5min")


def check_all_datasets(
    root: Path = ROOT,
    verify_local_csvs: bool = True,
    verify_zips: bool = False,
) -> list[dict[str, Any]]:
    """Validate committed manifest/quality metadata and any local CSVs for all 25 co-opt sets."""
    results: list[dict[str, Any]] = []
    for rel_dir in COOPT_DATASETS:
        ds_dir = root / rel_dir
        q_path = ds_dir / "quality.json"
        m_path = ds_dir / "manifest.json"
        if not q_path.exists():
            raise FileNotFoundError(f"Missing quality.json: {q_path}")
        if not m_path.exists():
            raise FileNotFoundError(f"Missing manifest.json: {m_path}")

        quality = json.loads(q_path.read_text())
        manifest = json.loads(m_path.read_text())
        if not isinstance(manifest, list) or not manifest:
            raise ValueError(f"Expected non-empty manifest list in {m_path}")
        for entry in manifest:
            if not entry.get("url") or len(str(entry.get("sha256", ""))) != 64:
                raise ValueError(f"Invalid manifest entry in {m_path}: {entry}")

        expected_idx = _expected_index(quality)
        expected_rows = int(quality["rows"])
        if len(expected_idx) != expected_rows:
            raise ValueError(
                f"{rel_dir}: date_range({quality['first']}..{quality['last']}) "
                f"has {len(expected_idx)} rows != quality['rows']={expected_rows}"
            )

        region, duid = _infer_region_and_duid(rel_dir, quality)
        csv_path = ds_dir / "market.csv"
        csv_verified = False
        if verify_local_csvs and csv_path.exists():
            df = pd.read_csv(csv_path, usecols=["timestamp", "RRP", "RAISE6SECRRP", "solar_mw"])
            if len(df) != expected_rows:
                raise ValueError(f"{rel_dir}/market.csv has {len(df)} rows != {expected_rows}")
            ts = pd.to_datetime(df["timestamp"])
            if ts.iloc[0] != expected_idx[0] or ts.iloc[-1] != expected_idx[-1]:
                raise ValueError(
                    f"{rel_dir}/market.csv bounds {ts.iloc[0]}..{ts.iloc[-1]} != "
                    f"{expected_idx[0]}..{expected_idx[-1]}"
                )
            if not np.isfinite(df[["RRP", "RAISE6SECRRP", "solar_mw"]].to_numpy(float)).all():
                raise ValueError(f"{rel_dir}/market.csv contains non-finite values")
            csv_verified = True

        zips_verified = 0
        if verify_zips:
            for entry in manifest:
                zp = root / entry["file"]
                if not zp.exists():
                    raise FileNotFoundError(f"Missing raw archive: {zp}")
                actual_sha = hashlib.sha256(zp.read_bytes()).hexdigest()
                if actual_sha != entry["sha256"]:
                    raise ValueError(f"SHA256 mismatch for {zp}: {actual_sha} != {entry['sha256']}")
                zips_verified += 1

        results.append(
            {
                "dataset": rel_dir,
                "rows": expected_rows,
                "region": region,
                "duid": duid,
                "first": quality["first"],
                "last": quality["last"],
                "manifest_entries": len(manifest),
                "csv_verified": csv_verified,
                "zips_verified": zips_verified,
            }
        )
    return results


def _ensure_zip(entry: dict[str, Any], root: Path) -> bytes:
    rel_file = entry["file"]
    zp = root / rel_file
    zp.parent.mkdir(parents=True, exist_ok=True)
    if not zp.exists():
        url = entry["url"]
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=(15, 180))
                resp.raise_for_status()
                blob = resp.content
                if not zipfile.is_zipfile(io.BytesIO(blob)):
                    raise ValueError(f"Not a ZIP archive: {url}")
                zp.with_suffix(".part").write_bytes(blob)
                zp.with_suffix(".part").replace(zp)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    blob = zp.read_bytes()
    actual_sha = hashlib.sha256(blob).hexdigest()
    expected_sha = entry["sha256"]
    if actual_sha != expected_sha:
        raise ValueError(f"Checksum mismatch for {zp}: {actual_sha} != {expected_sha}")
    return blob


def _extract_scada_from_zip(blob: bytes, duid: str) -> list[dict[str, Any]]:
    from download_data import csv_payloads

    records: list[dict[str, Any]] = []
    for text in csv_payloads(blob):
        for row in csv.reader(io.StringIO(text)):
            if (
                len(row) > 6
                and row[:3] == ["D", "DISPATCH", "UNIT_SCADA"]
                and row[5] == duid
            ):
                records.append({"SETTLEMENTDATE": row[4], "SCADAVALUE": float(row[6])})
    return records


def reconstruct_dataset(rel_dir: str, root: Path = ROOT, force: bool = False) -> dict[str, Any]:
    """Download/verify raw ZIPs and reconstruct `market.csv` matching `quality.json`."""
    from download_data import parse_prices
    from solar_bidding.data import clean_prices

    ds_dir = root / rel_dir
    quality = json.loads((ds_dir / "quality.json").read_text())
    manifest = json.loads((ds_dir / "manifest.json").read_text())
    region, duid = _infer_region_and_duid(rel_dir, quality)
    expected_idx = _expected_index(quality)
    expected_rows = int(quality["rows"])
    out_csv = ds_dir / "market.csv"

    if out_csv.exists() and not force:
        check_all_datasets(root=root, verify_local_csvs=True)
        return {"dataset": rel_dir, "status": "existing_verified", "rows": expected_rows}

    price_rows: list[dict[str, Any]] = []
    solar_rows: list[dict[str, Any]] = []
    for entry in manifest:
        blob = _ensure_zip(entry, root)
        ident = (entry.get("table") or entry.get("url", "")).upper()
        if "UNIT_SCADA" in ident or "DISPATCHSCADA" in ident:
            solar_rows.extend(_extract_scada_from_zip(blob, duid))
        else:
            price_rows.extend(parse_prices(blob, region))

    if not price_rows:
        raise ValueError(f"No price records parsed for {rel_dir} (region={region})")
    if not solar_rows:
        raise ValueError(f"No SCADA records parsed for {rel_dir} (duid={duid})")

    prices_df = pd.DataFrame(price_rows)
    prices_df["SETTLEMENTDATE"] = pd.to_datetime(prices_df["SETTLEMENTDATE"])
    prices_df = prices_df[pd.to_numeric(prices_df["INTERVENTION"], errors="raise") == 0].copy()
    prices_df = prices_df.sort_values("SETTLEMENTDATE").drop_duplicates("SETTLEMENTDATE")
    frame = clean_prices(prices_df).drop(columns="solar_mw", errors="ignore")

    solar_df = pd.DataFrame(solar_rows)
    solar_df["timestamp"] = pd.to_datetime(solar_df["SETTLEMENTDATE"]).dt.tz_localize("Etc/GMT-10")
    solar_df = solar_df.sort_values("timestamp").drop_duplicates("timestamp")

    frame = frame.merge(solar_df[["timestamp", "SCADAVALUE"]], on="timestamp", how="left", validate="one_to_one")
    frame = frame.set_index("timestamp").reindex(expected_idx).rename_axis("timestamp").reset_index()
    if frame["RRP"].isna().any():
        raise ValueError(f"{rel_dir}: missing RRP values after aligning to {expected_idx[0]}..{expected_idx[-1]}")

    frame["SCADAVALUE"] = frame["SCADAVALUE"].interpolate(method="linear", limit_direction="both").fillna(0.0)
    frame["solar_mw"] = frame["SCADAVALUE"].clip(lower=0.0) * 20.0 / 102.0
    if len(frame) != expected_rows:
        raise ValueError(f"{rel_dir}: expected {expected_rows} rows, got {len(frame)}")

    frame.to_csv(out_csv, index=False)
    return {"dataset": rel_dir, "status": "reconstructed", "rows": len(frame)}


def main(argv: list[str] | None = None) -> int:
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))

    parser = argparse.ArgumentParser(description="Verify or reconstruct all 25 Joint Co-Opt AEMO market.csv files.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify committed manifests/quality metadata and any local CSVs.")
    mode.add_argument("--run", action="store_true", help="Download missing archives, check SHA-256, and build missing CSVs.")
    parser.add_argument("--verify-zips", action="store_true", help="Also verify SHA-256 of cached raw ZIPs in data/raw/.")
    parser.add_argument("--force", action="store_true", help="Rebuild market.csv even if it already exists.")
    args = parser.parse_args(argv)

    if args.run:
        out = [reconstruct_dataset(rel_dir, root=ROOT, force=args.force) for rel_dir in COOPT_DATASETS]
        print(json.dumps({"reconstructed": len(out), "datasets": out}, indent=2))
        return 0

    rows = check_all_datasets(root=ROOT, verify_local_csvs=True, verify_zips=args.verify_zips)
    n_csv = sum(1 for r in rows if r["csv_verified"])
    print(f"Verified {len(rows)} co-opt datasets ({n_csv} local market.csv verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
