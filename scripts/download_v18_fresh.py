"""Acquire and freeze the V18 untouched fresh evaluation window.

Window: 2026-11-01 00:05 through 2026-11-06 24:00 (Etc/GMT-10).
November 1 is used only for causal feature warm-up and the terminal energy mark.
The evaluation window is 2026-11-02 00:05 through 2026-11-06 24:00.

This script is executed before any V18 model is evaluated on the window. It
records exact source URLs, byte counts and SHA256 hashes.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import download_expanded as base
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data/expanded/november_fresh_2026"
SPEC = ROOT / "reports/v18_validation/fresh_window_spec.json"

WINDOW = dict(
    name="november_fresh_2026",
    start="2026-11-01",
    days=6,
    region="NSW1",
    duid="NYNGAN1",
    solar_capacity_mw=20.0,
    warmup_intervals=288,
    evaluation_intervals=1440,
)
SOURCES = [
    (day, kind, WINDOW["region"], WINDOW["duid"])
    for day in pd.date_range(WINDOW["start"], periods=WINDOW["days"])
    for kind in ["prices", "solar"]
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if (TARGET / "market.csv").exists():
        raise RuntimeError("Refusing to overwrite frozen fresh window")
    if SPEC.exists():
        raise RuntimeError("Refusing to overwrite frozen fresh-window spec")
    SPEC.parent.mkdir(parents=True, exist_ok=True)
    TARGET.mkdir(parents=True, exist_ok=True)

    records = {"prices": [], "solar": []}
    manifest = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(base.acquire, job) for job in SOURCES]
        for index, future in enumerate(as_completed(futures), 1):
            kind, rows, entry = future.result()
            records[kind].extend(rows)
            manifest.append(entry)
            print(f"{index}/{len(futures)} {entry['url']}", flush=True)

    frame = clean_prices(pd.DataFrame(records["prices"]))
    solar = pd.DataFrame(records["solar"])
    solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
        "Etc/GMT-10"
    )
    if solar.timestamp.duplicated().any():
        raise ValueError("Duplicate solar timestamps")
    frame = frame.drop(columns="solar_mw").merge(
        solar[["timestamp", "SCADAVALUE"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    if frame.SCADAVALUE.isna().any():
        raise ValueError("Missing solar telemetry")
    expected = pd.date_range(
        pd.Timestamp(WINDOW["start"]) + pd.Timedelta(minutes=5),
        periods=WINDOW["days"] * 288,
        freq="5min",
    )
    if len(frame) != len(expected) or not np.array_equal(
        pd.to_datetime(frame.timestamp).dt.tz_localize(None), expected
    ):
        raise ValueError("Unexpected fresh-window interval grid")
    frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * 20.0 / 102.0
    frame.to_csv(TARGET / "market.csv", index=False)
    (TARGET / "manifest.json").write_text(
        json.dumps(sorted(manifest, key=lambda item: item["url"]), indent=2) + "\n"
    )

    quality = dict(
        rows=len(frame),
        first=str(frame.timestamp.iloc[0]),
        last=str(frame.timestamp.iloc[-1]),
        missing_intervals=0,
        duplicates=0,
        negative_scada_clipped=int((frame.SCADAVALUE < 0).sum()),
        source_kind="daily_nemweb_dispatchis_and_dispatch_scada",
        vintage_note="event-time observations acquired 2026-11-07; not a publication-vintage reconstruction",
    )
    (TARGET / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")

    spec = dict(
        status="frozen_before_any_v18_model_evaluation",
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        window=WINDOW,
        evaluation_start_index=WINDOW["warmup_intervals"],
        evaluation_intervals=WINDOW["evaluation_intervals"],
        terminal_mark_rule="median RRP over the warm-up rows [0, 288) only",
        feature_rule="trailing causal features only; evaluation begins after 288 warm-up rows",
        sources=sorted(manifest, key=lambda item: item["url"]),
        market_sha256=sha(TARGET / "market.csv"),
        quality_sha256=sha(TARGET / "quality.json"),
        notes=[
            "This window was acquired after the V17 audit and before any V18 model evaluation.",
            "No V17 or V18 hyperparameter is selected on this window.",
            "November 1 is warm-up only and is not scored.",
            "The evaluation window is November 2-6 2026, 1,440 five-minute intervals.",
        ],
    )
    SPEC.write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(dict(rows=len(frame), spec=str(SPEC)), indent=2))


if __name__ == "__main__":
    main()
