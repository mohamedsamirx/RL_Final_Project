"""V8 information-timing audit for block1 day-level forecast comparison.

No policy, no controller, no model training. This is a diagnostic only; it does
not modify block1 or the eight-block replication.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import sklearn

import v8_information_core as core

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v8_information_timing"
REF = ROOT / "reports/mechanism_replication/calendar_01"
MARKET = REF / "market.csv"
FORECAST = REF / "forecast.npz"
TRAJECTORY = REF / "joint_1701_trajectory.csv"
P5 = ROOT / "data/raw/v8_aemo_p5min_20261026.zip"
DATE = "2026-10-26"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def snapshot_sources() -> dict:
    paths = [
        Path(__file__),
        ROOT / "scripts/v8_information_core.py",
        MARKET,
        FORECAST,
        TRAJECTORY,
        P5,
        ROOT / "docs/v8_information_timing_protocol.md",
        ROOT / "reports/mechanism_replication/calendar_01/verification.json",
        ROOT / "reports/economic_consistency/verification.json",
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("Refusing to overwrite V8 outputs")
    OUT.mkdir(parents=True)
    write(
        OUT / "spec.json",
        dict(
            date="2026-10-30",
            scope="AEMO issued 5-minute pre-dispatch forecast audit on block1 day 2026-10-26",
            sources=snapshot_sources(),
            environment=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                pandas=pd.__version__,
                sklearn=sklearn.__version__,
                platform=platform.platform(),
            ),
            notes=[
                "Only block1 forecast points and the AEMO P5 archive for the same day are used.",
                "This is not a policy run; no controller is fitted or selected.",
                "AEMO archived 5-minute pre-dispatch forecast is an information baseline, not a deployable strategy.",
                "No new market data beyond the existing block1 week.",
            ],
        ),
    )
    write(OUT / "execution_lock.json", dict(
        frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        spec_sha256=sha(OUT / "spec.json"),
    ))

    market = pd.read_csv(MARKET)
    market["timestamp"] = pd.to_datetime(market.timestamp)
    day = core.label_day_index(market, DATE)
    # Only the day-level portion is audited.
    day_offsets = day.index - 6048
    day = day.reset_index().rename(columns={"index": "global_index"})
    day["day_index"] = day_offsets
    market = day

    p5 = core.parse_p5_archive(P5, region="NSW1")
    panel = core.issue_panel(market, p5, FORECAST)
    panel.to_csv(OUT / "panel.csv", index=False)

    metrics = core.forecast_metrics(panel, columns=["ridge_r_rp","aemo_r_rp","persistence_r_rp"])
    metrics.to_csv(OUT / "forecast_metrics.csv", index=False)

    baseline = core.baseline_panel(market, pd.read_csv(TRAJECTORY))
    baseline.to_csv(OUT / "baseline_panel.csv", index=False)

    summary = dict(
        status="audit_complete_not_reported",
        day=DATE,
        panel_rows=len(panel),
        actual_price_mean=float(panel.actual_r_rp.mean()),
        metric_rows=metrics.to_dict("records"),
        negative_actual_count=int((panel.actual_r_rp < 0).sum()),
        negative_ridge_count=int((panel.ridge_r_rp < 0).sum()),
        negative_aemo_count=int((panel.aemo_r_rp < 0).sum()),
        negative_persistence_count=int((panel.persistence_r_rp < 0).sum()),
        sources={
            "market": str(MARKET.relative_to(ROOT)),
            "forecast_points": str(FORECAST.relative_to(ROOT)),
            "trajectory": str(TRAJECTORY.relative_to(ROOT)),
            "aemo_archive": str(P5.relative_to(ROOT)),
        },
        spec_sha256=sha(OUT / "spec.json"),
    )
    write(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
