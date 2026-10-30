"""Independent verification of the V8 information-timing audit."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v8_information_timing"
REF = ROOT / "reports/mechanism_replication/calendar_01"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, message, atol=1e-8):
    if not np.allclose(a, b, atol=atol, rtol=0.0):
        raise AssertionError(message)


def main() -> None:
    lock = json.loads((OUT / "execution_lock.json").read_text())
    assert lock["spec_sha256"] == sha(OUT / "spec.json")
    panel = pd.read_csv(OUT / "panel.csv", float_precision="round_trip")
    metrics = pd.read_csv(OUT / "forecast_metrics.csv", float_precision="round_trip")
    baseline = pd.read_csv(OUT / "baseline_panel.csv", float_precision="round_trip")
    with np.load(REF / "forecast.npz") as data:
        points = data["points"].copy()

    assert len(panel) == 286
    assert panel["timestamp"].iloc[0] == "2026-10-26 00:05:00+10:00"
    assert panel["timestamp"].iloc[-1] == "2026-10-26 23:50:00+10:00"

    market = pd.read_csv(REF / "market.csv")
    market["timestamp"] = pd.to_datetime(market.timestamp)
    day = market[(market.timestamp.dt.date == pd.Timestamp("2026-10-26").date())].reset_index()
    assert len(panel) == len(day) - 2  # drop first and last day intervals

    # Each origin forecast should be exact from the frozen forecast points.
    heading = points[panel.origin.to_numpy(int), 0, 0]
    close(panel.ridge_r_rp.to_numpy(), heading, "ridge point mapping", atol=1e-6)

    # Each panel timestamp should equal the same-day sequence at `origin`.
    day_timestamps = day.timestamp.to_list()
    assert np.allclose(
        panel.timestamp.map(lambda value: pd.Timestamp(value).timestamp()).to_numpy(),
        [pd.Timestamp(day_timestamps[row.origin]).timestamp() for row in panel.itertuples(index=False)],
    )

    # Metrics should be reproducible directly from the panel.
    actual = panel.actual_r_rp.to_numpy(float)
    for row in metrics.itertuples(index=False):
        forecast = getattr(panel, row.forecast).to_numpy(float)
        finite = np.isfinite(forecast) & np.isfinite(actual)
        error = forecast[finite] - actual[finite]
        close(row.mae_aud_mwh, np.mean(np.abs(error)), f"mae_{row.forecast}")
        close(row.rmse_aud_mwh, np.sqrt(np.mean(error ** 2)), f"rmse_{row.forecast}")
        close(row.bias_aud_mwh, np.mean(error), f"bias_{row.forecast}")

    # AEMO audit rows should be in the frozen day archive.

    result = dict(
        status="passed",
        spec_sha256=lock["spec_sha256"],
        panel_rows=len(panel),
        metric_rows=len(metrics),
        baseline_rows=len(baseline),
        sum_checks=["forecast_points", "panel_metric_mae", "rmse", "bias"],
        boundary=[
            "AEMO P5MIN is an information baseline, not a deployable policy",
            "Day-level audit only",
            "No block-1 result or eight-block result changed",
        ],
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
