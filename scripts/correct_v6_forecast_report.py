"""Correct the V6 report's forecast-subset sentence; no audit values change."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/economic_consistency"


def main():
    target = OUT / "forecast_conditional_correction.json"
    if target.exists():
        raise RuntimeError("Correction already exists; preserve it")
    market = pd.read_csv(ROOT / "reports/mechanism_replication/calendar_01/market.csv").iloc[6048:].reset_index(drop=True)
    trajectory = pd.read_csv(ROOT / "reports/mechanism_replication/calendar_01/joint_1701_trajectory.csv")
    with np.load(ROOT / "reports/mechanism_replication/calendar_01/forecast.npz") as z:
        points = z["points"]
    p = market.RRP.to_numpy(float)
    solar = market.solar_mw.to_numpy(float)
    charge = trajectory.charge_mw.to_numpy(float)
    discharge = trajectory.discharge_mw.to_numpy(float)
    reserve = trajectory.enabled_reserve_mw.to_numpy(float)
    actual = trajectory.curtailed_mw.to_numpy(float)
    forecast = points[:, 0, 0]
    head = np.maximum(solar + discharge - charge + reserve - 15.0, 0.0)
    extra = np.maximum(actual - head, 0.0)
    negative = forecast < 0
    extra_mask = extra > 1e-9

    def stats(mask):
        return dict(
            count=int(mask.sum()),
            forecast_mean_aud_mwh=float(forecast[mask].mean()),
            actual_mean_aud_mwh=float(p[mask].mean()),
            bias_aud_mwh=float(np.mean(forecast[mask] - p[mask])),
            extra_mwh=float(extra[mask].sum() / 12.0),
            extra_value_aud=float(np.sum(p[mask] * extra[mask]) / 12.0),
        )

    result = dict(
        status="v6_report_correction",
        corrected_at_utc="2026-10-29",
        source="reports/economic_consistency/panel.csv + block1 joint trajectory/forecast",
        old_claim=dict(
            text=("82 test intervals have a negative issued current price; their "
                  "realized price averages AUD 61.80 versus a forecast average of AUD 10.98."),
            problem=("The 10.98 and 61.80 values are the 129-interval extra-curtailment "
                     "subset means, not the 82-interval forecast-negative subset means."),
        ),
        forecast_negative_subset=stats(negative),
        extra_curtailment_subset=stats(extra_mask),
        intersection=stats(negative & extra_mask),
        nonnegative_extra_subset=stats((~negative) & extra_mask),
        source_hashes={
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (OUT / "panel.csv",
                         ROOT / "reports/mechanism_replication/calendar_01/market.csv",
                         ROOT / "reports/mechanism_replication/calendar_01/joint_1701_trajectory.csv",
                         ROOT / "reports/mechanism_replication/calendar_01/forecast.npz")
        },
    )
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
