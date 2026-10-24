"""Strict data checks. No interpolation or silent duplicate removal."""

import numpy as np
import pandas as pd

SIGNALS = ["RRP", "RAISE6SECRRP"]


def clean_prices(frame):
    frame = frame.copy()
    if "INTERVENTION" not in frame:
        raise ValueError("Missing intervention flag")
    frame = frame[pd.to_numeric(frame.INTERVENTION, errors="raise") == 0].copy()
    frame["timestamp"] = pd.to_datetime(
        frame.SETTLEMENTDATE, errors="raise"
    ).dt.tz_localize("Etc/GMT-10")
    frame = frame.sort_values("timestamp")
    if frame.timestamp.duplicated().any():
        raise ValueError(
            "Duplicate non-intervention intervals require manual resolution"
        )
    for col in SIGNALS:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    if not np.isfinite(frame[SIGNALS].to_numpy()).all():
        raise ValueError("Missing/nonfinite price")
    if not frame.timestamp.diff().dropna().eq(pd.Timedelta(minutes=5)).all():
        raise ValueError("Missing or irregular interval")
    frame["solar_mw"] = 0.0
    return frame.reset_index(drop=True)
