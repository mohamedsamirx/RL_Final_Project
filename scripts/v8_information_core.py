"""V8 issue scan and forecast-baseline helpers (no policy work).

Parses an archived AEMO public P5MIN report and reconstructs the issued 5-minute
pre-dispatch forecast for a NSW1 market interval. No policy, no controller, no
model training.
"""
from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def parse_p5_archive(path: str | Path, region: str = "NSW1") -> pd.DataFrame:
    """Parse one day's AEMO public P5MIN archive, return a tidy frame.

    Returns columns `run_datetime`, `interval_datetime`, `region`, `rrp`,
    `uigf`, `ss_solar_uigf`. Gaps that cannot be parsed are dropped; a report
    may have multiple P5 runs per interval but we only need the latest before
    each interval.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as outer:
        names = outer.namelist()
        rows = []
        header = None
        for name in names:
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                inside = inner.read(inner.namelist()[0]).decode(
                    "latin1", errors="replace"
                )
            for line in inside.splitlines():
                if line.startswith("I,P5MIN,REGIONSOLUTION"):
                    header = next(csv.reader([line]))[4:]
                    continue
                if not line.startswith("D,P5MIN,REGIONSOLUTION"):
                    continue
                parts = next(csv.reader([line]))[4:]
                if len(parts) != len(header):
                    continue
                row = dict(zip(header, parts))
                if row.get("REGIONID") != region:
                    continue
                rows.append(
                    dict(
                        run=row["RUN_DATETIME"],
                        interval=row["INTERVAL_DATETIME"],
                        region=row["REGIONID"],
                        rrp=float(row["RRP"]),
                        uigf=float(row["UIGF"]) if row.get("UIGF") else np.nan,
                        ss_solar_uigf=(
                            float(row["SS_SOLAR_UIGF"])
                            if row.get("SS_SOLAR_UIGF")
                            else np.nan
                        ),
                    )
                )
    if not rows:
        raise RuntimeError("No P5MIN REGIONSOLUTION rows for the region")
    frame = pd.DataFrame(rows)
    for column in ("run", "interval"):
        frame[column] = pd.to_datetime(frame[column])
    frame["region"] = region
    frame["run"] = pd.to_datetime(frame["run"])
    frame["interval"] = pd.to_datetime(frame["interval"])
    return frame


def issue_panel(
    market: pd.DataFrame, p5: pd.DataFrame, forecast_path: str | Path
) -> pd.DataFrame:
    """Build the issued-forecast panel for one P5MIN day.

    market: full block1 market grid; only rows after offset 6048 are considered.
    forecast_path: path to frozen block1 `forecast.npz`.
    We use the last P5MIN run strictly before each market interval, which is
    the AEMO official 5-minute pre-dispatch price forecast.
    The last eight of the 288 intervals per day have a same-day predecessor.
    """
    market = market.copy()
    market["timestamp"] = pd.to_datetime(market.timestamp)

    # Block 1 has 2016 intervals; Oct 26 is day index 4 of 7 (288 rows/day).
    p5["run"] = pd.to_datetime(p5.run).dt.tz_localize("Etc/GMT-10")
    p5["interval"] = pd.to_datetime(p5.interval).dt.tz_localize("Etc/GMT-10")

    with np.load(forecast_path) as z:
        points = z["points"].copy()

    rows = []
    for origin in range(len(market) - 1):
        timestamp = market.timestamp.iloc[origin]
        # causal predecessor run: the one immediately before this market interval
        prev = p5[p5.run <= timestamp]
        if prev.empty:
            continue
        use_run = prev.run.max()
        pred = p5[(p5.run == use_run) & (p5.interval == timestamp)]
        if pred.empty:
            # Rarely the same interval is not in the run; look one step back.
            use_run = p5[p5.run < timestamp].run.max()
            pred = p5[(p5.run == use_run) & (p5.interval == timestamp)]
            if pred.empty:
                continue
        pred = pred.iloc[0]
        # Ridge forecast path: lead 0 is current interval.
        ridge = float(points[origin, 0, 0])
        if origin == 0:
            persistence = np.nan
            previous_day = np.nan
        else:
            persistence = float(market.RRP.iloc[origin - 1])
            if origin >= 288:
                previous_day = float(market.RRP.iloc[origin - 288])
            else:
                previous_day = np.nan
        rows.append(
            dict(
                origin=origin,
                timestamp=timestamp,
                actual_r_rp=float(market.RRP.iloc[origin]),
                aemo_r_rp=float(pred.rrp),
                ridge_r_rp=ridge,
                persistence_r_rp=persistence,
                previous_day_r_rp=previous_day,
                aemo_run=use_run,
            )
        )
    return pd.DataFrame(rows)


def forecast_metrics(frame: pd.DataFrame, columns=None) -> pd.DataFrame:
    """MAE/RMSE/bias/sign-match and signed direction agreement per model."""
    if columns is None:
        columns = [
            "ridge_r_rp",
            "aemo_r_rp",
            "persistence_r_rp",
            "previous_day_r_rp",
        ]
    rows = []
    actual = frame["actual_r_rp"].to_numpy(float)
    for column in columns:
        if column not in frame:
            continue
        forecast = frame[column].to_numpy(float)
        finite = np.isfinite(forecast) & np.isfinite(actual)
        error = forecast[finite] - actual[finite]
        # directional agreement with persistence only for columns that are not
        # persistence itself
        sign_same = int(
            np.sum((np.sign(forecast[finite]) == np.sign(actual[finite])))
        )
        rows.append(
            dict(
                forecast=column,
                n_rows=int(finite.sum()),
                mae_aud_mwh=float(np.mean(np.abs(error))),
                rmse_aud_mwh=float(np.sqrt(np.mean(error**2))),
                bias_aud_mwh=float(np.mean(error)),
                negative_forecasts=int(np.sum(forecast[finite] < 0)),
                negative_actuals=int(np.sum(actual[finite] < 0)),
                same_sign_count=sign_same,
            )
        )
    return pd.DataFrame(rows)


def baseline_panel(market: pd.DataFrame, trajectory: pd.DataFrame) -> pd.DataFrame:
    """Passive solar, joint MPC, and joint MPC with zero activation."""
    solar = market.solar_mw.to_numpy(float)
    price = market.RRP.to_numpy(float)
    passive = price * np.minimum(solar, 15.0) / 12.0
    passive_sum = float(np.sum(passive))
    active_sum = float(np.sum(trajectory.reward_aud.to_numpy(float)))
    no_act_sum = float(np.sum(trajectory.no_activation_ledger_aud.to_numpy(float)))
    return pd.DataFrame(
        dict(
            measure=["passive_solar", "joint_marked", "joint_zero_activation"],
            value_aud=[passive_sum, active_sum, no_act_sum],
        )
    )


def label_day_index(market: pd.DataFrame, target_day: str) -> pd.DataFrame:
    """Return market rows whose local date equals the target date string."""
    market = market.copy()
    market["timestamp"] = pd.to_datetime(market.timestamp)
    local = market.timestamp.dt.tz_convert("Etc/GMT-10").dt.date
    target = pd.Timestamp(target_day).date()
    return market.loc[local == target].reset_index()
