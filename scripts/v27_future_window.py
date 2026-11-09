"""V27 prospective window runner.

Frozen before the window exists.  Checks the AEMO daily archive for
2026-11-30..2026-12-07; if available, builds the window and evaluates the
frozen controllers.  If not, writes status=not_yet_available and evaluates
nothing.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from download_expanded import acquire
from solar_bidding.data import clean_prices

from v25_common import EVENTS, evaluate_event
from v26_common import OUT as V26_OUT
from v26_test import _controller, build_controllers

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v27"
TARGET = ROOT / "data/expanded/v27_preregistered_2026_12"
WARMUP = pd.Timestamp("2026-11-30")
START = pd.Timestamp("2026-12-01")
STEPS = 2016


def _url(day: pd.Timestamp, kind: str) -> str:
    prefix, directory = (
        ("PUBLIC_DISPATCHIS", "DispatchIS_Reports")
        if kind == "prices"
        else ("PUBLIC_DISPATCHSCADA", "Dispatch_SCADA")
    )
    return (
        f"https://www.nemweb.com.au/Reports/ARCHIVE/{directory}/"
        f"{prefix}_{day:%Y%m%d}.zip"
    )


def _check() -> dict:
    days = pd.date_range(WARMUP, periods=8)
    status = {}
    for day in days:
        for kind in ("prices", "solar"):
            url = _url(day, kind)
            try:
                response = requests.head(url, timeout=20, allow_redirects=True)
                status[url] = response.status_code
            except Exception as exc:
                status[url] = f"error:{type(exc).__name__}"
    return status


def _build() -> dict:
    days = pd.date_range(WARMUP, periods=8)
    jobs = [(day, kind, "NSW1", "NYNGAN1") for day in days for kind in ("prices", "solar")]
    records = {"prices": [], "solar": []}
    manifest = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for kind, rows, entry in pool.map(acquire, jobs):
            records[kind].extend(rows)
            manifest.append(entry)
    prices = clean_prices(pd.DataFrame(records["prices"])).drop(columns="solar_mw")
    solar = pd.DataFrame(records["solar"])
    solar["timestamp"] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize(
        "Etc/GMT-10"
    )
    frame = prices.merge(
        solar[["timestamp", "SCADAVALUE"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    expected = pd.date_range(
        WARMUP + pd.Timedelta(minutes=5), periods=STEPS + 288, freq="5min",
        tz="Etc/GMT-10",
    )
    if len(frame) != len(expected) or not (
        pd.DatetimeIndex(frame.timestamp) == expected
    ).all():
        raise ValueError(
            f"incomplete or non-contiguous window: {len(frame)} rows, "
            f"expected {len(expected)}"
        )
    missing = int(frame.SCADAVALUE.isna().sum())
    if missing:
        raise ValueError(f"missing solar telemetry in {missing} intervals")
    if frame.RRP.isna().any():
        raise ValueError("missing RRP observations")
    frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * 20 / 102
    TARGET.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TARGET / "market.csv", index=False)
    quality = dict(
        rows=len(frame),
        first=str(frame.timestamp.iloc[0]),
        last=str(frame.timestamp.iloc[-1]),
        missing_solar=missing,
        manifest=manifest,
    )
    (TARGET / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def _evaluate() -> dict:
    EVENTS["v27_preregistered"] = dict(
        path=str((TARGET / "market.csv").relative_to(ROOT)),
        start="2026-12-01",
        steps=STEPS,
        role="v27",
        label="Dec 2026 preregistered",
    )
    tuning = json.loads((V26_OUT / "v26_tuning.json").read_text())
    dc_tuning = json.loads((V26_OUT / "v26_dc_tuning.json").read_text())
    loo = json.loads((V26_OUT / "v26_loo.json").read_text())
    controllers = build_controllers(tuning, dc_tuning, loo)
    selection_path = OUT / "v27_selection_rules.json"
    if selection_path.exists():
        payload = json.loads(selection_path.read_text())
        pool = {
            item["candidate"]: item["ladder"]
            for item in json.loads(
                (OUT / "v27_candidate_returns.json").read_text()
            )["pool"]
        }
        base = float(tuning["hand_value"]["base_value"])
        scarcity = float(tuning["hand_value"]["scarcity_value"])
        for rule, candidate in payload["selections"].items():
            controllers[f"rule_{rule}"] = _controller(
                f"rule_{rule}",
                base=base,
                scarcity=scarcity,
                ladder=[tuple(item) for item in pool[candidate]],
            )
    frozen_path = OUT / "v27_frozen_selections.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        base = float(tuning["hand_value"]["base_value"])
        scarcity = float(tuning["hand_value"]["scarcity_value"])
        entries = [frozen["primary"], *frozen["secondary"]]
        for entry in entries:
            name = f"protocol_{entry['name']}"
            controllers[name] = _controller(
                name,
                base=base,
                scarcity=scarcity,
                ladder=[tuple(item) for item in entry["ladder"]],
            )
    rows = []
    for name, controller in controllers.items():
        event_row, daily, _ = evaluate_event(
            "v27_preregistered", controller, collect_diagnostics=False
        )
        rows.append(
            dict(
                controller=name,
                revenue=float(event_row["incremental_battery_aud"]),
                infeasible=int(event_row["infeasible_intervals"]),
                day_mean=float(daily.operating_aud.mean()),
                day_min=float(daily.operating_aud.min()),
                values=daily.operating_aud.tolist(),
            )
        )
    frame = pd.DataFrame(rows).sort_values("revenue", ascending=False)
    frame.to_csv(OUT / "v27_future_window_results.csv", index=False)
    scalar = frame[frame.controller == "scalar"].iloc[0]
    payload = dict(
        status="evaluated",
        window=["2026-12-01", "2026-12-07"],
        results=frame.to_dict("records"),
        paired_difference_vs_scalar={
            row.controller: float(row.revenue - scalar.revenue)
            for row in frame.itertuples(index=False)
        },
    )
    (OUT / "v27_future_window_results.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    return payload


def main(check_only: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    status = _check()
    available = all(value == 200 for value in status.values())
    if not available:
        payload = dict(
            status="not_yet_available",
            window=["2026-12-01", "2026-12-07"],
            checked=status,
            conclusion=(
                "The preregistered window is not yet in the AEMO archive. "
                "No controller was evaluated."
            ),
        )
        (OUT / "v27_future_window_status.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        print(json.dumps(payload, indent=2))
        return
    if check_only:
        print(json.dumps(dict(status="available", checked=status), indent=2))
        return
    quality = _build()
    payload = _evaluate()
    payload["data_quality"] = quality
    (OUT / "v27_future_window_results.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    main(check_only=args.check_only)
