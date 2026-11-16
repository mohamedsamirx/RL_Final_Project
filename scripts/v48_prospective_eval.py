"""V48: prospective December 2026 addendum runner.

The protocol is frozen in ``reports/v48/v48_preregistration.json``.  This
runner verifies the protocol hash and its own code hash before doing anything.
It reports ``pending`` until the complete 2026-11-30..2026-12-07 archive is
available.  Partial December 1-2 data are not evaluated by this runner; the
primary test requires the full seven-day window.

Run:
    python scripts/v48_prospective_eval.py --status
    python scripts/v48_prospective_eval.py --check-only
    python scripts/v48_prospective_eval.py --evaluate     # after Dec 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from download_expanded import acquire
from solar_bidding.data import clean_prices
from v25_common import EVENTS, battery, evaluate_event

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v48"
PREREG = OUT / "v48_preregistration.json"
TARGET = ROOT / "data/expanded/v48_prospective_2026_12"
WARMUP = pd.Timestamp("2026-11-30")
START = pd.Timestamp("2026-12-01")
STEPS = 2016
WARMUP_STEPS = 288
DELTA = 0.43859649122807015


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_preregistration() -> dict:
    if not PREREG.exists():
        raise SystemExit(f"missing frozen protocol: {PREREG}")
    payload = json.loads(PREREG.read_text())
    body = payload["protocol"]
    digest = sha256_text(canonical(body))
    if digest != payload["protocol_sha256"]:
        raise SystemExit(
            "protocol hash mismatch: the frozen protocol was modified"
        )
    code_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if code_digest != body["analysis_code"]["sha256"]:
        raise SystemExit(
            "evaluation-code hash mismatch: the frozen runner was modified; "
            "re-freeze the protocol before running the primary test"
        )
    return payload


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


def check_archive() -> dict:
    days = pd.date_range(WARMUP, periods=8)
    jobs = [(day, kind) for day in days for kind in ("prices", "solar")]

    def head(job: tuple[pd.Timestamp, str]) -> tuple[str, object]:
        day, kind = job
        url = _url(day, kind)
        try:
            response = requests.head(url, timeout=10, allow_redirects=True)
            return url, response.status_code
        except Exception as exc:
            return url, f"error:{type(exc).__name__}"

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(head, jobs))


def build_window() -> dict:
    days = pd.date_range(WARMUP, periods=8)
    jobs = [
        (day, kind, "NSW1", "NYNGAN1")
        for day in days
        for kind in ("prices", "solar")
    ]
    records = {"prices": [], "solar": []}
    manifest = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for kind, rows, entry in pool.map(acquire, jobs):
            records[kind].extend(rows)
            manifest.append(entry)
    prices = clean_prices(pd.DataFrame(records["prices"])).drop(
        columns="solar_mw"
    )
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
        WARMUP + pd.Timedelta(minutes=5),
        periods=STEPS + WARMUP_STEPS,
        freq="5min",
        tz="Etc/GMT-10",
    )
    if len(frame) != len(expected) or not (
        pd.DatetimeIndex(frame.timestamp) == expected
    ).all():
        raise ValueError(
            f"incomplete or non-contiguous window: {len(frame)} rows, "
            f"expected {len(expected)}"
        )
    missing_solar = int(frame.SCADAVALUE.isna().sum())
    if missing_solar:
        raise ValueError(f"missing solar telemetry in {missing_solar} intervals")
    if frame.RRP.isna().any():
        raise ValueError("missing RRP observations")
    frame["solar_mw"] = frame.SCADAVALUE.clip(lower=0) * 20.0 / 102.0
    TARGET.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TARGET / "market.csv", index=False)
    quality = dict(
        rows=len(frame),
        first=str(frame.timestamp.iloc[0]),
        last=str(frame.timestamp.iloc[-1]),
        missing_solar=missing_solar,
        manifest=manifest,
        window=[str(WARMUP.date()), str(START.date()), "2026-12-07"],
    )
    (TARGET / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def rule_reserve(frame, t, energy, bat, controller) -> float:
    return float(np.clip(16.0 - 4.0 * max(0.0, float(energy) - 16.0), 0.0, 20.0))


def controller(name: str) -> dict:
    if name == "scalar_r16":
        return dict(
            kind="lp",
            value="hand",
            base_value=110.0,
            scarcity_value=40.0,
            beta_cvar=0.05,
            reserve_mwh=16.0,
        )
    if name == "v46_rule":
        return dict(
            kind="lp",
            value="hand",
            base_value=110.0,
            scarcity_value=40.0,
            beta_cvar=0.05,
            reserve_mwh=rule_reserve,
            _rule=dict(kind="soc_linear_floor", base=16.0, slope=-4.0, e_ref=16.0),
        )
    if name == "const_15.80":
        return dict(
            kind="lp",
            value="hand",
            base_value=110.0,
            scarcity_value=40.0,
            beta_cvar=0.05,
            reserve_mwh=15.80,
        )
    raise ValueError(name)


def bootstrap_ci(values: np.ndarray, seed: int = 20261115,
                 draws: int = 20000) -> list[float]:
    rng = np.random.default_rng(seed)
    boots = np.array(
        [rng.choice(values, size=len(values), replace=True).mean()
         for _ in range(draws)]
    )
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def sign_flip(values: np.ndarray) -> dict:
    observed = float(np.mean(values))
    n = len(values)
    draws = []
    for mask in range(1 << n):
        signs = np.array(
            [1.0 if (mask >> i) & 1 else -1.0 for i in range(n)]
        )
        draws.append(float(np.mean(signs * values)))
    draws = np.asarray(draws)
    return dict(
        observed_mean=observed,
        two_sided_p=float(np.mean(np.abs(draws) >= abs(observed) - 1e-12)),
        one_sided_positive_p=float(np.mean(draws >= observed - 1e-12)),
        patterns=int(1 << n),
    )


def evaluate() -> dict:
    EVENTS["v48_preregistered"] = dict(
        path=str((TARGET / "market.csv").relative_to(ROOT)),
        start="2026-12-01",
        steps=STEPS,
        role="v48",
        label="Dec 2026 V48 preregistered",
    )
    policies = ("scalar_r16", "v46_rule", "const_15.80")
    rows = []
    daily_rows = []
    for name in policies:
        event_row, daily, _, trajectory = evaluate_event(
            "v48_preregistered",
            controller(name),
            collect_diagnostics=False,
            return_trajectory=True,
        )
        daily = daily.copy()
        daily["policy"] = name
        daily_rows.append(daily)
        occupancy = (
            (trajectory.energy_before_mwh > 16.0)
            & (trajectory.energy_before_mwh < 16.0 + DELTA)
        )
        rows.append(
            dict(
                policy=name,
                event_total=float(event_row["incremental_battery_aud"]),
                mean_daily_total=float(daily.total_aud.mean()),
                min_daily_total=float(daily.total_aud.min()),
                max_daily_total=float(daily.total_aud.max()),
                spike_revenue=float(event_row["spike_revenue_aud"]),
                spike_intervals=int(event_row["spike_intervals"]),
                cycles=float(event_row["cycles_efc"]),
                throughput=float(event_row["throughput_mwh"]),
                final_energy=float(event_row["final_energy_mwh"]),
                boundary_fraction=float(occupancy.mean()),
                boundary_intervals=int(occupancy.sum()),
                infeasible=int(event_row["infeasible_intervals"]),
            )
        )
    summary = pd.DataFrame(rows)
    daily_frame = pd.concat(daily_rows, ignore_index=True)
    daily_frame.to_csv(OUT / "v48_prospective_daily.csv", index=False)
    summary.to_csv(OUT / "v48_prospective_summary.csv", index=False)

    pivot = daily_frame.pivot(index="date", columns="policy", values="total_aud")
    comparisons = {}
    for left, right in (
        ("v46_rule", "scalar_r16"),
        ("v46_rule", "const_15.80"),
    ):
        diff = (pivot[left] - pivot[right]).to_numpy(dtype=float)
        comparisons[f"{left}_minus_{right}"] = dict(
            mean=float(diff.mean()),
            min=float(diff.min()),
            max=float(diff.max()),
            positive_days=int((diff > 0).sum()),
            negative_days=int((diff < 0).sum()),
            zero_days=int((diff == 0).sum()),
            bootstrap_ci95=bootstrap_ci(diff),
            sign_flip=sign_flip(diff),
        )

    primary = comparisons["v46_rule_minus_scalar_r16"]
    versus_const = comparisons["v46_rule_minus_const_15.80"]
    support = (
        primary["mean"] > 0.0
        and versus_const["mean"] > 0.0
        and primary["positive_days"] >= 5
        and versus_const["positive_days"] >= 5
    )
    contradiction = (
        primary["mean"] < 0.0
        or versus_const["mean"] < 0.0
        or primary["positive_days"] <= 2
        or versus_const["positive_days"] <= 2
    )
    verdict = (
        "support"
        if support
        else "contradiction"
        if contradiction
        else "inconclusive"
    )
    payload = dict(
        status="evaluated",
        primary_test_completed=True,
        window_complete=True,
        window=["2026-12-01", "2026-12-07"],
        policies=summary.to_dict("records"),
        comparisons=comparisons,
        verdict=verdict,
        verdict_rule=(
            "support: both paired means positive and both have >=5/7 positive "
            "days; contradiction: either mean negative or either has <=2 "
            "positive days; otherwise inconclusive"
        ),
        caveats=[
            "One seven-day window; descriptive only.",
            "V27 and V48 share the window, so they are not independent tests.",
            "No FWER or confirmatory claim.",
            "No policy or parameter changed after the freeze.",
        ],
    )
    (OUT / "v48_prospective_results.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--status", action="store_true")
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prereg = load_preregistration()
    availability = check_archive()
    available = all(value == 200 for value in availability.values())
    if not available:
        payload = dict(
            status="pending",
            evaluated=False,
            window_complete=False,
            window=["2026-12-01", "2026-12-07"],
            checked_at=datetime.now(timezone.utc).isoformat(),
            availability=availability,
            protocol_sha256=prereg["protocol_sha256"],
            conclusion=(
                "The complete 2026-11-30..2026-12-07 archive is not available. "
                "No controller was evaluated. Partial December 1-2 data are "
                "not the prospective test and are not used here."
            ),
            partial_data_policy=(
                "The primary test requires the complete warm-up plus seven "
                "evaluation days. A partial run would be interim_exploratory "
                "and is not produced by this runner."
            ),
        )
        (OUT / "v48_prospective_status.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        print(json.dumps(payload, indent=2))
        return
    if args.check_only:
        print(json.dumps(dict(status="available", availability=availability),
                         indent=2))
        return
    if not args.evaluate:
        print(
            json.dumps(
                dict(
                    status="available",
                    message="archive complete; rerun with --evaluate to run "
                    "the frozen primary test",
                ),
                indent=2,
            )
        )
        return
    quality = build_window()
    payload = evaluate()
    payload["data_quality"] = quality
    (OUT / "v48_prospective_results.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
