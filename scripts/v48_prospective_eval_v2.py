"""V48-A1: effective prospective runner after the pre-data amendment.

The original V48 freeze remains at `reports/v48/v48_preregistration.json`.
This runner implements the amended decision rule:

* support requires both paired means > 0, both >= 5/7 positive days, **and**
  both 95% day-bootstrap intervals strictly above zero;
* otherwise the result is inconclusive unless the contradiction condition
  fires.

It also uses the actual battery discharge efficiency for the boundary-layer
occupancy diagnostic, and verifies the pinned runtime dependency hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from solar_bidding.model import DT
from v25_common import EVENTS, battery, evaluate_event
from v48_prospective_eval import (
    bootstrap_ci,
    build_window,
    check_archive,
    controller,
    sign_flip,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v48"
ORIGINAL = OUT / "v48_preregistration.json"
AMENDMENT = OUT / "v48_amendment_01.json"
TARGET = ROOT / "data/expanded/v48_prospective_2026_12"
STEPS = 2016
DELTA = battery().power_mw * DT / battery().eta_discharge


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_frozen() -> tuple[dict, dict, dict]:
    if not ORIGINAL.exists() or not AMENDMENT.exists():
        raise SystemExit("missing V48 original protocol or amendment")
    original = json.loads(ORIGINAL.read_text())
    amendment = json.loads(AMENDMENT.read_text())
    if sha256_text(canonical(original["protocol"])) != original["protocol_sha256"]:
        raise SystemExit("original V48 protocol hash mismatch")
    body = dict(amendment)
    amendment_hash = body.pop("amendment_sha256", None)
    if sha256_text(canonical(body)) != amendment_hash:
        raise SystemExit("V48 amendment hash mismatch")
    if amendment["amends_protocol_sha256"] != original["protocol_sha256"]:
        raise SystemExit("amendment does not point at the original protocol")
    effective = amendment["effective_protocol"]
    if sha256_text(canonical(effective)) != amendment["effective_protocol_sha256"]:
        raise SystemExit("effective protocol hash mismatch")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != amendment[
        "effective_code_sha256"
    ]:
        raise SystemExit("effective runner code hash mismatch")
    for relative, digest in amendment["dependency_sha256"].items():
        path = ROOT / relative
        if not path.exists():
            raise SystemExit(f"missing pinned dependency: {relative}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"pinned dependency changed: {relative}")
    return original, amendment, effective


def classify_decision(primary: dict, versus_const: dict) -> str:
    support = (
        primary["mean"] > 0.0
        and versus_const["mean"] > 0.0
        and primary["positive_days"] >= 5
        and versus_const["positive_days"] >= 5
        and primary["bootstrap_ci95"][0] > 0.0
        and versus_const["bootstrap_ci95"][0] > 0.0
    )
    contradiction = (
        primary["mean"] < 0.0
        or versus_const["mean"] < 0.0
        or primary["positive_days"] <= 2
        or versus_const["positive_days"] <= 2
    )
    return "support" if support else "contradiction" if contradiction else "inconclusive"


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
    daily_frame.to_csv(OUT / "v48_prospective_daily_v2.csv", index=False)
    summary.to_csv(OUT / "v48_prospective_summary_v2.csv", index=False)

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
    verdict = classify_decision(primary, versus_const)
    payload = dict(
        status="evaluated",
        amendment_id="V48-A1",
        effective_protocol_sha256=load_frozen()[1]["effective_protocol_sha256"],
        primary_test_completed=True,
        window_complete=True,
        window=["2026-12-01", "2026-12-07"],
        delta_mwh=float(DELTA),
        policies=summary.to_dict("records"),
        comparisons=comparisons,
        verdict=verdict,
        decision_rule=(
            "support: both paired means positive, both >=5/7 positive days, "
            "and both 95% bootstrap lower bounds >0; contradiction: either "
            "mean negative or either <=2 positive days; otherwise inconclusive"
        ),
        caveats=[
            "One seven-day window; descriptive only.",
            "V27 and V48 share the window, so they are not independent tests.",
            "No FWER or confirmatory claim.",
            "No policy or parameter changed after the original freeze; this "
            "amendment changes only the pre-data decision rule and diagnostic.",
        ],
    )
    (OUT / "v48_prospective_results_v2.json").write_text(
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
    original, amendment, effective = load_frozen()
    availability = check_archive()
    available = all(value == 200 for value in availability.values())
    if not available:
        payload = dict(
            status="pending",
            amendment_id="V48-A1",
            evaluated=False,
            window_complete=False,
            window=["2026-12-01", "2026-12-07"],
            checked_at=datetime.now(timezone.utc).isoformat(),
            availability=availability,
            original_protocol_sha256=original["protocol_sha256"],
            effective_protocol_sha256=amendment["effective_protocol_sha256"],
            amendment_sha256=amendment["amendment_sha256"],
            delta_mwh=float(DELTA),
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
        (OUT / "v48_prospective_status_v2.json").write_text(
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
    (OUT / "v48_prospective_results_v2.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
