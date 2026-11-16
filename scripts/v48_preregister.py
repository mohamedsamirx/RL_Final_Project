"""V48: freeze the prospective December 2026 addendum.

This is a separate pre-registration for the V46/V47 reserve comparison.  It
does not replace or modify the V27 December protocol; both use the same
2026-12-01..07 window, so they are not independent tests and no FWER claim is
made.

The file is written once, before the window exists.  The protocol hash covers
the full protocol body, including the SHA256 of the evaluation script.  If the
script changes after freezing, the evaluation runner refuses to run the
primary test until the protocol is re-frozen and a new hash is recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v48"
EVAL_SCRIPT = ROOT / "scripts/v48_prospective_eval.py"

PROTOCOL = {
    "version": "V48",
    "title": "Prospective December 2026 addendum for the V46/V47 reserve comparison",
    "freeze_date": "2026-11-15",
    "relation_to_v27": {
        "v27_preregistration": "reports/v27/preregistration.md",
        "status": "separate addendum; V27 remains the primary prospective test",
        "same_window_not_independent": True,
        "fwer_claim": False,
    },
    "window": {
        "timezone": "Etc/GMT-10",
        "warmup_start": "2026-11-30",
        "start": "2026-12-01",
        "end": "2026-12-07",
        "evaluation_intervals": 2016,
        "warmup_intervals": 288,
        "total_intervals": 2304,
        "full_week_required": True,
    },
    "data": {
        "source": "AEMO DispatchIS and Dispatch_SCADA daily archives",
        "region": "NSW1",
        "solar_duid": "NYNGAN1",
        "solar_scale": 20.0 / 102.0,
        "interval": "5min",
        "non_intervention_only": True,
        "historical_2025_december_folders_not_used": [
            "data/expanded/december_confirmatory",
            "data/expanded/december_stress",
        ],
        "note": (
            "The 2025 December folders are historical stress data. They are "
            "not the 2026 prospective window and must not be substituted."
        ),
    },
    "battery": {
        "capacity_mwh": 20.0,
        "power_mw": 5.0,
        "initial_mwh": 10.0,
        "eta_charge": 0.94868,
        "eta_discharge": 0.94868,
        "degradation_aud_mwh": 10.0,
        "connection_mw": 5.0,
    },
    "policies": {
        "scalar_r16": {
            "kind": "lp",
            "value": "hand",
            "base_value": 110.0,
            "scarcity_value": 40.0,
            "beta_cvar": 0.05,
            "reserve_mwh": 16.0,
            "reserve_price_threshold": 5000.0,
        },
        "v46_rule": {
            "kind": "lp",
            "value": "hand",
            "base_value": 110.0,
            "scarcity_value": 40.0,
            "beta_cvar": 0.05,
            "reserve_rule": "clip(16 - 4*max(0, E - 16), 0, 20)",
            "reserve_price_threshold": 5000.0,
        },
        "const_15.80": {
            "kind": "lp",
            "value": "hand",
            "base_value": 110.0,
            "scarcity_value": 40.0,
            "beta_cvar": 0.05,
            "reserve_mwh": 15.80,
            "reserve_price_threshold": 5000.0,
        },
    },
    "primary_endpoint": {
        "name": "mean daily total battery revenue",
        "definition": (
            "Daily total = operating battery revenue + terminal adjustment on "
            "the final day. Mean over the seven evaluation days. Paired "
            "differences: v46_rule - scalar_r16 and v46_rule - const_15.80."
        ),
        "direction": "higher is better",
        "unit": "AUD/day",
    },
    "secondary_endpoints": [
        "daily operating revenue excluding terminal adjustment",
        "event total battery revenue",
        "worst and best day",
        "spike revenue and spike intervals at >= 5000 AUD/MWh",
        "cycles and throughput",
        "final energy",
        "boundary-layer occupancy: fraction of intervals with 16 < E < 16.438596",
    ],
    "statistics": {
        "paired_day_sign_flip": "exact 2^7 sign-flip distribution, descriptive",
        "day_bootstrap_draws": 20000,
        "bootstrap_seed": 20261115,
        "confidence_level": 0.95,
        "note": "One week is descriptive; no confirmatory p-value or FWER claim.",
    },
    "decision_rules": {
        "support": (
            "Both paired means (rule - scalar and rule - constant) are "
            "positive, and each has at least 5 of 7 positive days."
        ),
        "contradiction": (
            "Either paired mean is negative, or either policy has at most 2 "
            "positive days."
        ),
        "inconclusive": (
            "All other outcomes, including positive means with fewer than 5 "
            "positive days or a bootstrap interval that includes zero."
        ),
    },
    "partial_data_policy": {
        "primary_requires_complete_window": True,
        "partial_evaluation": "not produced by the primary runner",
        "label_if_ever_reported": "interim_exploratory",
        "shortening_allowed": False,
        "note": (
            "The course deadline is 2026-12-03, before the window ends. Only "
            "Dec 1-2 data can exist then. They are not the prospective test. "
            "The result is reported as pending until the full Dec 1-7 window "
            "is published."
        ),
    },
    "exclusions": [
        "No policy or parameter changes after this freeze.",
        "No use of the 2025 December historical folders as the 2026 window.",
        "No shortened or redefined evaluation window.",
        "No p-hacking, no interim result presented as the primary test.",
        "No FWER or confirmatory claim from one seven-day window.",
    ],
    "analysis_code": {
        "path": "scripts/v48_prospective_eval.py",
        "sha256": None,
    },
}


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not EVAL_SCRIPT.exists():
        raise SystemExit(f"missing evaluation script: {EVAL_SCRIPT}")
    protocol = deepcopy(PROTOCOL)
    protocol["analysis_code"]["sha256"] = hashlib.sha256(
        EVAL_SCRIPT.read_bytes()
    ).hexdigest()
    digest = sha256_text(canonical(protocol))
    payload = dict(
        status="frozen",
        generated_at=datetime.now(timezone.utc).isoformat(),
        protocol=protocol,
        protocol_sha256=digest,
        freeze_before_window=datetime.now(timezone.utc).date().isoformat()
        < "2026-12-01",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v48_preregistration.json"
    if path.exists() and not args.force:
        previous = json.loads(path.read_text())
        if previous.get("protocol_sha256") != digest:
            raise SystemExit(
                "refusing to overwrite a frozen protocol with a different hash; "
                "use --force only after an explicit protocol revision"
            )
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "protocol_sha256": digest,
                "code_sha256": protocol["analysis_code"]["sha256"],
                "freeze_date": protocol["freeze_date"],
                "window": protocol["window"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
