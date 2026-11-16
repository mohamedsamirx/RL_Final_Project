"""V48-A1: pre-data amendment to the frozen prospective addendum.

The original V48 freeze is preserved.  This amendment:

1. makes the bootstrap-interval condition explicit in the support rule;
2. corrects the secondary boundary-layer occupancy diagnostic from the
   approximate 0.95 efficiency to the actual battery efficiency 0.94868;
3. pins the runtime dependencies by SHA256.

No 2026-12 data exist; this is a pre-data amendment, not a post-hoc change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from solar_bidding.model import DT
from v25_common import battery

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v48"
ORIGINAL = OUT / "v48_preregistration.json"
AMENDMENT = OUT / "v48_amendment_01.json"
V2 = ROOT / "scripts/v48_prospective_eval_v2.py"

DELTA = battery().power_mw * DT / battery().eta_discharge
DEPENDENCIES = [
    "src/solar_bidding/scenario_lp.py",
    "src/solar_bidding/model.py",
    "src/solar_bidding/fcas.py",
    "src/solar_bidding/bdu_bidding.py",
    "src/solar_bidding/data.py",
    "scripts/v25_common.py",
    "scripts/v19_evaluation.py",
    "scripts/download_expanded.py",
    "scripts/v48_prospective_eval.py",
    "scripts/v48_prospective_eval_v2.py",
]


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    original = json.loads(ORIGINAL.read_text())
    original_hash = sha256_text(canonical(original["protocol"]))
    if original_hash != original["protocol_sha256"]:
        raise SystemExit("original V48 protocol hash mismatch")
    if not V2.exists():
        raise SystemExit(f"missing effective runner: {V2}")

    effective = deepcopy(original["protocol"])
    effective["revision"] = "V48-A1"
    effective["amendment"] = {
        "id": "V48-A1",
        "date": "2026-11-16",
        "status": "pre_data",
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    effective["boundary_delta_mwh"] = float(DELTA)
    effective["secondary_endpoints"] = [
        (
            f"boundary-layer occupancy: fraction of intervals with "
            f"16 < E < {16.0 + DELTA:.9f} (corrected from the original "
            f"approximate 16.438596 diagnostic)"
        )
        if item.startswith("boundary-layer occupancy")
        else item
        for item in effective["secondary_endpoints"]
    ]
    effective["statistics"][
        "support_requires_bootstrap_ci_lower_above_zero"
    ] = True
    effective["decision_rules"]["support"] = (
        effective["decision_rules"]["support"]
        + " Both 95% day-bootstrap intervals must have lower bound > 0."
    )
    effective["decision_rules"]["inconclusive"] = (
        effective["decision_rules"]["inconclusive"]
        + " This includes any bootstrap interval that contains zero."
    )
    effective["analysis_code"] = {
        "path": "scripts/v48_prospective_eval_v2.py",
        "sha256": file_hash("scripts/v48_prospective_eval_v2.py"),
    }
    dependency_hashes = {relative: file_hash(relative) for relative in DEPENDENCIES}
    effective["runtime_dependencies"] = dependency_hashes
    effective_hash = sha256_text(canonical(effective))

    payload = dict(
        amendment_id="V48-A1",
        date="2026-11-16",
        status="pre_data",
        generated_at=datetime.now(timezone.utc).isoformat(),
        base_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        amends_protocol_sha256=original_hash,
        original_code_sha256=original["protocol"]["analysis_code"]["sha256"],
        boundary_delta_mwh=float(DELTA),
        reason=[
            "The original protocol describes a bootstrap interval containing "
            "zero as inconclusive, but the implementation's support rule did "
            "not check the interval.",
            "The secondary boundary-layer occupancy diagnostic used an "
            "approximate efficiency of 0.95 instead of the simulator's "
            "0.94868.",
            "The original freeze pinned the runner but not its imported "
            "simulation and LP dependencies.",
        ],
        changes=[
            "Support now requires both 95% day-bootstrap lower bounds > 0.",
            "The boundary occupancy threshold is 16 + 0.439206757 MWh.",
            "The effective runner and runtime dependencies are SHA256-pinned.",
            "The original V48 file and hash are preserved unchanged.",
        ],
        effective_protocol=effective,
        effective_protocol_sha256=effective_hash,
        effective_runner="scripts/v48_prospective_eval_v2.py",
        effective_code_sha256=file_hash("scripts/v48_prospective_eval_v2.py"),
        dependency_sha256=dependency_hashes,
    )
    payload["amendment_sha256"] = sha256_text(canonical(payload))
    if AMENDMENT.exists() and not args.force:
        previous = json.loads(AMENDMENT.read_text())
        if previous.get("amendment_sha256") != payload["amendment_sha256"]:
            raise SystemExit(
                "refusing to overwrite an existing amendment with a different "
                "hash; use --force only after an explicit revision"
            )
    OUT.mkdir(parents=True, exist_ok=True)
    AMENDMENT.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "amendment_sha256": payload["amendment_sha256"],
                "original_protocol_sha256": original_hash,
                "effective_protocol_sha256": effective_hash,
                "effective_code_sha256": payload["effective_code_sha256"],
                "boundary_delta_mwh": float(DELTA),
                "base_commit": payload["base_commit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
