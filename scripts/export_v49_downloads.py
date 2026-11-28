"""Export V49-specific downloads for the public research site.

The homepage must not send readers to the legacy forecasting/MPC CSVs when
they ask for V49 evidence.  This script writes a 14-event paired CSV, a compact
verification summary, and a SHA256 provenance file for the V49 bundle.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "website/v49_data.json"
DOWNLOADS = ROOT / "website/downloads"
EVENTS_CSV = DOWNLOADS / "v49_events14.csv"
VERIFY_JSON = DOWNLOADS / "v49_verification.json"
PROVENANCE_JSON = DOWNLOADS / "v49_provenance.json"

POLICIES = ("scalar", "constant", "rule")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_events_csv(data: dict) -> list[dict]:
    rows = []
    for row in data["experiment"]:
        scalar = row["policies"]["scalar"]
        constant = row["policies"]["constant"]
        rule = row["policies"]["rule"]
        record = {
            "event": row["event"],
            "label": row["label"],
            "date": row["date"],
            "panel": row["panel"],
            "scalar_net_aud": scalar["net_aud"],
            "constant_net_aud": constant["net_aud"],
            "rule_net_aud": rule["net_aud"],
            "rule_minus_scalar_aud": round(rule["net_aud"] - scalar["net_aud"], 6),
            "rule_minus_constant_aud": round(rule["net_aud"] - constant["net_aud"], 6),
            "rule_operating_aud": rule["operating_aud"],
            "rule_terminal_aud": rule["terminal_adjustment_aud"],
            "rule_spike_aud": rule["spike_aud"],
            "rule_cycles_efc": rule["cycles_efc"],
            "scalar_operating_aud": scalar["operating_aud"],
            "scalar_terminal_aud": scalar["terminal_adjustment_aud"],
            "constant_operating_aud": constant["operating_aud"],
            "constant_terminal_aud": constant["terminal_adjustment_aud"],
        }
        rows.append(record)
    with EVENTS_CSV.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def verification(data: dict, rows: list[dict]) -> dict:
    scalar_gains = [r["rule_minus_scalar_aud"] for r in rows]
    constant_gains = [r["rule_minus_constant_aud"] for r in rows]
    counterfactuals = {}
    for key, cf in data["counterfactuals"].items():
        endpoint = (
            cf["intervention"]["cumulative"][-1]
            - cf["reference"]["cumulative"][-1]
            + cf["terminal_mark_aud"]
            * (cf["intervention"]["energy"][-1] - cf["reference"]["energy"][-1])
        )
        counterfactuals[key] = dict(
            t=cf["t"],
            horizon_intervals=cf["reference"]["horizon"],
            advantage_aud=cf["advantage_aud"],
            reconciled_endpoint_aud=round(endpoint, 9),
            reserve_shadow_aud_mwh=cf["shadow_aud_mwh"],
            cleared_delta_mw=cf["cleared_delta_mw"],
        )
    inverse = data["inverse"]["summary"]
    return dict(
        schema=1,
        release="V49.3.2",
        timezone=data["timezone"],
        events=len(rows),
        selection_events=sum(row["panel"] == "selection5" for row in rows),
        complement_events=sum(row["panel"] == "complement9" for row in rows),
        comparisons=dict(
            vs_scalar_r16=dict(
                mean_aud=round(sum(scalar_gains) / len(rows), 9),
                total_aud=round(sum(scalar_gains), 6),
                wins=sum(value > 0 for value in scalar_gains),
            ),
            vs_constant_r1580=dict(
                mean_aud=round(sum(constant_gains) / len(rows), 9),
                total_aud=round(sum(constant_gains), 6),
                wins=sum(value > 0 for value in constant_gains),
            ),
        ),
        counterfactuals=counterfactuals,
        inverse=dict(
            main_converged=inverse["n_converged"],
            main_unconverged=inverse["n_unconverged"],
            robust_converged=inverse["robust_converged"],
            robust_unconverged=inverse["robust_unconverged"],
            robust_representable=inverse["robust_representable"],
            statement="fixed-weight certificates; no universal CVaR-subgradient theorem",
        ),
        replay=dict(
            events=len(data["events"]),
            policies=3,
            intervals=2016,
            cumulative_chart="terminal-adjusted net value",
        ),
    )


def main() -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA.read_text())
    rows = write_events_csv(data)
    payload = verification(data, rows)
    VERIFY_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    sources = {
        "website/v50_coopt.json": sha256(ROOT / "website/v50_coopt.json"),
        "website/downloads/v50_coopt_events15.csv": sha256(DOWNLOADS / "v50_coopt_events15.csv"),
        "website/downloads/v50_coopt_verification.json": sha256(DOWNLOADS / "v50_coopt_verification.json"),
        "website/v49_data.json": sha256(DATA),
        "website/v21_learning.json": sha256(ROOT / "website/v21_learning.json"),
        "website/downloads/v49_events14.csv": sha256(EVENTS_CSV),
        "website/downloads/v49_verification.json": sha256(VERIFY_JSON),
        "reports/final/final_report.pdf": sha256(ROOT / "reports/final/final_report.pdf"),
        "reports/final/poster.pdf": sha256(ROOT / "reports/final/poster.pdf"),
        "reports/v49/v49_3_2_audit.md": sha256(ROOT / "reports/v49/v49_3_2_audit.md"),
    }
    provenance = dict(
        schema=1,
        release="V49.3.2",
        description="SHA256 provenance for the V49 public evidence bundle",
        sources=sources,
    )
    PROVENANCE_JSON.write_text(json.dumps(provenance, indent=2) + "\n")
    print("wrote", EVENTS_CSV, EVENTS_CSV.stat().st_size, "bytes")
    print("wrote", VERIFY_JSON, VERIFY_JSON.stat().st_size, "bytes")
    print("wrote", PROVENANCE_JSON, PROVENANCE_JSON.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
