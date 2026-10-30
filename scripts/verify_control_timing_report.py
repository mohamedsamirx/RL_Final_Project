"""Check the V7 report against the independently verified contract panel."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/control_timing"
SOLAR = ROOT / "reports/solar_availability"


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    report = json.loads((OUT / "report_summary.json").read_text())
    panel = pd.read_csv(OUT / "panel.csv", float_precision="round_trip")
    block1 = pd.read_csv(OUT / "block1_summary.csv", float_precision="round_trip")
    probe = json.loads((SOLAR / "solar_availability_probe.json").read_text())
    b1 = block1[block1.method == "joint"].set_index("contract")
    for contract in ("A", "B", "C", "D"):
        assert np.isclose(report["block1_joint"][f"{contract}_marked_aud"], b1.loc[contract, "marked_mean_aud"])
    assert np.isclose(report["block1_joint"]["B_gain_vs_A_aud"], b1.loc["B", "delta_vs_A_mean_aud"])
    assert np.isclose(report["block1_joint"]["C_gain_vs_A_aud"], b1.loc["C", "delta_vs_A_mean_aud"])
    assert np.isclose(report["block1_joint"]["D_gain_vs_A_aud"], b1.loc["D", "delta_vs_A_mean_aud"])
    assert np.isclose(report["solar_probe"]["uigf_mean_mw"], probe["uigf_mean_mw"])
    assert report["solar_probe"]["intervals"] == 2016
    for stem in ("block1_contract_values", "block1_gap_contracts",
                 "cross_period_contracts", "solar_availability_probe"):
        for ext in ("png", "pdf"):
            path = OUT / f"{stem}.{ext}"
            assert path.is_file() and path.stat().st_size > 1000, path
    readme = (OUT / "README.md").read_text()
    for phrase in ("4,948.70", "28.6%", "232.03", "12,377", "regional aggregates", "1/8"):
        assert phrase in readme, phrase
    result = dict(
        status="passed",
        report_sha256=hashlib.sha256((OUT / "README.md").read_bytes()).hexdigest(),
        panel_rows=len(panel),
        trajectories=len(panel.groupby(["period", "method", "seed", "path"])),
        block1_joint={key: report["block1_joint"][key] for key in (
            "A_marked_aud", "B_marked_aud", "C_marked_aud", "D_marked_aud",
            "B_gain_vs_A_aud", "C_gain_vs_A_aud", "B_gap_vs_passive_aud")},
        solar_probe_intervals=probe["intervals"],
        figures=4,
        checks=["contract_values", "block1_headline", "solar_probe", "figures", "scope_language"],
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    files = {}
    for path in sorted(list(OUT.rglob("*")) + list(SOLAR.rglob("*"))):
        if path.is_file() and path.name != "artifact_manifest.json":
            files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "artifact_manifest.json").write_text(json.dumps(dict(
        date="2026-10-29", status="v7_counterfactual_reported",
        scope="V7 control-timing and solar-availability artifacts; no policy selection",
        files=files), indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
