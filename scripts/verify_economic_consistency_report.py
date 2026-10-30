"""Check the V6 report against the independently verified panel."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/economic_consistency"


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    report = json.loads((OUT / "report_summary.json").read_text())
    panel = pd.read_csv(OUT / "panel.csv", float_precision="round_trip")
    forecast = pd.read_csv(OUT / "forecast_diagnostic.csv", float_precision="round_trip")
    waterfall = pd.read_csv(OUT / "waterfall_block1_joint_1701.csv")
    b1 = panel[(panel.period == "calendar_01_2026_10") & (panel.method == "joint")
               & (panel.path == 1701)].iloc[0]
    b1_forecast = forecast[(forecast.method == "joint") & (forecast.path == 1701)].iloc[0]
    for key, value in report["block1_joint_path_1701"].items():
        source = {"passive_aud": b1.passive_aud, "marked_aud": b1.marked_aud,
                  "delta_aud": b1.delta_aud, "battery_trade_aud": b1.battery_trade_aud,
                  "curtail_effect_aud": b1.curtail_effect_aud,
                  "activation_aud": b1.activation_aud, "capacity_aud": b1.capacity_aud,
                  "wear_aud": b1.wear_aud, "terminal_aud": b1.terminal_aud,
                  "curtail_total_mwh": b1.curtail_total_mwh,
                  "curtail_headroom_mwh": b1.curtail_headroom_mwh,
                  "curtail_extra_mwh": b1.curtail_extra_mwh,
                  "extra_curtail_value_aud": b1.extra_curtail_value_aud,
                  "equivalent_full_cycles": b1.equivalent_full_cycles}[key]
        assert np.isclose(value, source), key
    for key, value in report["block1_method_deltas"].items():
        expected = panel[panel.period == "calendar_01_2026_10"].groupby("method").delta_aud.mean()[key]
        assert np.isclose(value, expected), key
    assert report["negative_periods"] == ["calendar_01_2026_10"]
    assert report["block1_forecast"]["price_mae_aud_mwh"] == b1_forecast.price_mae_aud_mwh
    assert report["block1_forecast"]["extra_mwh_forecast_negative"] == b1_forecast.extra_mwh_forecast_negative
    assert report["block1_forecast"]["intervals_forecast_negative"] == b1_forecast.intervals_forecast_negative
    correction = json.loads((OUT / "forecast_conditional_correction.json").read_text())
    mark_correction = json.loads((OUT / "seasonal_mark_correction.json").read_text())
    assert report["mark_correction"] == mark_correction
    assert report["block1_forecast"]["forecast_negative_subset"] == correction["forecast_negative_subset"]
    assert report["block1_forecast"]["extra_curtailment_subset"] == correction["extra_curtailment_subset"]
    assert len(waterfall) == 8
    assert np.isclose(waterfall.loc[waterfall.component == "marked_value", "aud"].iloc[0], b1.marked_aud)
    assert np.isclose(waterfall.loc[waterfall.component == "passive_solar", "aud"].iloc[0], b1.passive_aud)
    for stem in ("waterfall_block1_joint", "panel_delta_vs_passive", "curtailment_split",
                 "forecast_price_and_curtailment", "wear_sensitivity"):
        for ext in ("png", "pdf"):
            path = OUT / f"{stem}.{ext}"
            assert path.is_file() and path.stat().st_size > 1000, path
    readme = (OUT / "README.md").read_text()
    for phrase in ("17,325.74", "88.16", "28.18", "23.93", "1/8",
                   "12.90", "129 intervals", "Seasonal mark correction"):
        assert phrase in readme, phrase
    result = dict(
        status="passed",
        report_sha256=hashlib.sha256((OUT / "README.md").read_bytes()).hexdigest(),
        panel_trajectories=len(panel),
        periods=sorted(panel.period.unique().tolist()),
        figures=5,
        checks=["block1_waterfall", "method_deltas", "negative_periods",
                "forecast_diagnostic", "wear_table", "figure_exports", "scope_language"],
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    files = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "artifact_manifest.json").write_text(json.dumps(dict(
        date="2026-10-29", status="posthoc_audit_complete",
        scope="Economic-consistency audit artifacts; no policy selection",
        files=files), indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
