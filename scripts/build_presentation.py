"""Export audited results into a self-contained, buildless research website.

No controller is executed or fitted here. Full-precision CSVs remain authoritative.
"""
from pathlib import Path
import csv
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/confirmatory"
DEST = ROOT / "website/dist"
METHODS = ["rule", "A_point", "B_scenario", "D_value_ridge"]
WINDOWS = ["december_confirmatory", "march_confirmatory"]
CASES = ["off_none", "on_none", "on_synthetic_stress"]
COLUMNS = ["price", "reserve_price", "solar_mw", "energy_mwh", "charge_mw",
           "discharge_mw", "enabled_reserve_mw", "mean_export_mw", "curtailed_mw",
           "activation_energy_mwh", "reward_aud"]


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    # Rebuild from a clean directory so removed source files cannot survive.
    shutil.rmtree(DEST, ignore_errors=True)
    DEST.mkdir(parents=True, exist_ok=True)
    for name in (
        "index.html", "style.css", "app.js",
        "v49.css", "v49.js", "v49_data.json", "v21_learning.json", "v50_coopt.json",
        "reserve_selector.html", "dynamics.html", "theory.html", "dynamics.js",
    ):
        shutil.copyfile(ROOT / "website" / name, DEST / name)
    shutil.copyfile(ROOT / "website" / "reserve_data.json", DEST / "reserve_data.json")
    shutil.copyfile(ROOT / "website" / "dynamics_data.json", DEST / "dynamics_data.json")
    assets = ROOT / "website/assets"
    if assets.exists():
        shutil.copytree(assets, DEST / "assets", dirs_exist_ok=True)
    vendor = ROOT / "website/vendor"
    if vendor.exists():
        shutil.copytree(vendor, DEST / "vendor", dirs_exist_ok=True)
    data = DEST / "data"
    data.mkdir(exist_ok=True)
    sources = {}

    def track(path):
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()

    track(ROOT / "website" / "reserve_data.json")
    track(ROOT / "website" / "dynamics_data.json")
    for figure in sorted((ROOT / "website/assets/v21_dynamics").glob("*.png")):
        track(figure)

    summary = {"comparisons": records(SOURCE / "comparison.csv"),
               "forecasts": records(SOURCE / "forecast_summary.csv"),
               "decomposition": records(SOURCE / "value_decomposition.csv"),
               "verification": json.loads((SOURCE / "verification.json").read_text()),
               "columns": COLUMNS, "cases": []}
    for name in ("comparison.csv", "forecast_summary.csv", "value_decomposition.csv", "verification.json"):
        track(SOURCE / name)
    for window in WINDOWS:
        for method in METHODS:
            for case in CASES:
                stem = f"{method}_{case}"
                path = SOURCE / window / f"{stem}_trajectory.csv"
                metric_path = SOURCE / window / f"{stem}_metrics.json"
                rows = records(path)
                metrics = json.loads(metric_path.read_text())
                assert len(rows) == metrics["days"] * 288
                cash = sum(float(row["reward_aud"]) for row in rows)
                marked = cash + metrics["terminal_aud_mwh"] * (float(rows[-1]["energy_mwh"]) - 10)
                assert abs(marked - metrics["net_value_aud"]) < 1e-6
                # Browser timestamps intentionally preserve the NEM's fixed UTC+10.
                replay = {"metrics": metrics, "timestamps": [r["timestamp"] for r in rows],
                          "rows": [[float(r[c]) for c in COLUMNS] for r in rows]}
                filename = f"{window}_{stem}.json"
                (data / filename).write_text(json.dumps(replay, separators=(",", ":"), allow_nan=False))
                summary["cases"].append({"window": window, "method": method, "case": case, "file": filename})
                track(path)
                track(metric_path)
    (data / "summary.json").write_text(json.dumps(summary, separators=(",", ":"), allow_nan=False))
    downloads = DEST / "downloads"
    downloads.mkdir(exist_ok=True)
    for name in ("comparison.csv", "forecast_summary.csv", "value_decomposition.csv", "verification.json"):
        shutil.copyfile(SOURCE / name, downloads / name)
    poster = ROOT / "output/pdf/solar-storage-poster.pdf"
    if poster.exists():
        shutil.copyfile(poster, downloads / poster.name)
    final_downloads = ROOT / "website/downloads"
    if final_downloads.exists():
        for deliverable in sorted(final_downloads.glob("*.pdf")):
            shutil.copyfile(deliverable, downloads / deliverable.name)
        for name in (
            "v49_events14.csv",
            "v49_verification.json",
            "v49_provenance.json",
            "v50_coopt_events15.csv",
            "v50_coopt_verification.json",
            "CODE_ACCESS.md",
        ):
            source = final_downloads / name
            if source.exists():
                shutil.copyfile(source, downloads / name)
    manifest = {"schema_version": 1, "scope": "Presentation export; no fitting, selection or optimization",
                "timestamp_convention": "Five-minute interval ends, fixed UTC+10; day grouping subtracts five minutes",
                "actual_runs": 24, "actual_intervals": 72576, "source_sha256": sources}
    (data / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (ROOT / "website/data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(summary['cases'])} audited replays to {DEST}")


if __name__ == "__main__":
    main()
