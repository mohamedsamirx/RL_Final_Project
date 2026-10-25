"""Check the presentation export independently against preserved source files."""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "website/dist"


def main():
    manifest = json.loads((DEST / "data/provenance.json").read_text())
    for path, digest in manifest["source_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    summary = json.loads((DEST / "data/summary.json").read_text())
    assert len(summary["cases"]) == 24
    count = 0
    for entry in summary["cases"]:
        replay = json.loads((DEST / "data" / entry["file"]).read_text())
        source = ROOT / "reports/confirmatory" / entry["window"] / f"{entry['method']}_{entry['case']}_trajectory.csv"
        with source.open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(replay["rows"]) == replay["metrics"]["days"] * 288
        for index, row in enumerate(rows):
            assert replay["timestamps"][index] == row["timestamp"]
            assert replay["rows"][index] == [float(row[col]) for col in summary["columns"]]
            assert all(math.isfinite(v) for v in replay["rows"][index])
        for offset in range(0, len(rows), 288):
            assert rows[offset]["timestamp"][11:16] == "00:05"
            assert rows[offset + 287]["timestamp"][11:16] == "00:00"
        count += len(rows)
    assert count == 72576
    assert (DEST / "downloads/solar-storage-poster.pdf").read_bytes() == (ROOT / "output/pdf/solar-storage-poster.pdf").read_bytes()
    result = {"status": "passed", "runs": 24, "intervals": count,
              "checks": ["All exported float values and timestamps equal source CSVs", "All source SHA256 hashes match", "Finite numeric values", "Correct 288-interval day boundaries", "Published poster bytes equal local poster"]}
    out = ROOT / "reports/presentation/export_verification.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
