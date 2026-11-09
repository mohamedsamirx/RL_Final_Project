"""Verify every SHA256 in the V27/V28 provenance manifest."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "reports/v27/v27_manifest.json").read_text())
    bad = []
    for relative, meta in manifest["artifacts"].items():
        path = root / relative
        if not path.exists():
            bad.append((relative, "missing"))
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["sha256"]:
            bad.append((relative, "hash"))
        elif path.stat().st_size != meta["bytes"]:
            bad.append((relative, "bytes"))
    print(
        f"artifacts={len(manifest['artifacts'])} "
        f"bad={len(bad)} code_commit={manifest['code_commit']}"
    )
    for item in bad[:20]:
        print("BAD", item)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
