"""Write the V25.3 provenance manifest."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v25_3"
FILES = [
    "reports/v25_3/v25_3_tuning.json",
    "reports/v25_3/v25_3_dc_tuning.json",
    "reports/v25_3/v25_3_test_summary.json",
    "reports/v25_3/v25_3_test_events.csv",
    "reports/v25_3/v25_3_test_daily.csv",
    "reports/v25_3/v25_3_paired_daily.csv",
    "reports/v25_3/v25_3_ablation_paired.csv",
    "reports/v25_3/v25_3_seed_test_summary.csv",
    "reports/v25_3/v25_3_learned_seeds.csv",
    "reports/v25_3/v25_3_learned_ensemble_repaired.csv",
    "reports/v25_3/v25_3_dc_diagnostics.json",
    "reports/v25_3/v25_3_exposure_ledger.csv",
    "reports/v25_3/figures/fig_v25_3_frontier.png",
    "reports/v25_3/figures/fig_v25_3_dc_timeline.png",
    "reports/v25_3/checkpoints/critic_seed_42.pt",
    "reports/v25_3/checkpoints/critic_seed_51.pt",
    "data/expanded/reserve_validation_2025_01/market.csv",
    "data/expanded/reserve_validation_2025_04/market.csv",
    "data/expanded/inventory_february_2025/market.csv",
    "data/expanded/october_fcas_fresh/market.csv",
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


MANIFEST_RELATIVE = "reports/v25_3/v25_3_manifest.json"


def visible_dirty_tree() -> str:
    lines = [
        line
        for line in git(["status", "--short"]).splitlines()
        if "GPT_Notes/" not in line and "website/assets/v26/" not in line and MANIFEST_RELATIVE not in line and "reports/v25_3/v25_3_manifest.json" not in line and "reports/v26/v26_manifest.json" not in line
    ]
    return "\n".join(lines)


def working_tree_diff_hash() -> str:
    diff = subprocess.check_output(
        ["git", "diff", "HEAD", "--", ".", f":(exclude){MANIFEST_RELATIVE}", ":(exclude)reports/v25_3/v25_3_manifest.json", ":(exclude)reports/v26/v26_manifest.json"],
        cwd=ROOT,
    )
    return hashlib.sha256(diff).hexdigest()


def main() -> None:
    entries = {}
    for relative in FILES:
        path = ROOT / relative
        if path.exists():
            entries[relative] = {
                "sha256": sha(path),
                "bytes": path.stat().st_size,
            }
    checkpoint_entries = {}
    for path in sorted((OUT / "checkpoints").glob("critic_seed_*.pt")):
        checkpoint_entries[path.name] = {
            "sha256": sha(path),
            "bytes": path.stat().st_size,
        }
    tuning = json.loads((OUT / "v25_3_tuning.json").read_text())
    manifest = dict(
        schema_version=1,
        split=dict(
            train=tuning["train_events"],
            baseline_validation=tuning["baseline_validation_events"],
            shield_validation=tuning["shield_validation_events"],
            test=tuning["test_events"],
        ),
        candidate_pool_sha256=tuning.get("candidate_pool_sha256", "unknown"),
        split_sha256=tuning.get("split_sha256", "unknown"),
        checkpoint_sha256=checkpoint_entries,
        artifacts=entries,
        code_commit=git(["rev-parse", "HEAD"]),
        dirty_tree=visible_dirty_tree(),
        working_tree_diff_sha256=working_tree_diff_hash(),
        python=sys.version,
        platform=platform.platform(),
        packages=dict(
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            torch=torch.__version__,
        ),
        notes=[
            "No genuinely fresh post-2026-11-07 data was available.",
            "The test panel is reused; this is a chronological-with-respect-to-selection evaluation.",
            "February 2025 is excluded from critic training and baseline tuning.",
            "V25.3 uses ten critic seeds; five per-seed shields plus a ten-member ensemble.",
        ],
    )
    (OUT / "v25_3_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in ("code_commit", "candidate_pool_sha256", "split_sha256")}, indent=2))


if __name__ == "__main__":
    main()
