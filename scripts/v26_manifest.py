"""Write the V26 provenance manifest."""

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

from v26_common import OUT, ROOT, TEST, TRAIN, SHIELD, BASELINE

MANIFEST_RELATIVE = "reports/v26/v26_manifest.json"
FILES = [
    "reports/v26/v26_tuning.json",
    "reports/v26/v26_dc_tuning.json",
    "reports/v26/v26_test_summary.json",
    "reports/v26/v26_test_events.csv",
    "reports/v26/v26_test_daily.csv",
    "reports/v26/v26_paired_daily.csv",
    "reports/v26/v26_ablation_paired.csv",
    "reports/v26/v26_seed_test_summary.csv",
    "reports/v26/v26_loo.csv",
    "reports/v26/v26_loo.json",
    "reports/v26/v26_selection_bound.json",
    "reports/v26/v26_dual_checks.csv",
    "reports/v26/v26_dual_checks.json",
    "reports/v26/v26_information_sweep.csv",
    "reports/v26/v26_information_sweep_summary.csv",
    "reports/v26/v26_bid_invariance.csv",
    "reports/v26/v26_bid_invariance_summary.csv",
    "reports/v26/v26_factorial.csv",
    "reports/v26/v26_factorial.json",
    "reports/v26/v26_analysis.json",
    "reports/v26/v26_early_diagnostic.json",
    "reports/v26/v26_tables.md",
    "reports/v26/v26_dc_diagnostics.json",
    "data/expanded/v26_train_pre_feb_2025/manifest.json",
    "data/expanded/v26_train_pre_feb_2025/quality.json",
]
FIGURES = [
    "fig_v26_protocol.png",
    "fig_v26_information.png",
    "fig_v26_learned_gap.png",
    "fig_v26_invariance.png",
    "fig_v26_frontier.png",
    "fig_v26_factorial.png",
    "fig_v26_dc_timeline.png",
    "fig_v26_dc_direction.png",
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


def visible_dirty_tree() -> str:
    return "\n".join(
        line
        for line in git(["status", "--short"]).splitlines()
        if "GPT_Notes/" not in line and "website/assets/v26/" not in line and MANIFEST_RELATIVE not in line and "reports/v25_3/v25_3_manifest.json" not in line and "reports/v26/v26_manifest.json" not in line
    )


def working_tree_diff_hash() -> str:
    diff = subprocess.check_output(
        ["git", "diff", "HEAD", "--", ".", f":(exclude){MANIFEST_RELATIVE}", ":(exclude)reports/v25_3/v25_3_manifest.json", ":(exclude)reports/v26/v26_manifest.json"],
        cwd=ROOT,
    )
    return hashlib.sha256(diff).hexdigest()


def main() -> None:
    artifacts = {}
    for relative in FILES + [f"reports/v26/figures/{name}" for name in FIGURES]:
        path = ROOT / relative
        if path.exists():
            artifacts[relative] = {"sha256": sha(path), "bytes": path.stat().st_size}
    checkpoints = {}
    for path in sorted((OUT / "checkpoints").glob("expanded_seed_*.pt")):
        checkpoints[path.name] = {"sha256": sha(path), "bytes": path.stat().st_size}
    tuning = json.loads((OUT / "v26_tuning.json").read_text())
    manifest = dict(
        schema_version=1,
        split=dict(
            critic_train_panel=["2024-09", "2024-10", "2024-11", "2024-12", "2025-01"],
            ranking_train=list(TRAIN),
            baseline_validation=list(BASELINE),
            shield_validation=list(SHIELD),
            test=list(TEST),
        ),
        training_panel=dict(
            path="data/expanded/v26_train_pre_feb_2025",
            months=["2024-09", "2024-10", "2024-11", "2024-12", "2025-01"],
            rows=44064,
            severe_5k_intervals=89,
            severe_15k_intervals=44,
            quality_sha256=sha(ROOT / "data/expanded/v26_train_pre_feb_2025/quality.json"),
        ),
        candidate_pool_sha256=tuning.get("candidate_pool_sha256", "unknown"),
        split_sha256=tuning.get("split_sha256", "unknown"),
        checkpoint_sha256=checkpoints,
        artifacts=artifacts,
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
            "Critic training is strictly before 2025-02-01 (Sep 2024-Jan 2025).",
            "Shield validation uses Feb 1-9, Apr 5-12 and Oct 5-12 2025.",
            "The test panel replaces the Nov 1-8 slice with Nov 20-27.",
            "The dual layer uses a causal previous-price/trailing-hour signal.",
            "The test panel is reused; this is chronological, not project-blind.",
        ],
    )
    (OUT / "v26_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "commit": manifest["code_commit"],
                "split": manifest["split"],
                "candidate_pool": manifest["candidate_pool_sha256"],
                "checkpoints": len(checkpoints),
                "artifacts": len(artifacts),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
