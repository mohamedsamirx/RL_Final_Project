"""Audit multi-seed diagnostic chronology, candidates and aggregate selection."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spo_optimization"


def main():
    spec = json.loads((OUT / "run_spec.json").read_text())
    p = spec["protocol"]
    for path, digest in spec["source_hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    c = json.loads((ROOT / p["base_config"]).read_text())
    baseline_path = ROOT / "reports/fcas/run_spec.json"
    frozen = json.loads((ROOT / "reports/archive/v3_freeze/manifest.json").read_text())
    assert (
        hashlib.sha256(baseline_path.read_bytes()).hexdigest()
        == frozen["files"]["reports/fcas/run_spec.json"]
    )
    baseline = json.loads(baseline_path.read_text())
    input_path = f"data/expanded/{p['window']}/market.csv"
    input_digest = hashlib.sha256((ROOT / input_path).read_bytes()).hexdigest()
    assert input_digest == baseline["fingerprints"][input_path]
    assert (
        spec["max_available_row"]
        == (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288 - 1
    )
    rows = pd.read_csv(OUT / "validation_results.csv")
    candidates = ["init"] + [
        f"lr{lr:g}_epoch{epoch}"
        for lr in p["learning_rates"]
        for epoch in p["checkpoint_epochs"]
        if epoch
    ]
    assert len(rows) == len(candidates) * len(p["seeds"])
    assert not rows.test_rows_available.any()
    for seed in p["seeds"]:
        subset = rows[rows.seed == seed]
        assert set(subset.checkpoint) == set(candidates)
        log = pd.read_csv(OUT / f"seed_{seed}/training_log.csv")
        assert log.last_target_index.max() <= spec["training_last_allowed_target"]
        assert set(log.learning_rate) == set(p["learning_rates"])
        assert log.epoch.max() == p["training_epochs"]
        assert np.isfinite(log.select_dtypes(include="number")).all().all()
        with np.load(OUT / f"seed_{seed}/checkpoints.npz") as checkpoints:
            assert set(checkpoints.files) == set(candidates)
            assert all(np.isfinite(checkpoints[key]).all() for key in candidates)
        for row in subset.itertuples():
            raw = json.loads(
                (OUT / f"seed_{seed}" / f"{row.checkpoint}_validation.json").read_text()
            )
            np.testing.assert_allclose(
                row.mean_validation_value_aud,
                np.mean(list(raw["values"].values())),
                atol=1e-8,
            )
    median = rows.groupby("checkpoint").mean_validation_value_aud.median()
    selected = json.loads((OUT / "selection.json").read_text())
    assert selected["selected_checkpoint"] == median.idxmax()
    assert selected["test_evaluations"] == 0 and selected["test_rows_removed"]
    result = dict(
        status="passed",
        seeds=p["seeds"],
        input_market_sha256=input_digest,
        candidate_seed_pairs=len(rows),
        selected_checkpoint=selected["selected_checkpoint"],
        test_evaluations=0,
        scope="Source hashes; training labels, validation-only data boundary, candidate completeness, all seeds/budgets retained, median selection. Does not establish global convergence or generalization.",
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
