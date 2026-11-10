"""V29: full equivalence, duration generalization, SA1 transfer, objectives."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v29"


def test_full_equivalence_class_counts():
    payload = json.loads((OUT / "v29_equivalence_full.json").read_text())
    assert payload["n_ladders"] == 210
    assert payload["class_counts"]["v27_val_2024_05_long_highopp"] == 210
    assert payload["class_counts"]["jan_2026"] == 155
    largest = max(len(group) for group in payload["groups"]["jan_2026"])
    assert largest == 10


def test_duration_selection_flips():
    frame = pd.read_csv(OUT / "v29_duration_selection.csv").set_index("capacity")
    assert frame.loc[10.0, "selected"] == "mild"
    assert frame.loc[10.0, "test_gain_scalar"] < -3000
    assert frame.loc[20.0, "selected"] == "def_6_6_6_2"
    assert frame.loc[40.0, "selected"] == "def_12_8_4_0"
    assert frame.loc[40.0, "test_gain_scalar"] > 1000


def test_duration_best_ladder_flips():
    raw = pd.read_csv(OUT / "v29_duration_returns.csv")
    from v27_regime_selection import TEST

    for capacity, best in ((10.0, "def_12_8_4_0"), (20.0, "def_4_4_4_0"), (40.0, "mild")):
        subset = raw[(raw.capacity == capacity) & (raw.event.isin(TEST))]
        means = subset.groupby("controller").revenue.mean()
        assert means.idxmax() == best


def test_sa1_transfer_fails_ladder_only():
    payload = json.loads((OUT / "v29_sa1_selection.json").read_text())
    assert payload["selected"] == "scalar"
    ladder = payload["ladder_only"]
    assert ladder["selected"] == "pool_2"
    assert ladder["test_gain_scalar"] < -20_000
    assert ladder["rank_p"] > 0.5
    assert ladder["best_ladder_gain_scalar"] < 0


def test_event_consistency_is_corrected_not_capped():
    frame = pd.read_csv(OUT / "v29_objective_summary.csv").set_index("size")
    assert frame.loc[6, "consistency_max"] > 0.6
    assert frame.loc[8, "consistency_max"] >= 0.5
    assert frame.loc[6, "identifiability_max"] > 0.8
    assert frame.loc[6, "stability_max"] < 0
    assert frame.loc[8, "stability_max"] < 0


def test_ci_and_manifest_tooling_exist():
    workflow = (ROOT / ".github/workflows/tests.yml").read_text()
    assert "pytest" in workflow
    assert "verify_manifest.py" in workflow
    assert (ROOT / "scripts/verify_manifest.py").exists()
