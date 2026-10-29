"""Check the training-tail report against the independently audited tables."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/training_tail"
ANALYSIS = OUT / "analysis"


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    report = json.loads((OUT / "report_summary.json").read_text())
    states = read_csv(ANALYSIS / "states.csv")
    origins = read_csv(ANALYSIS / "origins.csv")
    weeks = read_csv(ANALYSIS / "week_summary.csv")
    strata = read_csv(ANALYSIS / "strata_summary.csv").set_index("stratum")
    learner = read_csv(ANALYSIS / "learner_summary.csv")
    material = read_csv(ANALYSIS / "material_origins.csv")

    assert summary_check(states, origins, weeks, strata, learner, material, report)
    for stem in (
        "material_by_week",
        "shortfall_distributions",
        "price_and_shortfall",
        "learner_gaps",
    ):
        for extension in ("png", "pdf"):
            path = OUT / f"{stem}.{extension}"
            assert path.is_file() and path.stat().st_size > 1000, path
    for path, expected in json.loads((OUT / "spec.json").read_text())["sources"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    readme = (OUT / "README.md").read_text()
    for phrase in (
        "in-sample",
        "independent market events",
        "not true action values",
        "August 2025 remains untouched",
    ):
        assert phrase.lower() in readme.lower(), phrase
    result = dict(
        status="passed",
        report_sha256=hashlib.sha256((OUT / "README.md").read_bytes()).hexdigest(),
        summary_sha256=hashlib.sha256((OUT / "report_summary.json").read_bytes()).hexdigest(),
        checks=[
            "audited_verification_passed",
            "state_and_origin_counts",
            "material_and_disjoint_fractions",
            "raw_and_weighted_means",
            "week_and_stratum_aggregates",
            "in_sample_learner_summary",
            "material_origin_ordering",
            "figure_exports",
            "source_hashes",
            "scope_language",
        ],
        material_origins=report["material_origins"],
        material_state_occurrences=report["material_state_occurrences"],
        figures=4,
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    files = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "analysis_manifest.json":
            files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(
        date="2026-10-28",
        status="complete",
        scope="Artifact snapshot for the training-tail diagnostic; later documentation may evolve",
        files=files,
    )
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def summary_check(states, origins, weeks, strata, learner, material, report):
    assert len(states) == report["state_occurrences"] == 6921
    assert len(origins) == report["eligible_origins"] == 769
    assert sorted(weeks.week.tolist()) == sorted(report["weeks"])
    assert int(origins.any_material.sum()) == report["material_origins"]
    assert int(states.material.sum()) == report["material_state_occurrences"]
    assert int(origins.any_disjoint.sum()) == report["disjoint_origins"]
    assert int(states.disjoint.sum()) == report["disjoint_state_occurrences"]
    total_weight = float(origins.weight.sum())
    assert np.isclose(
        report["material_origin_fraction_raw"], float(origins.any_material.mean())
    )
    assert np.isclose(
        report["material_origin_fraction_weighted"],
        float(origins.loc[origins.any_material, "weight"].sum() / total_weight),
    )
    assert np.isclose(
        report["disjoint_origin_fraction_raw"], float(origins.any_disjoint.mean())
    )
    assert np.isclose(
        report["disjoint_origin_fraction_weighted"],
        float(origins.loc[origins.any_disjoint, "weight"].sum() / total_weight),
    )
    assert np.isclose(report["raw_mean_shortfall_aud"], states.shortfall_aud.mean())
    assert np.isclose(
        report["weighted_mean_shortfall_aud"],
        float(np.average(states.shortfall_aud, weights=states.weight)),
    )
    assert np.isclose(report["max_shortfall_aud"], states.shortfall_aud.max())
    assert np.isclose(
        report["raw_mean_correction_span_aud"], states.correction_span_aud.mean()
    )
    assert np.isclose(
        report["weighted_mean_correction_span_aud"],
        float(np.average(states.correction_span_aud, weights=states.weight)),
    )
    for name, column in (
        ("rare_material_origin_fraction_weighted", "rare_price_origin"),
        ("nonrare_material_origin_fraction_weighted", "nonrare_price_origin"),
        ("energy_spike_material_origin_fraction_weighted", "energy_spike_origin"),
        ("low_soc_weighted_mean_shortfall_aud", "low_soc_le_1_mwh"),
        ("high_soc_weighted_mean_shortfall_aud", "high_soc_ge_19_mwh"),
    ):
        target = strata.loc[column]
        if name.endswith("weighted_mean_shortfall_aud"):
            assert np.isclose(report[name], target["weighted_mean_shortfall_aud"])
        else:
            assert np.isclose(report[name], target["weighted_material_origin_fraction"])
    assert np.isclose(
        report["distinct_control_origin_fraction_weighted"],
        strata.loc["distinct_first_controls", "weighted_origin_share"],
    )
    for row in report["by_week"]:
        target = weeks.set_index("week").loc[row["week"]]
        for column in (
            "origins",
            "states",
            "rare_origins",
            "energy_spike_origins",
            "material_origins",
            "disjoint_origins",
            "material_state_occurrences",
            "disjoint_state_occurrences",
            "raw_mean_shortfall_aud",
            "weighted_mean_shortfall_aud",
            "max_shortfall_aud",
        ):
            assert np.isclose(row[column], target[column]), (row["week"], column)
    pooled = learner[learner.scope == "pooled"].set_index(["model", "seed"])
    for row in report["learner_pooled"]:
        target = pooled.loc[(row["model"], row["seed"])]
        for column in (
            "raw_mean_gap_aud",
            "weighted_mean_gap_aud",
            "max_gap_aud",
            "gaps_over_1_aud",
            "origins_with_gap_over_1_aud",
        ):
            assert np.isclose(row[column], target[column]), (row["model"], row["seed"], column)
    june = weeks.set_index("week").loc["inventory_june_2025"]
    assert report["june_material_origins"] == june["material_origins"]
    assert report["june_rare_origins"] == june["rare_origins"]
    assert report["june_material_state_occurrences"] == june["material_state_occurrences"]
    assert np.isclose(report["june_max_shortfall_aud"], june["max_shortfall_aud"])
    june_rare_material = int(
        origins[(origins.week == "inventory_june_2025") & origins.rare]
        .any_material.astype(bool)
        .sum()
    )
    assert report["june_rare_material_origins"] == june_rare_material
    june26_material = int(
        origins[
            (origins.week == "inventory_june_2025")
            & origins.timestamp.astype(str).str.startswith("2025-06-26")
        ]
        .any_material.astype(bool)
        .sum()
    )
    assert report["june26_material_origins"] == june26_material
    verification = json.loads((OUT / "verification.json").read_text())
    for column in ("suffix_nodes", "solver_rows", "new_tail_solver_rows"):
        assert report[column] == verification["counts"][column]
    assert np.isclose(
        report["max_relative_solver_gap"],
        max(cert["max_relative_gap"] for cert in verification["solver_certificates"].values()),
    )
    ordered = material.sort_values(
        ["max_shortfall_aud", "week", "decision_index"], ascending=[False, True, True]
    )
    assert material.max_shortfall_aud.tolist() == ordered.max_shortfall_aud.tolist()
    assert int(material.max_shortfall_aud.iloc[0]) >= 1 if len(material) else True
    return True


if __name__ == "__main__":
    main()
