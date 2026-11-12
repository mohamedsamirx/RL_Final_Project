"""Write the V27 provenance manifest."""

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
OUT = ROOT / "reports/v27"
MANIFEST_RELATIVE = "reports/v27/v27_manifest.json"
FILES = [
    "reports/v27/README.md",
    "reports/v27/preregistration.md",
    "reports/v27/fresh_acquisition.json",
    "reports/v27/v27_candidate_returns.csv",
    "reports/v27/v27_candidate_returns_pivot.csv",
    "reports/v27/v27_candidate_returns.json",
    "reports/v27/v27_selection_rules.csv",
    "reports/v27/v27_selection_rules.json",
    "reports/v27/v27_selection_bootstrap.csv",
    "reports/v27/v27_selection_loo.csv",
    "reports/v27/v27_oracle.json",
    "reports/v27/v27_rank_information.csv",
    "reports/v27/v27_rank_information.json",
    "reports/v27/v27_reweighting.csv",
    "reports/v27/v27_reweighting.json",
    "reports/v27/v27_reweighting_lp.csv",
    "reports/v27/v27_reweighting_lp.json",
    "reports/v27/v27_regime_pivot.csv",
    "reports/v27/v27_regime_returns.json",
    "reports/v27/v27_regime_scalar.csv",
    "reports/v27/v27_regime_selection.csv",
    "reports/v27/v27_regime_selection.json",
    "reports/v27/v27_regime_reweighting_clean6.csv",
    "reports/v27/v27_regime_reweighting_highopp7.csv",
    "reports/v27/v27_normalized_selection.csv",
    "reports/v27/v27_normalized_selection.json",
    "reports/v27/v27_regime_predictability.csv",
    "reports/v27/v27_regime_predictability.json",
    "reports/v27/v27_tables.md",
    "reports/v27/v27_future_window_status.json",
    "reports/v28/README.md",
    "reports/v28/v28_tables.md",
    "reports/v28/v28_independent10_pivot.csv",
    "reports/v28/v28_independent10_scalar.csv",
    "reports/v28/v28_independent10_selection.csv",
    "reports/v28/v28_independent10_selection.json",
    "reports/v28/v28_independent10_loo.csv",
    "reports/v28/v28_independent10_bootstrap.csv",
    "reports/v28/v28_independent10_reweighting.csv",
    "reports/v28/v28_normalization_robustness.csv",
    "reports/v28/v28_normalization_robustness.json",
    "reports/v28/v28_equivalence.json",
    "reports/v28/v28_equivalence_runs.csv",
    "reports/v28/v28_dass_subsets.csv",
    "reports/v28/v28_dass_summary.csv",
    "reports/v28/v28_dass_selection.json",
    "reports/v28/v28_new_returns.json",
    "reports/v28/v28_new_returns_pivot.csv",
    "reports/v28/v28_new_returns_scalar.csv",
    "reports/v28/v28_new_returns_candidates.csv",
    "reports/v29/README.md",
    "reports/v29/v29_tables.md",
    "reports/v29/v29_equivalence_full.json",
    "reports/v29/v29_equivalence_full_runs.csv",
    "reports/v29/v29_duration_selection.csv",
    "reports/v29/v29_duration_selection.json",
    "reports/v29/v29_duration_returns.csv",
    "reports/v29/v29_sa1_returns.csv",
    "reports/v29/v29_sa1_selection.csv",
    "reports/v29/v29_sa1_selection.json",
    "reports/v30/README.md",
    "reports/v30/v30_cabs_returns.csv",
    "reports/v30/v30_cabs_choices.csv",
    "reports/v30/v30_cabs_empirical_v1_returns.csv",
    "reports/v30/v30_cabs_empirical_v1_choices.csv",
    "reports/v30/v30_cabs_v2_prior_returns.csv",
    "reports/v30/v30_cabs_run.json",
    "reports/v30/v30_onset_hazard.csv",
    "reports/v30/v30_onset_hazard.json",
    "reports/v30/v30_representation_gap.csv",
    "reports/v30/v30_representation_gap_summary.csv",
    "reports/v30/v30_representation_gap.json",
    "docs/v30_advantage_equivalence.md",
    "scripts/v30_cabs_run.py",
    "scripts/v30_onset_hazard.py",
    "scripts/v30_representation_gap.py",
    "tests/test_v30.py",
    "scripts/report_v30.py",
    "reports/v31/README.md",
    "reports/v31/v31_search.json",
    "reports/v31/v31_search.csv.gz",
    "reports/v31/v31_search_general.json",
    "reports/v31/v31_search_general.csv.gz",
    "reports/v31/v31_vertex_search.json",
    "reports/v31/v31_minimal_certificate.json",
    "reports/v31/v31_vertex_search.csv.gz",
    "scripts/v31_representability.py",
    "scripts/v31_representability_general.py",
    "scripts/v31_counterexample_enum.py",
    "scripts/v31_minimal_certificate.py",
    "reports/v32/README.md",
    "reports/v32/v32_realizable_search.csv",
    "reports/v32/v32_realizable_search.json",
    "reports/v32/v32_bounded_gap.json",
    "scripts/v32_realizable_gap.py",
    "scripts/v32_bounded_gap.py",
    "tests/test_v32.py",
    "reports/v33/README.md",
    "reports/v33/v33_three_band_certificate.json",
    "reports/v33/v33_gap_scan.csv",
    "reports/v33/v33_gap_scan.json",
    "reports/v33/v33_gap_scan_summary.csv",
    "reports/v33/v33_fixed_ladder_scan.csv",
    "reports/v33/v33_fixed_ladder_scan.json",
    "reports/v33/v33_minimal_shielding.csv",
    "reports/v33/v33_minimal_shielding.json",
    "reports/v33/v33_quantitative_gap.json",
    "reports/v33/v33_monotone_scan.csv",
    "reports/v33/v33_monotone_scan.json",
    "reports/v33/v33_monotone_scan_summary.csv",
    "scripts/v33_quantitative_gap.py",
    "scripts/v33_monotone_scan.py",
    "scripts/v33_three_band_counterexample.py",
    "scripts/v33_gap_scan.py",
    "scripts/v33_fixed_ladder_scan.py",
    "scripts/v33_minimal_shielding.py",
    "tests/test_v33.py",
    "reports/v34/README.md",
    "reports/v34/v34_fixed_ladder_search.csv",
    "reports/v34/v34_fixed_ladder_search.json",
    "docs/v34_shield_representability.md",
    "scripts/v34_fixed_ladder_search.py",
    "tests/test_v34.py",
    "reports/v35/README.md",
    "reports/v35/literature_review.md",
    "reports/v35/experiments.md",
    "docs/paper/related_work_v35.md",
    "scripts/v35_common.py",
    "scripts/v35_e1_band_gap.py",
    "scripts/v35_e2_fixed_ladder.py",
    "scripts/v35_e3_general_ladder.py",
    "scripts/v35_e4_full_lp.py",
    "scripts/v35_e5_economic.py",
    "scripts/v35_e6_pear.py",
    "scripts/v35_e7_minimal_shield.py",
    "tests/test_v35.py",
    "tests/test_v37.py",
    "tests/test_v38.py",
    "tests/test_v39.py",
    "tests/test_v40.py",
    "tests/test_v41.py",
    "tests/test_v42.py",
    "tests/test_v43.py",
    "tests/test_v44.py",
    "reports/v45/README.md",
    "scripts/v45_cvar_exact.py",
    "scripts/v45_threshold_audit.py",
    "reports/v45/v45_cvar_exact.json",
    "reports/v45/v45_threshold_audit.json",
    "reports/v45/v45_threshold_events.csv",
    "reports/v45/v45_threshold_days.csv",
    "reports/v45/v45_threshold_gains.csv",
    "tests/test_v45.py",
    "src/solar_bidding/scenario_lp.py",
    "scripts/v25_common.py",
    "reports/v35/v35_e1_band_gap.csv",
    "reports/v35/v35_e1_band_gap.json",
    "reports/v35/v35_e1_band_gap_summary.csv",
    "reports/v35/v35_e2_fixed_ladder.csv",
    "reports/v35/v35_e2_fixed_ladder.json",
    "reports/v35/v35_e2_fixed_ladder_summary.csv",
    "reports/v35/v35_e3_general_ladder.csv",
    "reports/v35/v35_e3_general_ladder.json",
    "reports/v35/v35_e3_general_ladder_summary.csv",
    "reports/v35/v35_e4_full_lp.csv",
    "reports/v35/v35_e4_full_lp.json",
    "reports/v35/v35_e5_economic.csv",
    "reports/v35/v35_e5_economic.json",
    "reports/v35/v35_e5_summary.csv",
    "reports/v35/v35_e6_pear.json",
    "reports/v35/v35_e7_minimal_shield.csv",
    "reports/v35/v35_e7_minimal_shield.json",
    "docs/v35_prefix_ladder_theorem.md",
    "scripts/v35_e8_prefix_search.py",
    "scripts/v35_e9_cvar_inverse.py",
    "scripts/v35_e10_dabnet_curve.py",
    "reports/v35/v35_e8_prefix_search.csv",
    "reports/v35/v35_e8_prefix_search.json",
    "reports/v35/v35_e9_cvar_inverse.csv",
    "reports/v35/v35_e9_cvar_inverse.json",
    "reports/v35/v35_e9_cvar_inverse_summary.csv",
    "reports/v35/v35_e10_dabnet_curve.json",
    "scripts/v35_e11_active_set.py",
    "scripts/v35_e12_real_20band.py",
    "scripts/v35_e12_real_20band_grid.py",
    "scripts/v35_e13_december_check.py",
    "reports/v35/v35_e11_active_set.csv",
    "reports/v35/v35_e11_active_set.json",
    "reports/v35/v35_e12_real_20band.json",
    "reports/v35/v35_e12_real_20band_grid.csv",
    "reports/v35/v35_e12_real_20band_grid.json",
    "reports/v35/v35_e13_december_check.json",
    "scripts/v35_e14_monotonicity.py",
    "reports/v35/v35_e14_monotonicity.json",
    "scripts/v35_e15_cap_grid.py",
    "reports/v35/v35_e15_cap_grid.csv",
    "reports/v35/v35_e15_cap_grid.json",
    "reports/v36/README.md",
    "scripts/v36_exact_check.py",
    "scripts/v36_e15_consistent.py",
    "reports/v36/v36_exact_check.json",
    "scripts/v36_occ_check.py",
    "reports/v36/v36_occ_check.json",
    "reports/v36/v36_e15_consistent.csv",
    "reports/v36/v36_e15_consistent.json",
    "scripts/v36_general_h_robustness.py",
    "reports/v36/v36_general_h_robustness.json",
    "reports/v37/README.md",
    "scripts/v37_cap_certificate.py",
    "reports/v37/v37_cap_certificate.json",
    "reports/v38/README.md",
    "scripts/v38_full_model_certificate.py",
    "reports/v38/v38_full_model_certificate.json",
    "reports/v39/README.md",
    "scripts/v39_certificate_guided_cap.py",
    "reports/v39/v39_certificate_guided_cap.csv",
    "reports/v39/v39_certificate_guided_cap_summary.csv",
    "reports/v39/v39_loeo_selection.csv",
    "reports/v39/v39_expanding_window_selection.csv",
    "reports/v39/v39_certificate_guided_cap.json",
    "scripts/v39_single15k_exception.py",
    "reports/v39/v39_single15k_exception.json",
    "reports/v40/README.md",
    "scripts/v40_structural_completion.py",
    "reports/v40/v40_structural_completion.json",
    "reports/v41/README.md",
    "scripts/v41_twenty_band_completion.py",
    "reports/v41/v41_twenty_band_completion.csv",
    "reports/v41/v41_twenty_band_completion.json",
    "reports/v42/README.md",
    "scripts/v42_separation_completion.py",
    "reports/v42/v42_separation_completion.csv",
    "reports/v42/v42_separation_completion.json",
    "reports/v43/README.md",
    "scripts/v43_causal_dynamic_cap.py",
    "reports/v43/v43_causal_dynamic_cap.csv",
    "reports/v43/v43_causal_dynamic_cap_summary.csv",
    "reports/v43/v43_causal_dynamic_cap.json",
    "reports/v44/README.md",
    "scripts/v44_causal_reserve_mpc.py",
    "reports/v44/v44_causal_reserve_mpc.csv",
    "reports/v44/v44_causal_reserve_mpc_summary.csv",
    "reports/v44/v44_causal_reserve_mpc.json",
    "scripts/v35_e17_smooth_v0.py",
    "reports/v35/v35_e17_smooth_v0.csv",
    "reports/v35/v35_e17_smooth_v0.json",
    "tests/test_v31.py",
    "reports/v29/v29_objective_summary.csv",
    "reports/v29/v29_objective_subsets.csv",
    "reports/v29/v29_objective_selection.json",
    "reports/v29/qld1_catalog.csv",
    "reports/v29/qld1_catalog.json",
    "reports/v29/sa1_catalog.csv",
    "reports/v29/sa1_catalog.json",
    ".github/workflows/tests.yml",
    "scripts/verify_manifest.py",
    "reports/v27/v27_frozen_selections.json",
    "reports/v27/v27_independent_returns.csv",
    "reports/v27/v27_independent_returns.json",
    "reports/v27/v27_independent_pivot.csv",
    "reports/v27/v27_independent_scalar.csv",
    "reports/v27/v27_independent_scalar_new.csv",
    "reports/v27/v27_calm_returns.csv",
    "reports/v27/v27_independent_selection.csv",
    "reports/v27/v27_independent_selection.json",
    "reports/v27/v27_independent_loo.csv",
    "reports/v27/v27_independent_bootstrap.csv",
    "reports/v27/v27_rank_bootstrap.csv",
    "reports/v27/v27_rank_bootstrap.json",
    "reports/v27/v27_independent_reweighting_indep8.csv",
    "reports/v27/v27_independent_reweighting_indep7_nocalm.csv",
    "reports/v27/v27_independent_reweighting_indep8_plus_oct.csv",
    "reports/v27/v27_independent_reweighting_ten_plus_2024.csv",
    "reports/v27/v27_grid_independent.json",
    "reports/v27/v27_grid_independent_pivot.csv",
    "reports/v27/v27_grid_independent_returns.csv",
    "reports/v27/v27_grid_selection.json",
    "reports/v27/v27_grid_selection_validation.csv",
    "reports/v27/v27_grid_selected_test.csv",
    "reports/v27/v27_grid_top_test.csv",
    "reports/v27/v27_grid_top_test.json",
    "reports/v27/v27_grid_top_test_returns.csv",
    "data/expanded/v27_events/README.md",
    "data/expanded/v27_events/catalog.csv",
    "data/expanded/v27_events/catalog_monthly.csv",
    "data/expanded/v27_events/catalog_monthly_2024_2025.csv",
    "data/expanded/v27_events/event_table.csv",
    "data/expanded/v27_events/validation_block.json",
    "data/expanded/v27_events/validation_candidates.csv",
    "data/expanded/v27_events/test_catalog.csv",
    "data/expanded/v27_events/test_candidates.csv",
    "data/expanded/v27_events/source_inventory.json",
    "data/expanded/v27_events/build_manifest.json",
    "data/expanded/v27_events/catalog_metadata.json",
    "data/expanded/v27_events/price_month_audit.csv",
]
FIGURES = [
    "fig_v27_rank.png",
    "fig_v27_normalized.png",
    "fig_v27_selection.png",
    "fig_v27_independent.png",
    "fig_v27_null.png",
    "fig_v27_grid.png",
]
V28_FIGURES = [
    "fig_v28_normalization.png",
    "fig_v28_dass.png",
    "fig_v28_equivalence.png",
]
V29_FIGURES = [
    "fig_v29_duration.png",
    "fig_v29_equivalence.png",
]
V30_FIGURES = [
    "fig_v30_cabs.png",
    "fig_v30_onset.png",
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
        if "GPT_Notes/" not in line and MANIFEST_RELATIVE not in line
    )


def main() -> None:
    artifacts = {}
    for relative in FILES + [f"reports/v27/figures/{name}" for name in FIGURES]:
        path = ROOT / relative
        if path.exists():
            artifacts[relative] = {"sha256": sha(path), "bytes": path.stat().st_size}
    for name in V28_FIGURES:
        path = ROOT / "reports/v28/figures" / name
        if path.exists():
            artifacts[str(path.relative_to(ROOT))] = {
                "sha256": sha(path),
                "bytes": path.stat().st_size,
            }
    for name in V29_FIGURES:
        path = ROOT / "reports/v29/figures" / name
        if path.exists():
            artifacts[str(path.relative_to(ROOT))] = {
                "sha256": sha(path),
                "bytes": path.stat().st_size,
            }
    for name in V30_FIGURES:
        path = ROOT / "reports/v30/figures" / name
        if path.exists():
            artifacts[str(path.relative_to(ROOT))] = {
                "sha256": sha(path),
                "bytes": path.stat().st_size,
            }
    for path in sorted((ROOT / "data/expanded").glob("sa1_*/quality.json")):
        artifacts[str(path.relative_to(ROOT))] = {
            "sha256": sha(path),
            "bytes": path.stat().st_size,
        }
        manifest_path = path.parent / "manifest.json"
        if manifest_path.exists():
            artifacts[str(manifest_path.relative_to(ROOT))] = {
                "sha256": sha(manifest_path),
                "bytes": manifest_path.stat().st_size,
            }
    for path in sorted((ROOT / "data/expanded/v27_events").glob("v27_val_*/quality.json")):
        artifacts[str(path.relative_to(ROOT))] = {
            "sha256": sha(path),
            "bytes": path.stat().st_size,
        }
        manifest = path.parent / "manifest.json"
        if manifest.exists():
            artifacts[str(manifest.relative_to(ROOT))] = {
                "sha256": sha(manifest),
                "bytes": manifest.stat().st_size,
            }
    payload = dict(
        schema_version=1,
        catalog=dict(
            path="data/expanded/v27_events/catalog.csv",
            episodes=148,
            severe_5k_intervals=543,
            severe_15k_intervals=155,
            period=["2021-01", "2025-10"],
        ),
        three_event_block=["feb_2025_long", "apr_2025", "oct_2025"],
        independent_block=[
            "v27_val_2024_01_long_moderate",
            "v27_val_2024_05_long_highopp",
            "v27_val_2024_06_calm",
            "v27_val_2024_09_single15k",
            "v27_val_2024_11_long",
            "v27_val_2024_12_short",
            "v27_val_2025_03_cluster",
            "v27_val_2025_05_long",
        ],
        primary_protocol=dict(
            name="independent8_normalized_mean_min",
            ladder=[[350.0, 4.0], [1500.0, 4.0], [5000.0, 4.0], [15000.0, 0.0]],
            test_mean=13194.037613,
            test_regret_scalar=-1521.548471,
            rank_spearman=0.565,
            rank_p=0.035,
        ),
        clean_six=[
            "v27_val_2025_02_short",
            "v27_val_2025_03_cluster",
            "v27_val_2025_04_short",
            "v27_val_2025_05_long",
            "v27_val_2025_10_single20k",
            "sep_2025",
        ],
        highopp_seven=[
            "v27_val_2025_02_short",
            "v27_val_2025_03_cluster",
            "v27_val_2025_04_short",
            "v27_val_2025_05_long",
            "v27_val_2025_06_long_highopp",
            "v27_val_2025_10_single20k",
            "sep_2025",
        ],
        test_events=[
            "nov_2025_stress",
            "dec_2025_calm",
            "dec_2025_stress",
            "jan_2026",
            "feb_2026",
            "mar_2026",
            "apr_2026",
            "jun_2026",
            "jul_2026",
            "aug_2026",
            "sep_2026",
            "oct_2026_stress",
            "oct_2026_calm",
            "nov_2026",
        ],
        artifacts=artifacts,
        code_commit=git(["rev-parse", "HEAD"]),
        dirty_tree=visible_dirty_tree(),
        working_tree_diff_sha256=hashlib.sha256(
            subprocess.check_output(
                ["git", "diff", "HEAD", "--", ".", f":(exclude){MANIFEST_RELATIVE}"],
                cwd=ROOT,
            )
        ).hexdigest(),
        python=sys.version,
        platform=platform.platform(),
        packages=dict(
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            torch=torch.__version__,
        ),
        notes=[
            "The 2026-12-01..07 prospective window is pre-registered and not yet published.",
            "The three-event block has no rank information; the clean six-event block restores it but overlaps V26 validation.",
            "The independent 2024 block ranks the ladders at rho=0.565 and selects 4/4/4/0 (+1,522).",
            "Calm support is the stabilizer; without it the rule over-protects to 12/8/4/0.",
            "The 2024-01 long-moderate event is a null separator.",
            "The rank-correlation event bootstrap is positive in 82.0% of resamples.",
            "The 210-grid selects 6/6/6/2 (+1,269), a near-tie with 4/4/4/0; the exact ladder is not identified.",
            "V28 corrects the two invalid V27 lower bounds; the realized 288/40,261 pair is a non-certification diagnostic.",
            "The ten-event independent block gives rho=0.824, bootstrap median 0.670, 97.3% positive, 4/4/4/0 selected 53.7%.",
            "Normalization is target weighting: ratio selects 4/4/4/0; median scale selects 12/8/4/0.",
            "DASS does not beat random/chronological coverage designs; the missing January-2026 event cannot be manufactured.",
            "V29: 2024-05 separates all 210 ladders; Jan 2026 collapses them to 155 classes (largest 10).",
            "V29: duration flips the optimal ladder; 10 MWh loses 3,489 vs scalar, 40 MWh mild is best.",
            "V29: SA1 scalar dominates every NSW1 ladder; ladder-only loses 29,014 AUD/event.",
            "V29: corrected sign consistency is 0.667 (size 6) and 0.5 (size 8); rank stability is negative.",
            "V30: CABS averages 24,597 vs 57,106 for scalar over 41 events and wins 23/41.",
            "V30: 61.4% of onsets begin from a zero-severity trailing day; causal abstention cannot cover them.",
            "V30: the reserve-dual-step representation claim was invalid; the step test is withdrawn.",
            "V31: the one-sided 650 vs -20.58 pair is not jointly shield-realizable; V32 two-sided test finds 0 genuine gaps in 22,734 pairs.",
            "V32: bounded admissible classes [0,20300], [0,10000], [-1000,20300] also find 0 genuine gaps in the two-band class.",
            "V33: a genuine three-band state-dependent shield gap exists for every cap c<5 (750 vs 1750); fixed reserve ladders show 0 gaps in 2,458 cells.",
            "V33: the best common concave value incurs 166.67 AUD objective regret at each state; monotone adaptive shields still gap 3000/3000.",
            "V34: exact c<5 theorem; fixed reserve ladders show 0 gaps in 2,877 sampled cells (conjecture, not theorem).",
            "V35: wide literature review; qualitative constraints-vs-values claim is owned by revealed preference, reward expressivity and feasible-region IO; the exact battery separation, 166.67 objective regret and fixed-vs-adaptive principle remain ours.",
            "V35 experiments: corrected the V32/V33 finite-point concavity LP; analytic V33 certificate reproduced (166.67 AUD). Directed 20-band/10-scenario gap 100/100; fixed ladders 0 genuine gaps in 311+588+4603+5420 cells; all-binding theorem proven and general prefix-ladder theorem conditional on Lemma 3 (post-energy monotonicity, 0/10,622 piecewise-linear + 0/176 smooth-V0 boundary cells); charging can absorb the gap; full CVaR inverse test 0/111 (0/80 discharge-only); real 20-band curve: V35 30/30 model mismatch; V36 fixes MW/MWh, occurrence supergradients, and production cash in both target and inverse; production-consistent same-model exact test 24/30 binding caps non-representable, fixed ladder 0/5, caps bind exactly, single15k representable exception; V37 minimal 3-band production-consistent certificate: explicit contradiction with 57.48 AUD margin, Phase-I slack 4.87, max-regret LP 4.91; V38 corrected after audit: first inverse inequality was reversed; 800/1875 CVaR certificates withdrawn; zero+mid pair feasible with V(E)=1000E; valid mean-objective full-model certificate with production cash, charging, and degradation has slack 18.41 AUD over the 17-candidate set, with a compact two-candidate pair and Farkas dual witness; CVaR case open (extreme-weight 14.82, mixed-weight grid no lower, not a proof); V39 is retrospective, not causal: representability filter is a diagnostic, explicit caps are implementable with the shield, leave-one-event-out and chronological expanding-window causal selectors choose scalar at every event, retrospective largest-cap filter +388 AUD (+0.4%, one event), unfiltered cap 80,933; V40 certificate-guided structural completion: corrected mean-objective certificate identifies 9 blockers, minimal completion is discharge cap + top-band cap, completed candidate set has mean-objective slack 0; V41 threshold completion withdrawn: the strict <5732.35 test was identical to <5000, and filtering simplex vertices was not the constrained polytope; V43 causal dynamic cap: five SOC/trailing-price rules all underperform scalar (best 63,795 vs 96,032 AUD/event), closing the heuristic dynamic-cap branch; V44 causal hourly reserve MPC with paired LCB fallback: conservative kappa=2 stays exactly at scalar, aggressive variants lose (kappa=1 mean 79,747, kappa=0.5 mean 13,555), no economic improvement; representation is not economic improvement; V42.1 exact normal-cone LP over vertices of the capped polytope: 30/30 E15 cells capped-optimal; original cap sufficient but not minimal; 24/24 minimal-shield completed, 0 failures; minimal thresholds 333.21 AUD/MWh (7 capped bands, 112 vertices) and 627.04 (9 capped bands, 120 vertices); immediately lower thresholds fail with positive slack (May 2024 242.90 slack 1.386; Nov 2024 457.09 slack 12.795); V/g/points certificates saved; V40 corrected joint check: original cap C1 alone implements the target, fixed-value C1+C2 not globally minimal; single15k exact slack 0 with near-linear V (max residual 7.60 vs 37.77); prefix cross-coordinate proof insufficient (within-state kink superposition and cross-state nonbinding effects), all-binding result downgraded to conditional: KKT/normal-cone step valid, slope-monotonicity lemma open, 0/10,622 exact scans stand; general prefix conjecture open; new direction certificate-guided structural policy completion; general-H 0/300 robust (three raw cases at HiGHS floor, 0/30 perturbations survive); corrected cap units: 2/4 MWh caps were non-binding (max lower-band discharge 0.4386 MWh), best binding cap 0.05 MWh earns 80,933 AUD/event vs 51,050 fixed and 96,032 scalar; PEAR local projection zero at the gap-exposing perturbation; minimal shield is one row q1+q2<=c; DAB-Net shape is state-invariant (not the V33 object); December window frozen and provenance-checked. All-binding prefix-ladder theorem proven in docs/v35_prefix_ladder_theorem.md.",
            "The test panel is reused; this is chronological, not project-blind.",
            "V45: exact finite-candidate mixed-CVaR certificate 382/21 = 18.190476 AUD over the V38 17-candidate set; one worst-scenario selector per bid, mean value included, -M z sign; fixed-selection LP agrees to 6.8e-14; beta=0 cross-check returns 18.414742952064728; continuous-model extension remains open (fractional bid witness 315.09 AUD).",
            "V45 threshold audit: r16_t627 gains +2,198.001 AUD/event and +314.000 AUD/day over scalar R=16, 3 positive/29 zero/3 negative days, iid 95% CI [-607.457, 1436.863], event-cluster [0.000, 633.969], day CVaR95 -4,685.037; thresholds 351/627/1500 are bid-equivalent on GRID6; r20_t627 also has an event loss and intervals including zero; no economic improvement certified.",
        ],
    )
    (OUT / "v27_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "commit": payload["code_commit"],
                "artifacts": len(artifacts),
                "catalog_episodes": payload["catalog"]["episodes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
