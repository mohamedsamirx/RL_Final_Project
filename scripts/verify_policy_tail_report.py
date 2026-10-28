"""Check report rankings and case-prefix endpoints against audited tail artifacts."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/policy_tail"
EXPERTS = ["energy_only", "joint_nominal", "q_persistence", "fixed_mark"]


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    s = pd.read_csv(
        OUT / "state_tail_scores.csv", float_precision="round_trip"
    ).set_index("sample_id")
    r = pd.read_csv(OUT / "report_rank_comparison.csv", float_precision="round_trip")
    assert len(r) == 3006 and not r.duplicated(["sample_id", "horizon_intervals"]).any()
    for _, row in r.iterrows():
        x = s.loc[row.sample_id]
        m = np.array([x[f"M1_expected_{e}_aud"] for e in EXPERTS])
        prefix = (
            "Q24_expected" if row.horizon_intervals == 24 else "Q12_prefix_expected"
        )
        q = np.array([x[f"{prefix}_{e}_aud"] for e in EXPERTS])
        mw = np.flatnonzero(m.max() - m <= 1e-6)
        qw = np.flatnonzero(q.max() - q <= 1e-6)
        shortfall = float(q.max() - q[mw].max())
        assert bool(row.mark_tail_winner_sets_disjoint) == (not bool(set(mw) & set(qw)))
        assert bool(row.material_shortfall_over_1aud) == (shortfall > 1)
        np.testing.assert_allclose(
            row.mark_best_set_tail_shortfall_aud, shortfall, atol=1e-10, rtol=1e-12
        )
        np.testing.assert_allclose(
            row.tail_correction_span_aud, np.ptp(q - m), atol=1e-10, rtol=1e-12
        )
        for name, index in [
            ("old_fqi", EXPERTS.index(x.old_fqi_selected_expert)),
            ("advantage", EXPERTS.index(x.advantage_selected_expert)),
            ("joint", 1),
        ]:
            np.testing.assert_allclose(
                row[f"{name}_gap_aud"], q.max() - q[index], atol=1e-10, rtol=1e-12
            )
    summary = pd.read_csv(
        OUT / "report_horizon_summary.csv", float_precision="round_trip"
    )
    assert len(summary) == 2
    for _, row in summary.iterrows():
        p = r[r.horizon_intervals == row.horizon_intervals]
        assert row.state_occurrences == len(p) == 1503
        assert row.disjoint_winner_sets == p.mark_tail_winner_sets_disjoint.sum()
        assert row.material_shortfalls_over_1aud == p.material_shortfall_over_1aud.sum()
        for label in ["old_fqi", "advantage", "joint"]:
            np.testing.assert_allclose(
                row[f"mean_{label}_gap_aud"], p[f"{label}_gap_aud"].mean(), atol=1e-12
            )
    case = json.loads((OUT / "case_probe_verification.json").read_text())
    assert case["status"] == "passed"
    c = pd.read_csv(
        OUT / "candidate_comparison.csv", float_precision="round_trip"
    ).set_index(["sample_id", "expert"])
    cp = pd.read_csv(OUT / "case_expected_prefixes.csv", float_precision="round_trip")
    for _, row in cp[cp.interval_number.isin([1, 12, 24])].iterrows():
        field = {
            1: "M1_expected_aud",
            12: "Q12_prefix_expected_aud",
            24: "Q24_expected_aud",
        }[row.interval_number]
        np.testing.assert_allclose(
            row.marked_aud,
            c.loc[(row.sample_id, row.expert), field],
            atol=1e-8,
            rtol=1e-12,
        )
    source_count = {}
    for f in ["spec.json", "case_probe_spec.json"]:
        sources = json.loads((OUT / f).read_text())["source_hashes"]
        source_count[f] = len(sources)
        for path, h in sources.items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
    for stem in [
        "ranking_and_inventory",
        "local_shortfall_comparison",
        "path_local_shortfalls",
        "material_case_traces",
    ]:
        for ext in ["png", "pdf"]:
            assert (OUT / f"{stem}.{ext}").stat().st_size > 1000
    result = dict(
        status="passed",
        ranking_rows=len(r),
        horizon_rows=len(summary),
        case_origins=case["representative_origins"],
        case_endpoint_checks=int(len(cp[cp.interval_number.isin([1, 12, 24])])),
        source_counts=source_count,
        figure_pairs=4,
        checks=[
            "direct_winner_set_and_cost_reconstruction",
            "conditional_score_gaps",
            "horizon_aggregates",
            "case_endpoints",
            "locked_sources",
            "figure_exports",
        ],
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
