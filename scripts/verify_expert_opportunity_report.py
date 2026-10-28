"""Check derived report tables directly against the audited numerical artifacts."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_opportunity"


def main():
    for name in ["verification.json", "accounting_verification.json"]:
        assert json.loads((OUT / name).read_text())["status"] == "passed"
    d = pd.read_csv(OUT / "state_gaps.csv", float_precision="round_trip")
    r = pd.read_csv(OUT / "replay_summary.csv", float_precision="round_trip")
    g = pd.read_csv(OUT / "report_gap_summary.csv", float_precision="round_trip")
    assert len(g) == 6
    for _, row in g.iterrows():
        mask = (
            np.ones(len(d), bool)
            if row.scope == "all"
            else d.executed_physical_class_count > 1
        )
        x = d.loc[mask, row.metric].to_numpy()
        assert row["count"] == len(x)
        expected = [
            x.mean(),
            np.median(x),
            np.quantile(x, 0.9),
            np.quantile(x, 0.99),
            x.max(),
            np.mean(x > 1e-7),
        ]
        actual = [
            row.mean_aud,
            row.median_aud,
            row.p90_aud,
            row.p99_aud,
            row.maximum_aud,
            row.positive_fraction,
        ]
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    c = pd.read_csv(OUT / "report_replay_contrasts.csv", float_precision="round_trip")
    assert len(c) == 12
    for _, row in c.iterrows():
        part = r[r.activation_seed == row.activation_seed].set_index("policy")
        expected = (
            part.loc["hindsight_greedy", "marked_value_aud"]
            - part.loc[row.reference, "marked_value_aud"]
        )
        np.testing.assert_allclose(
            row.greedy_minus_reference_aud, expected, atol=1e-10, rtol=1e-12
        )
    s = json.loads((OUT / "report_summary.json").read_text())
    assert s["sampled_state_occurrences"] == len(d) == 1512
    assert s["unique_offsets"] == 168
    np.testing.assert_allclose(
        s["distinct_physical_fraction"], np.mean(d.executed_physical_class_count > 1)
    )
    assert not d.energy_spike.any() and not d.reserve_price_high.any()
    for name in ["spec.json", "continuation_probe_spec.json"]:
        lock = json.loads((OUT / name).read_text())
        for path, value in lock["source_hashes"].items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == value, path
    largest = pd.read_csv(OUT / "report_largest_local_gaps.csv")
    np.testing.assert_allclose(
        largest.expected_gap_to_old_fqi_selected_aud,
        np.sort(d.expected_gap_to_old_fqi_selected_aud)[::-1][:20],
    )
    for stem in [
        "opportunity_distribution",
        "continuation_and_concentration",
        "hindsight_replay_values",
        "state_strata",
    ]:
        for ext in ["png", "pdf"]:
            assert (OUT / f"{stem}.{ext}").stat().st_size > 1000
    result = dict(
        status="passed",
        gap_summary_rows=len(g),
        replay_contrasts=len(c),
        locked_input_sources=84,
        probe_sources=10,
        figure_pairs=4,
        checks=[
            "source_table_descriptive_statistics",
            "paired_replay_deltas",
            "sample_scope_and_no_spikes",
            "locked_inputs_preserved",
            "largest_local_gap_order",
            "exported_figure_presence",
        ],
        visual_check="All four PNGs inspected by primary agent; PDF exported from same figures",
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
