"""Check report contrasts, decision and score decomposition against audited runs."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_selector"


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-10)


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    m = pd.read_csv(OUT / "validation_metrics.csv").set_index(
        ["variant", "seed", "case"]
    )
    b = pd.read_csv(OUT / "validation_baselines.csv").set_index(["expert", "case"])
    cases = pd.read_csv(OUT / "case_contrasts.csv")
    assert len(cases) == 72
    for row in cases.itertuples():
        a = m.loc[("fqi", row.seed, row.case)]
        baseline = (
            b.loc[(row.reference, row.case)]
            if row.reference
            in ["energy_only", "joint_nominal", "q_persistence", "fixed_mark"]
            else m.loc[(row.reference, row.seed, row.case)]
        )
        for destination, source in [
            ("delta_value_aud", "net_value_aud"),
            ("delta_daily_cvar_loss_75_aud", "daily_cvar_loss_75_aud"),
            ("delta_worst_daily_incremental_aud", "worst_daily_incremental_aud"),
        ]:
            close(getattr(row, destination), a[source] - baseline[source])
    seed = pd.read_csv(OUT / "seed_contrasts.csv")
    assert len(seed) == 18
    for row in seed.itertuples():
        values = cases[
            (cases.seed == row.seed)
            & (cases.reference == row.reference)
            & (cases.case != "none")
        ]
        close(row.delta_value_aud, values.delta_value_aud.mean())
    medians = pd.read_csv(OUT / "median_contrasts.csv")
    for row in medians.itertuples():
        values = seed[seed.reference == row.reference].delta_value_aud.to_numpy()
        close(
            [
                row.median_paired_delta_aud,
                row.minimum_paired_delta_aud,
                row.maximum_paired_delta_aud,
            ],
            [np.median(values), values.min(), values.max()],
        )
        assert row.positive_seeds == int((values > 0).sum())
    means = pd.read_csv(OUT / "iid_seed_means.csv")
    expected = (
        m.reset_index()
        .query("case != 'none'")
        .groupby(["variant", "seed"])
        .mean(numeric_only=True)
    )
    for row in means.itertuples():
        close(row.net_value_aud, expected.loc[(row.variant, row.seed)].net_value_aud)
    shares = pd.read_csv(OUT / "choice_shares.csv")
    assert len(shares) == 144
    for _, part in shares.groupby(["variant", "seed", "case"]):
        assert part["count"].sum() == 2016
        close(part.fraction.sum(), 1.0)
    diagnostic = pd.read_csv(OUT / "score_scale_diagnostics.csv")
    assert len(diagnostic) == 18
    close(
        diagnostic.weighted_total_score_variance,
        diagnostic.weighted_common_score_variance
        + diagnostic.weighted_advantage_variance,
    )
    summary = json.loads((OUT / "summary.json").read_text())
    decision = json.loads((OUT / "decision.json").read_text())
    assert summary["promotion"] is False and decision["promote"] is False
    assert not summary["fresh_test_acquired"]
    close(summary["median_iid_values_aud"]["fqi"], decision["median_fqi_iid_value_aud"])
    for v, value in summary["median_iid_values_aud"].items():
        close(value, means[means.variant == v].net_value_aud.median())
    counts = pd.read_csv(OUT / "training_counts.csv")
    assert counts.states.sum() == 6957 and counts.sampled_origins.sum() == 773
    assert counts.teacher_transitions.sum() == 55656
    close(summary["training_solves"], counts.unique_solves.sum())
    result = dict(
        status="passed",
        case_contrasts=72,
        seed_contrasts=18,
        median_contrasts=6,
        choice_share_rows=144,
        score_diagnostic_rows=18,
        promotion=False,
        fresh_test_acquired=False,
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
