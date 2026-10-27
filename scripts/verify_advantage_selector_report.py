"""Check every report comparison against audited policy outcomes."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/advantage_selector"
REF = ROOT / "reports/expert_selector"


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-10)


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    current = pd.read_csv(OUT / "validation_metrics.csv").set_index(
        ["variant", "seed", "case"]
    )
    old = pd.read_csv(REF / "validation_metrics.csv").set_index(
        ["variant", "seed", "case"]
    )
    fixed = pd.read_csv(REF / "validation_baselines.csv").set_index(["expert", "case"])
    contrast = pd.read_csv(OUT / "case_contrasts.csv")
    assert len(contrast) == 96
    for row in contrast.itertuples():
        p = current.loc[("adv_fqi", row.seed, row.case)]
        if row.reference == "old_fqi":
            b = old.loc[("fqi", row.seed, row.case)]
        elif row.reference in [
            "energy_only",
            "joint_nominal",
            "q_persistence",
            "fixed_mark",
        ]:
            b = fixed.loc[(row.reference, row.case)]
        else:
            b = current.loc[(row.reference, row.seed, row.case)]
        close(row.delta_value_aud, p.net_value_aud - b.net_value_aud)
        close(
            row.delta_daily_cvar_loss_75_aud,
            p.daily_cvar_loss_75_aud - b.daily_cvar_loss_75_aud,
        )
    paired = pd.read_csv(OUT / "seed_contrasts.csv")
    assert len(paired) == 24
    for row in paired.itertuples():
        x = contrast[
            (contrast.seed == row.seed)
            & (contrast.reference == row.reference)
            & (contrast.case != "none")
        ]
        close(row.delta_value_aud, x.delta_value_aud.mean())
    med = pd.read_csv(OUT / "median_contrasts.csv")
    assert len(med) == 8
    for row in med.itertuples():
        values = paired[paired.reference == row.reference].delta_value_aud.to_numpy()
        close(
            [row.median_paired_delta_aud, row.minimum_delta_aud, row.maximum_delta_aud],
            [np.median(values), values.min(), values.max()],
        )
        assert row.positive_seeds == int((values > 0).sum())
    families = pd.read_csv(OUT / "family_summary.csv")
    assert len(families) == 5
    for row in families.itertuples():
        table = (
            old.reset_index().query("variant == 'fqi'")
            if row.family == "old_fqi"
            else current.reset_index().query("variant == @row.family")
        )
        values = (
            table[table.case != "none"].groupby("seed").net_value_aud.mean().to_numpy()
        )
        close(
            [
                row.median_iid_value_aud,
                row.minimum_iid_value_aud,
                row.maximum_iid_value_aud,
                row.seed_range_aud,
            ],
            [np.median(values), values.min(), values.max(), np.ptp(values)],
        )
    fit = pd.read_csv(OUT / "shared_first_target_fit.csv")
    assert len(fit) == 18
    close(fit.weighted_fit_mse, fit.common_fit_mse + fit.advantage_fit_mse)
    close(fit.pairwise_gap_fit_mse, 2 * fit.advantage_fit_mse)
    agreement = pd.read_csv(OUT / "common_state_disagreement.csv")
    assert len(agreement) == 30
    assert (
        (agreement.weighted_control_disagreement >= 0)
        & (
            agreement.weighted_control_disagreement
            <= agreement.weighted_label_disagreement + 1e-12
        )
    ).all()
    d = json.loads((OUT / "decision.json").read_text())
    assert d["promote"] is False and d["conditional_test_acquired"] is False
    close(
        d["median_adv_iid_value_aud"],
        families.set_index("family").loc["adv_fqi"].median_iid_value_aud,
    )
    result = dict(
        status="passed",
        case_contrasts=96,
        paired_seed_contrasts=24,
        median_contrasts=8,
        family_summaries=5,
        shared_target_rows=18,
        agreement_rows=30,
        promotion=False,
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
