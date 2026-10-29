"""Independent arithmetic and inference checks for the post-fit report artifacts."""

from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from run_expert_selector import load_block
from expert_selector_core import observations

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/rollout_ranker"


def check_hashes(mapping):
    for name, value in mapping.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value, name


def main():
    v = json.loads((OUT / "verification.json").read_text())
    assert v["status"] == "passed"
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    check_hashes(json.loads((OUT / "design_lock.json").read_text())["source_hashes"])
    check_hashes(
        json.loads((OUT / "rank_diagnostic_spec.json").read_text())["source_hashes"]
    )
    m = pd.read_csv(OUT / "validation_metrics.csv", float_precision="round_trip")
    old = pd.read_csv(
        ROOT / "reports/expert_selector/validation_metrics.csv",
        float_precision="round_trip",
    )
    adv = pd.read_csv(
        ROOT / "reports/advantage_selector/validation_metrics.csv",
        float_precision="round_trip",
    )
    fx = pd.read_csv(
        ROOT / "reports/expert_selector/validation_baselines.csv",
        float_precision="round_trip",
    )
    f = pd.read_csv(OUT / "family_summary.csv", float_precision="round_trip")
    for _, row in f.iterrows():
        if row.family in c["learner_variants"]:
            p = (
                m[(m.variant == row.family) & (m.case != "none")]
                .groupby("seed")
                .mean(numeric_only=True)
            )
        elif row.family in ["old_fqi", "adv_fqi"]:
            source = old if row.family == "old_fqi" else adv
            name = "fqi" if row.family == "old_fqi" else "adv_fqi"
            p = (
                source[(source.variant == name) & (source.case != "none")]
                .groupby("seed")
                .mean(numeric_only=True)
            )
        else:
            p = (
                fx[(fx.expert == row.family) & (fx.case != "none")]
                .mean(numeric_only=True)
                .to_frame()
                .T
            )
        np.testing.assert_allclose(
            row.median_iid_value_aud, p.net_value_aud.median(), atol=1e-8
        )
        np.testing.assert_allclose(
            row.median_daily_cvar_loss_aud, p.daily_cvar_loss_75_aud.median(), atol=1e-9
        )
        if pd.notna(row.seed_return_range_aud):
            np.testing.assert_allclose(
                row.seed_return_range_aud,
                p.net_value_aud.max() - p.net_value_aud.min(),
                atol=1e-8,
            )
    contrasts = pd.read_csv(OUT / "case_contrasts.csv", float_precision="round_trip")
    assert len(contrasts) == 108
    for _, row in contrasts.iterrows():
        a = m[
            (m.variant == "q24_gap") & (m.seed == row.seed) & (m.case == row["case"])
        ].iloc[0]
        if row.reference == "old_fqi":
            b = old[
                (old.variant == "fqi")
                & (old.seed == row.seed)
                & (old.case == row["case"])
            ].iloc[0]
        elif row.reference == "adv_fqi":
            b = adv[
                (adv.variant == "adv_fqi")
                & (adv.seed == row.seed)
                & (adv.case == row["case"])
            ].iloc[0]
        elif row.reference in c["learner_variants"]:
            b = m[
                (m.variant == row.reference)
                & (m.seed == row.seed)
                & (m.case == row["case"])
            ].iloc[0]
        else:
            b = fx[(fx.expert == row.reference) & (fx.case == row["case"])].iloc[0]
        np.testing.assert_allclose(
            row.delta_value_aud, a.net_value_aud - b.net_value_aud, atol=1e-8
        )
        np.testing.assert_allclose(
            row.delta_daily_cvar_loss_aud,
            a.daily_cvar_loss_75_aud - b.daily_cvar_loss_75_aud,
            atol=1e-9,
        )
    paired = pd.read_csv(
        OUT / "paired_seed_contrasts.csv", float_precision="round_trip"
    )
    for _, row in paired.iterrows():
        p = contrasts[
            (contrasts.seed == row.seed)
            & (contrasts.reference == row.reference)
            & (contrasts.case != "none")
        ]
        np.testing.assert_allclose(
            row.delta_value_aud, p.delta_value_aud.mean(), atol=1e-8
        )
    medians = pd.read_csv(OUT / "median_contrasts.csv", float_precision="round_trip")
    for _, row in medians.iterrows():
        values = paired.loc[paired.reference == row.reference, "delta_value_aud"]
        np.testing.assert_allclose(
            [row.median_paired_delta_aud, row.minimum_delta_aud, row.maximum_delta_aud],
            [values.median(), values.min(), values.max()],
            atol=1e-8,
        )
    with np.load(OUT / "training_states.npz") as z:
        data = {k: z[k].copy() for k in z.files}
    meta = pd.read_csv(OUT / "training_states.csv")
    july = pd.read_csv(
        ROOT / "reports/policy_tail/state_tail_scores.csv", float_precision="round_trip"
    )
    _, _, _, _, _, context, _ = load_block(c["validation"])
    jx = observations(
        context[july.offset.to_numpy(int)], july.starting_soc_mwh.to_numpy()
    )
    jy = july[[f"Q24_expected_{e}_aud" for e in c["experts"]]].to_numpy()
    saved = pd.read_csv(
        OUT / "rank_diagnostic_predictions.csv.gz",
        float_precision="round_trip",
        dtype={"strict_pair_cycle": "boolean"},
        low_memory=False,
    )
    summaries = pd.read_csv(
        OUT / "rank_diagnostic_summary.csv", float_precision="round_trip"
    )
    assert len(saved) == 176904
    for (scope, name, seed), part in saved.groupby(["scope", "model", "seed"]):
        part = part.sort_values("state_row")
        x, target, weight = (
            (data["X"], data["Q24"], data["weight"])
            if scope == "training_grid"
            else (jx, jy, np.ones(len(july)))
        )
        assert np.array_equal(part.state_row.to_numpy(), np.arange(len(x)))
        folder = (
            OUT / "models"
            if name in c["learner_variants"]
            else ROOT
            / "reports"
            / ("advantage_selector" if name == "adv_fqi" else "expert_selector")
            / "models"
        )
        model = joblib.load(folder / f"{name}_{seed}.joblib")
        score = model.predict(x)
        choice = (score >= score.max(axis=1, keepdims=True) - 1e-9).argmax(axis=1)
        assert np.array_equal(part.choice.to_numpy(), choice)
        expected = target.max(axis=1) - target[np.arange(len(x)), choice]
        np.testing.assert_allclose(
            part.q24_local_gap_aud, expected, atol=1e-8, rtol=1e-12
        )
        np.testing.assert_array_equal(part.weight, weight)
        if name in c["learner_variants"]:
            edges = np.zeros((len(x), 4, 4), dtype=np.int8)
            pair = 0
            for i in range(4):
                for j in range(i + 1, 4):
                    ids = np.zeros((len(x), 6))
                    ids[:, pair] = 1
                    forest = model.forest
                    proba = forest.predict_proba(np.c_[x, ids])
                    pos = np.flatnonzero(forest.classes_ == 1)
                    prob = proba[:, pos[0]] if len(pos) else np.zeros(len(x))
                    edges[:, i, j] = prob > 0.5
                    edges[:, j, i] = prob < 0.5
                    pair += 1
            cycles = np.trace(edges @ edges @ edges, axis1=1, axis2=2) > 0
            assert np.array_equal(part.strict_pair_cycle.to_numpy(bool), cycles)
        for _, summary in summaries[
            (summaries.scope == scope)
            & (summaries.model == name)
            & (summaries.seed == seed)
        ].iterrows():
            mask = np.ones(len(x), bool)
            if scope == "training_grid" and summary.stratum != "all":
                june = meta.timestamp.str.startswith("2025-06-26").to_numpy()
                mask = (
                    june
                    if summary.stratum == "june26"
                    else ~june
                    if summary.stratum == "other_origins"
                    else (meta.week == summary.stratum).to_numpy()
                )
            assert summary.states == int(mask.sum())
            np.testing.assert_allclose(
                summary.raw_mean_gap_aud, expected[mask].mean(), atol=1e-9
            )
            np.testing.assert_allclose(
                summary.weighted_mean_gap_aud,
                np.average(expected[mask], weights=weight[mask]),
                atol=1e-9,
            )
    support = pd.read_csv(OUT / "pair_support_summary.csv")
    for _, row in support.iterrows():
        with np.load(OUT / f"pairs/{row.model}.npz") as z:
            i = z["eligible_state_index"]
            weight = z["weight"]
        june = meta.timestamp.str.startswith("2025-06-26").to_numpy()[i]
        assert row.pair_rows == len(i) and row.informative_states == len(np.unique(i))
        np.testing.assert_allclose(
            row.june26_fraction_total_pair_weight,
            weight[june].sum() / weight.sum(),
            atol=1e-12,
        )
    summary = json.loads((OUT / "report_summary.json").read_text())
    decision = json.loads((OUT / "decision.json").read_text())
    primary = (
        m[(m.variant == "q24_gap") & (m.case != "none")]
        .groupby("seed")
        .net_value_aud.mean()
        .median()
    )
    fixed_joint = fx[
        (fx.expert == "joint_nominal") & (fx.case != "none")
    ].net_value_aud.mean()
    old_median = (
        old[(old.variant == "fqi") & (old.case != "none")]
        .groupby("seed")
        .net_value_aud.mean()
        .median()
    )
    np.testing.assert_allclose(summary["primary_median_value_aud"], primary, atol=1e-8)
    np.testing.assert_allclose(
        summary["primary_minus_joint_marginal_aud"], primary - fixed_joint, atol=1e-8
    )
    np.testing.assert_allclose(
        summary["primary_minus_old_fqi_marginal_median_aud"],
        primary - old_median,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        summary["median_paired_old_fqi_aud"],
        paired.loc[paired.reference == "old_fqi", "delta_value_aud"].median(),
        atol=1e-8,
    )
    assert summary["passed_gate_conditions"] == sum(decision["criteria"].values()) == 6
    assert not summary["promote"] and not decision["conditional_test_acquired"]
    for stem in [
        "policy_values",
        "paired_contrasts",
        "value_and_downside",
        "training_support_and_reference_gaps",
    ]:
        for ext in ["png", "pdf"]:
            assert (OUT / f"{stem}.{ext}").stat().st_size > 1000
    result = dict(
        status="passed",
        family_rows=len(f),
        case_contrasts=len(contrasts),
        paired_rows=len(paired),
        diagnostic_prediction_rows=len(saved),
        pair_support_rows=len(support),
        figure_pairs=4,
        checks=[
            "all210_final_source_hashes",
            "family_statistics",
            "direct_paired_deltas",
            "frozen_model_reprediction_on_both_state_scopes",
            "independent_matrix_cycle_check",
            "stratum_weighted_summaries",
            "training_pair_support",
            "six_of_seven_gate_preserved",
        ],
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
