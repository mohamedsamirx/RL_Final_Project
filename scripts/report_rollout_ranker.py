"""Summarize the locked rollout-label experiment without selecting variants."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/rollout_ranker"
REF = ROOT / "reports/expert_selector"
ADV = ROOT / "reports/advantage_selector"


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    m = pd.read_csv(OUT / "validation_metrics.csv", float_precision="round_trip")
    old = pd.read_csv(REF / "validation_metrics.csv", float_precision="round_trip")
    adv = pd.read_csv(ADV / "validation_metrics.csv", float_precision="round_trip")
    fixed = pd.read_csv(REF / "validation_baselines.csv", float_precision="round_trip")
    seed = (
        m[m.case != "none"]
        .groupby(["variant", "seed"])
        .mean(numeric_only=True)
        .reset_index()
    )
    seed.to_csv(OUT / "iid_seed_means.csv", index=False)
    oldseed = (
        old[(old.case != "none") & (old.variant == "fqi")]
        .groupby("seed")
        .mean(numeric_only=True)
    )
    advseed = (
        adv[(adv.case != "none") & (adv.variant == "adv_fqi")]
        .groupby("seed")
        .mean(numeric_only=True)
    )
    families = []
    for family in m.variant.unique():
        p = seed[seed.variant == family]
        families.append(
            dict(
                family=family,
                median_iid_value_aud=float(p.net_value_aud.median()),
                median_daily_cvar_loss_aud=float(p.daily_cvar_loss_75_aud.median()),
                seed_return_range_aud=float(
                    p.net_value_aud.max() - p.net_value_aud.min()
                ),
            )
        )
    for name, p in [("old_fqi", oldseed), ("adv_fqi", advseed)]:
        families.append(
            dict(
                family=name,
                median_iid_value_aud=float(p.net_value_aud.median()),
                median_daily_cvar_loss_aud=float(p.daily_cvar_loss_75_aud.median()),
                seed_return_range_aud=float(
                    p.net_value_aud.max() - p.net_value_aud.min()
                ),
            )
        )
    fx = fixed[fixed.case != "none"].groupby("expert").mean(numeric_only=True)
    for name, p in fx.iterrows():
        families.append(
            dict(
                family=name,
                median_iid_value_aud=float(p.net_value_aud),
                median_daily_cvar_loss_aud=float(p.daily_cvar_loss_75_aud),
                seed_return_range_aud=None,
            )
        )
    family = pd.DataFrame(families)
    family.to_csv(OUT / "family_summary.csv", index=False)
    contrasts = []
    references = [
        "old_fqi",
        "adv_fqi",
        "q24_ipw",
        "m1_gap",
        "q24_gap_no_june26",
        *list(fx.index),
    ]
    for _, p in m[m.variant == "q24_gap"].iterrows():
        for reference in references:
            if reference == "old_fqi":
                q = old[
                    (old.variant == "fqi")
                    & (old.seed == p.seed)
                    & (old.case == p["case"])
                ].iloc[0]
            elif reference == "adv_fqi":
                q = adv[
                    (adv.variant == "adv_fqi")
                    & (adv.seed == p.seed)
                    & (adv.case == p["case"])
                ].iloc[0]
            elif reference in fx.index:
                q = fixed[(fixed.expert == reference) & (fixed.case == p["case"])].iloc[
                    0
                ]
            else:
                q = m[
                    (m.variant == reference)
                    & (m.seed == p.seed)
                    & (m.case == p["case"])
                ].iloc[0]
            contrasts.append(
                dict(
                    seed=int(p.seed),
                    case=p["case"],
                    reference=reference,
                    delta_value_aud=float(p.net_value_aud - q.net_value_aud),
                    delta_daily_cvar_loss_aud=float(
                        p.daily_cvar_loss_75_aud - q.daily_cvar_loss_75_aud
                    ),
                )
            )
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(OUT / "case_contrasts.csv", index=False)
    paired = (
        contrasts[contrasts.case != "none"]
        .groupby(["seed", "reference"])
        .mean(numeric_only=True)
        .reset_index()
    )
    paired.to_csv(OUT / "paired_seed_contrasts.csv", index=False)
    medians = (
        paired.groupby("reference")
        .agg(
            median_paired_delta_aud=("delta_value_aud", "median"),
            minimum_delta_aud=("delta_value_aud", "min"),
            maximum_delta_aud=("delta_value_aud", "max"),
        )
        .reset_index()
    )
    medians.to_csv(OUT / "median_contrasts.csv", index=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    names = ["q24_gap", "q24_ipw", "m1_gap", "q24_gap_no_june26", "old_fqi", "adv_fqi"]
    labels = [
        "Q24 gap",
        "Q24 IPW",
        "M1 gap",
        "Q24 gap\nexclude Jun26 origins",
        "Old FQI",
        "Advantage FQI",
    ]
    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    for i, name in enumerate(names):
        p = (
            oldseed
            if name == "old_fqi"
            else advseed
            if name == "adv_fqi"
            else seed[seed.variant == name].set_index("seed")
        )
        for j, s in enumerate([42, 43, 44]):
            ax.scatter(
                i + (j - 1) * 0.14,
                p.loc[s, "net_value_aud"],
                color=["#0072B2", "#CC79A7", "#009E73"][j],
                s=30,
                label=f"Seed {s}" if i == 0 else None,
            )
    ax.axhline(
        fx.loc["joint_nominal", "net_value_aud"],
        color="#D55E00",
        ls="--",
        lw=1,
        label="Original joint",
    )
    ax.axhline(
        fx.loc["q_persistence", "net_value_aud"],
        color="gray",
        ls=":",
        lw=1,
        label="Training-selected constant",
    )
    ax.set_xticks(range(len(names)), labels)
    ax.set_ylabel("July marked value, mean over 3 IID paths (AUD)")
    ax.set_title("All model seeds retained; reused July development week")
    ax.legend(ncol=3, fontsize=7, loc="lower left")
    ax.grid(axis="y", alpha=0.15)
    save(fig, "policy_values")
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.7), constrained_layout=True)
    for ax, ref, title in zip(
        axs.flat,
        ["old_fqi", "adv_fqi", "q24_ipw", "m1_gap"],
        ["Old FQI", "Advantage FQI", "Q24 IPW control", "M1 gap control"],
    ):
        p = paired[paired.reference == ref].sort_values("seed")
        ax.bar(
            p.seed.astype(str),
            p.delta_value_aud,
            color=["#0072B2" if x > 0 else "#D55E00" for x in p.delta_value_aud],
        )
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title("Primary minus " + title)
        ax.set_ylabel("IID mean value difference (AUD)")
        ax.set_xlabel("Predeclared seed ID")
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Paired seed-ID comparisons; primary old-FQI median fails")
    save(fig, "paired_contrasts")
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    markers = ["o", "s", "^", "D", "P", "X"]
    for name, label, marker in zip(names, labels, markers):
        p = (
            oldseed
            if name == "old_fqi"
            else advseed
            if name == "adv_fqi"
            else seed[seed.variant == name]
        )
        ax.scatter(
            p.net_value_aud,
            p.daily_cvar_loss_75_aud,
            marker=marker,
            s=40,
            label=label.replace("\n", " "),
        )
    ax.scatter(
        [fx.loc["joint_nominal", "net_value_aud"]],
        [fx.loc["joint_nominal", "daily_cvar_loss_75_aud"]],
        marker="*",
        s=110,
        color="black",
        label="Original joint",
    )
    ax.set_xlabel("July marked value, IID path mean (AUD)")
    ax.set_ylabel("Empirical daily CVaR loss .75 (AUD; lower better)")
    ax.set_title("Value and downside descriptions; seven daily observations per path")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(alpha=0.15)
    save(fig, "value_and_downside")
    support = pd.read_csv(OUT / "pair_support_summary.csv")
    rank = pd.read_csv(OUT / "rank_diagnostic_summary.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    axs[0].bar(
        np.arange(len(support)),
        support.june26_fraction_total_pair_weight * 100,
        color="#0072B2",
    )
    axs[0].set_xticks(
        range(len(support)),
        ["Q24 gap", "Q24 IPW", "M1 gap", "Q24 gap\nexclude Jun26"],
        rotation=20,
        ha="right",
    )
    axs[0].set_ylabel("June26 share of total pair training weight (%)")
    axs[0].set_title("Origin-date concentration, not independent events")
    for i, name in enumerate(names):
        key = "fqi" if name == "old_fqi" else name
        p = rank[
            (rank.scope == "old_fqi_visited_july") & (rank.model == key)
        ].sort_values("seed")
        axs[1].scatter(np.full(len(p), i), p.weighted_mean_gap_aud, s=25)
    axs[1].set_xticks(range(len(names)), labels, rotation=25, ha="right")
    axs[1].set_ylabel("Mean conditional Q24 shortfall (AUD)")
    axs[1].set_title("Common old-FQI-visited July states")
    for ax in axs:
        ax.grid(axis="y", alpha=0.15)
    save(fig, "training_support_and_reference_gaps")
    dec = json.loads((OUT / "decision.json").read_text())
    summary = dict(
        status="reported",
        primary_median_value_aud=float(
            family.set_index("family").loc["q24_gap", "median_iid_value_aud"]
        ),
        primary_minus_joint_marginal_aud=float(
            family.set_index("family").loc["q24_gap", "median_iid_value_aud"]
            - fx.loc["joint_nominal", "net_value_aud"]
        ),
        primary_minus_old_fqi_marginal_median_aud=float(
            family.set_index("family").loc["q24_gap", "median_iid_value_aud"]
            - oldseed.net_value_aud.median()
        ),
        median_paired_old_fqi_aud=float(
            paired[paired.reference == "old_fqi"].delta_value_aud.median()
        ),
        passed_gate_conditions=int(sum(dec["criteria"].values())),
        gate_conditions=len(dec["criteria"]),
        promote=dec["promote"],
        source="Reused July development; all seeds and paths retained; no independent-market inference",
    )
    (OUT / "report_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(family.to_string(index=False))


if __name__ == "__main__":
    main()
