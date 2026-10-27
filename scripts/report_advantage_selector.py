"""Summarize the fixed value/advantage refinement without reselection."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/advantage_selector"
REF = ROOT / "reports/expert_selector"


def save(fig, name):
    for extension in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{extension}", dpi=300)
    plt.close(fig)


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    m = pd.read_csv(OUT / "validation_metrics.csv")
    old = pd.read_csv(REF / "validation_metrics.csv")
    fixed = pd.read_csv(REF / "validation_baselines.csv")
    iid = (
        m[m.case != "none"]
        .groupby(["variant", "seed"])
        .mean(numeric_only=True)
        .reset_index()
    )
    old_iid = (
        old[old.case != "none"]
        .groupby(["variant", "seed"])
        .mean(numeric_only=True)
        .reset_index()
    )
    fixed_iid = fixed[fixed.case != "none"].groupby("expert").mean(numeric_only=True)
    iid.to_csv(OUT / "iid_seed_means.csv", index=False)
    contrasts = []
    references = [
        "old_fqi",
        "absolute_split",
        "adv_myopic",
        "adv_no_soc",
        *c["experts"],
    ]
    for seed in c["learner_seeds"]:
        for case in ["none", *[f"iid_{s}" for s in c["activation_seeds"]]]:
            primary = m[
                (m.variant == "adv_fqi") & (m.seed == seed) & (m.case == case)
            ].iloc[0]
            for reference in references:
                if reference == "old_fqi":
                    b = old[
                        (old.variant == "fqi") & (old.seed == seed) & (old.case == case)
                    ].iloc[0]
                elif reference in c["experts"]:
                    b = fixed[(fixed.expert == reference) & (fixed.case == case)].iloc[
                        0
                    ]
                else:
                    b = m[
                        (m.variant == reference) & (m.seed == seed) & (m.case == case)
                    ].iloc[0]
                contrasts.append(
                    dict(
                        seed=seed,
                        case=case,
                        reference=reference,
                        delta_value_aud=primary.net_value_aud - b.net_value_aud,
                        delta_daily_cvar_loss_75_aud=primary.daily_cvar_loss_75_aud
                        - b.daily_cvar_loss_75_aud,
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
    paired.to_csv(OUT / "seed_contrasts.csv", index=False)
    medians = []
    for reference in references:
        x = paired[paired.reference == reference].delta_value_aud.to_numpy()
        medians.append(
            dict(
                reference=reference,
                median_paired_delta_aud=float(np.median(x)),
                minimum_delta_aud=float(x.min()),
                maximum_delta_aud=float(x.max()),
                positive_seeds=int((x > 0).sum()),
            )
        )
    pd.DataFrame(medians).to_csv(OUT / "median_contrasts.csv", index=False)
    families = []
    for family in [*c["learner_variants"], "old_fqi"]:
        d = (
            old_iid[old_iid.variant == "fqi"]
            if family == "old_fqi"
            else iid[iid.variant == family]
        )
        v = d.net_value_aud.to_numpy()
        families.append(
            dict(
                family=family,
                median_iid_value_aud=float(np.median(v)),
                minimum_iid_value_aud=float(v.min()),
                maximum_iid_value_aud=float(v.max()),
                seed_range_aud=float(np.ptp(v)),
                median_daily_cvar_loss_75_aud=float(d.daily_cvar_loss_75_aud.median()),
            )
        )
    pd.DataFrame(families).to_csv(OUT / "family_summary.csv", index=False)
    decision = json.loads((OUT / "decision.json").read_text())
    summary = dict(
        role="Repeated observed July development, not independent generalization",
        promote=decision["promote"],
        conditional_test_acquired=decision["conditional_test_acquired"],
        families=families,
        paired_contrasts=medians,
        fixed_iid_values_aud=fixed_iid.net_value_aud.to_dict(),
        shared_target_diagnostic="Training first-update target is common; later targets differ by family",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axs = plt.subplots(
        2, 2, figsize=(9, 6), layout="constrained", sharex=True, sharey=True
    )
    for ax, reference, color in zip(
        axs.ravel(),
        references[:4],
        ["#777777", "#0072B2", "#D55E00", "#009E73"],
        strict=True,
    ):
        values = (
            paired[paired.reference == reference]
            .set_index("seed")
            .loc[c["learner_seeds"]]
            .delta_value_aud
        )
        ax.plot(c["learner_seeds"], values, marker="o", color=color)
        ax.axhline(0, color="black", lw=0.7)
        ax.set_title("Advantage FQI minus " + reference.replace("_", " "))
        ax.set_xticks(c["learner_seeds"])
        ax.set_xlabel("Forest seed")
        ax.set_ylabel("IID mean value difference (AUD)")
    fig.suptitle("Paired comparisons on the same observed July week", fontsize=11)
    save(fig, "paired_contrasts")
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#777777"]
    for i, (family, color) in enumerate(
        zip([*c["learner_variants"], "old_fqi"], colors, strict=True)
    ):
        table = (
            old_iid[old_iid.variant == "fqi"]
            if family == "old_fqi"
            else iid[iid.variant == family]
        )
        table = table.set_index("seed")
        for j, seed in enumerate(c["learner_seeds"]):
            ax.scatter(
                i + (j - 1) * 0.15, table.loc[seed, "net_value_aud"], color=color, s=30
            )
    ax.axhline(
        fixed_iid.loc["joint_nominal", "net_value_aud"],
        color="black",
        ls="--",
        lw=0.8,
        label="Original joint",
    )
    ax.axhline(
        fixed_iid.loc["q_persistence", "net_value_aud"],
        color="#D55E00",
        ls=":",
        lw=0.8,
        label="Training constant",
    )
    ax.set_xticks(
        range(5), ["Adv FQI", "Adv myopic", "Adv no SOC", "Absolute split", "Old FQI"]
    )
    ax.set_ylabel("IID mean marked weekly value (AUD)")
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)
    ax.legend(fontsize=8)
    ax.set_xlabel("Within each group: seeds 42, 43, 44 from left to right")
    ax.set_title("Every seed retained; no winning-seed selection")
    save(fig, "policy_values")
    fit = pd.read_csv(OUT / "shared_first_target_fit.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, scope in zip(axs, ["all", "distinct_controls"], strict=True):
        for j, (name, color) in enumerate(
            zip(
                ["old_myopic", "adv_myopic", "absolute_split_first"],
                ["#777777", "#0072B2", "#CC79A7"],
                strict=True,
            )
        ):
            part = fit[(fit.model == name) & (fit.scope == scope)].set_index("seed")
            ax.bar(
                np.arange(3) + (j - 1) * 0.23,
                part.loc[c["learner_seeds"]].pairwise_gap_fit_mse,
                width=0.23,
                color=color,
                label=name.replace("_", " "),
            )
        ax.set_xticks(range(3), c["learner_seeds"])
        ax.set_xlabel("Forest seed")
        ax.set_ylabel("Weighted action-gap fit MSE (AUD²)")
        ax.set_title(scope.replace("_", " "))
    axs[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(
        "Same first-update target: training fit diagnostic, not episode regret",
        fontsize=10,
    )
    save(fig, "shared_target_gap_error")
    agreement = pd.read_csv(OUT / "common_state_disagreement.csv")
    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    for j, scope in enumerate(["all", "distinct_controls"]):
        means = (
            agreement[agreement.scope == scope]
            .groupby("family")
            .weighted_control_disagreement.mean()
        )
        ax.bar(
            np.arange(5) + (j - 0.5) * 0.34,
            [means.loc[f] for f in [*c["learner_variants"], "old_fqi"]],
            width=0.34,
            color=["#0072B2", "#D55E00"][j],
            label=scope.replace("_", " "),
        )
    ax.set_xticks(
        range(5), ["Adv FQI", "Adv myopic", "Adv no SOC", "Absolute split", "Old FQI"]
    )
    ax.set_ylabel("Weighted control disagreement")
    ax.set_title(
        "Common training states, averaged over 3 seed pairs; not out-of-sample accuracy",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    save(fig, "seed_disagreement")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
