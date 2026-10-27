"""Report the fixed expert-selector development experiment without reselection."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_selector"
COLORS = ["#777777", "#0072B2", "#D55E00", "#009E73"]


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    decision = json.loads((OUT / "decision.json").read_text())
    metrics = pd.read_csv(OUT / "validation_metrics.csv")
    baselines = pd.read_csv(OUT / "validation_baselines.csv")
    iid = (
        metrics[metrics.case != "none"]
        .groupby(["variant", "seed"])
        .mean(numeric_only=True)
        .reset_index()
    )
    iid.to_csv(OUT / "iid_seed_means.csv", index=False)
    fixed = (
        baselines[baselines.case != "none"]
        .groupby("expert")
        .mean(numeric_only=True)
        .reindex(c["experts"])
    )
    fixed.to_csv(OUT / "fixed_iid_means.csv")
    rows = []
    for seed in c["learner_seeds"]:
        for case in ["none", *[f"iid_{s}" for s in c["activation_seeds"]]]:
            fqi = metrics[
                (metrics.variant == "fqi")
                & (metrics.seed == seed)
                & (metrics.case == case)
            ].iloc[0]
            for reference in [*c["experts"], "myopic", "no_soc"]:
                if reference in c["experts"]:
                    b = baselines[
                        (baselines.expert == reference) & (baselines.case == case)
                    ].iloc[0]
                else:
                    b = metrics[
                        (metrics.variant == reference)
                        & (metrics.seed == seed)
                        & (metrics.case == case)
                    ].iloc[0]
                rows.append(
                    dict(
                        seed=seed,
                        case=case,
                        reference=reference,
                        delta_value_aud=fqi.net_value_aud - b.net_value_aud,
                        delta_daily_cvar_loss_75_aud=fqi.daily_cvar_loss_75_aud
                        - b.daily_cvar_loss_75_aud,
                        delta_worst_daily_incremental_aud=fqi.worst_daily_incremental_aud
                        - b.worst_daily_incremental_aud,
                    )
                )
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUT / "case_contrasts.csv", index=False)
    seed_contrasts = (
        contrasts[contrasts.case != "none"]
        .groupby(["seed", "reference"])
        .mean(numeric_only=True)
        .reset_index()
    )
    seed_contrasts.to_csv(OUT / "seed_contrasts.csv", index=False)
    aggregate = []
    for reference in [*c["experts"], "myopic", "no_soc"]:
        x = seed_contrasts[
            seed_contrasts.reference == reference
        ].delta_value_aud.to_numpy()
        aggregate.append(
            dict(
                reference=reference,
                median_paired_delta_aud=float(np.median(x)),
                minimum_paired_delta_aud=float(x.min()),
                maximum_paired_delta_aud=float(x.max()),
                positive_seeds=int((x > 0).sum()),
            )
        )
    pd.DataFrame(aggregate).to_csv(OUT / "median_contrasts.csv", index=False)
    counts = []
    for block in c["train_windows"]:
        data = json.loads(
            (OUT / "training" / block["name"] / "COMPLETE.json").read_text()
        )
        sample = pd.read_csv(OUT / "training" / block["name"] / "sampling.csv")
        counts.append(
            dict(
                window=block["name"],
                rare_origins=int(sample.rare.sum()),
                sampled_rare_origins=int((sample.rare & sample.included).sum()),
                **data,
            )
        )
    pd.DataFrame(counts).to_csv(OUT / "training_counts.csv", index=False)
    shares, diagnostics = [], []
    for row in metrics.itertuples():
        stem = f"{row.variant}_{row.seed}_{row.case}"
        choices = pd.read_csv(OUT / "validation" / f"{stem}_choices.csv")
        for expert in c["experts"]:
            count = int((choices.expert == expert).sum())
            shares.append(
                dict(
                    variant=row.variant,
                    seed=row.seed,
                    case=row.case,
                    expert=expert,
                    count=count,
                    fraction=count / 2016,
                )
            )
        diagnostics.append(
            dict(
                variant=row.variant,
                seed=row.seed,
                case=row.case,
                switches=row.switches,
                median_predicted_action_gap_aud=float(
                    choices.score_gap.median() * c["reward_scale_aud"]
                ),
                maximum_predicted_action_gap_aud=float(
                    choices.score_gap.max() * c["reward_scale_aud"]
                ),
            )
        )
    shares = pd.DataFrame(shares)
    shares.to_csv(OUT / "choice_shares.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "score_diagnostics.csv", index=False)
    summary = dict(
        role="Previously observed July development validation; not independent generalization",
        best_training_constant=decision["best_training_constant"],
        promotion=decision["promote"],
        median_iid_values_aud={
            v: float(iid[iid.variant == v].net_value_aud.median())
            for v in c["learner_variants"]
        },
        fixed_iid_values_aud=fixed.net_value_aud.to_dict(),
        paired_contrasts=aggregate,
        training_states=sum(r["states"] for r in counts),
        training_branch_transitions=sum(r["teacher_transitions"] for r in counts),
        training_solves=sum(r["unique_solves"] for r in counts),
        validation_solves=json.loads((OUT / "COMPLETE.json").read_text())[
            "validation_unique_solves"
        ],
        fresh_test_acquired=decision["fresh_test_acquired"],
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
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained", sharey=True)
    for ax, reference, color in zip(
        axs,
        [decision["best_training_constant"], "myopic", "no_soc"],
        ["#777777", "#D55E00", "#0072B2"],
        strict=True,
    ):
        values = (
            seed_contrasts[seed_contrasts.reference == reference]
            .set_index("seed")
            .loc[c["learner_seeds"]]
            .delta_value_aud
        )
        ax.plot(c["learner_seeds"], values, marker="o", color=color)
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xticks(c["learner_seeds"])
        ax.set_xlabel("Forest seed")
        ax.set_title(f"FQI minus {reference.replace('_', ' ')}")
        ax.yaxis.set_major_locator(MaxNLocator(5))
    axs[0].set_ylabel("IID mean marked value difference (AUD)")
    fig.suptitle(
        "Sequential and SOC ablations on reused July development week\nThree request paths averaged per model; forest seeds share training data",
        fontsize=10,
    )
    save(fig, "paired_learning_contrasts")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    x = np.arange(3)
    for index, variant in enumerate(c["learner_variants"]):
        sub = iid[iid.variant == variant].set_index("seed")
        for j, seed in enumerate(c["learner_seeds"]):
            ax.scatter(
                index + (j - 1) * 0.16,
                sub.loc[seed, "net_value_aud"],
                color=COLORS[index + 1],
                s=35,
            )
            ax.annotate(
                str(seed),
                (index + (j - 1) * 0.16, sub.loc[seed, "net_value_aud"]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
    for color, expert in zip(COLORS, c["experts"], strict=True):
        ax.axhline(
            fixed.loc[expert, "net_value_aud"],
            color=color,
            ls="--",
            lw=0.8,
            label=expert.replace("_", " "),
        )
    ax.set_xticks(x, ["FQI24", "Myopic1", "No-SOC FQI24"])
    ax.set_ylabel("IID mean marked weekly value (AUD)")
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("All seeds and fixed controls; July development validation")
    save(fig, "policy_values")
    share = (
        shares[shares.case != "none"]
        .groupby(["variant", "seed", "expert"])
        .fraction.mean()
    )
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    keys = [(v, s) for v in c["learner_variants"] for s in c["learner_seeds"]]
    bottom = np.zeros(len(keys))
    for color, expert in zip(COLORS, c["experts"], strict=True):
        values = np.asarray([share.loc[(v, s, expert)] for v, s in keys])
        ax.bar(
            np.arange(len(keys)),
            values,
            bottom=bottom,
            color=color,
            label=expert.replace("_", " "),
        )
        bottom += values
    ax.set_xticks(np.arange(len(keys)), [f"{v}\n{s}" for v, s in keys])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of five-minute choices")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.set_title("Expert use averaged over the same 3 IID paths", pad=32)
    save(fig, "expert_choice_shares")
    fig, axs = plt.subplots(2, 1, figsize=(8, 5), layout="constrained", sharex=True)
    for variant, color in [("fqi", "#0072B2"), ("no_soc", "#009E73")]:
        traces = [
            pd.read_csv(OUT / "models" / f"{variant}_{s}_trace.csv")
            for s in c["learner_seeds"]
        ]
        for ax, field, multiplier in [
            (axs[0], "weighted_fit_mse", 1.0),
            (axs[1], "prediction_max", c["reward_scale_aud"]),
        ]:
            array = np.asarray([t[field].to_numpy() * multiplier for t in traces])
            ax.plot(
                np.arange(1, 25), np.median(array, axis=0), color=color, label=variant
            )
            ax.fill_between(
                np.arange(1, 25),
                array.min(axis=0),
                array.max(axis=0),
                color=color,
                alpha=0.15,
            )
    axs[0].set_ylabel("Weighted regression MSE")
    axs[1].set_ylabel("Maximum training Q (AUD)")
    axs[1].set_xlabel("Bellman update")
    axs[0].legend()
    fig.suptitle(
        "Training diagnostics; shading is forest-seed range, not a confidence interval",
        fontsize=10,
    )
    save(fig, "training_diagnostics")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
