"""Descriptive figures/tables for V5; no learner fitting or policy selection."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_opportunity"
COLORS = ["#0072B2", "#CC79A7", "#009E73"]
GAPS = {
    "Old FQI": "expected_gap_to_old_fqi_selected_aud",
    "Advantage on old FQI states": "expected_gap_to_adv_selected_aud",
    "Original joint on old FQI states": "expected_best_minus_joint_aud",
}


def save(fig, stem):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def describe(s):
    x = s.to_numpy(dtype=float)
    return dict(
        count=len(x),
        mean_aud=float(x.mean()),
        median_aud=float(np.median(x)),
        p90_aud=float(np.quantile(x, 0.9)),
        p99_aud=float(np.quantile(x, 0.99)),
        maximum_aud=float(x.max()),
        positive_fraction=float(np.mean(x > 1e-7)),
    )


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    assert (
        json.loads((OUT / "accounting_verification.json").read_text())["status"]
        == "passed"
    )
    d = pd.read_csv(OUT / "state_gaps.csv", float_precision="round_trip")
    r = pd.read_csv(OUT / "replay_summary.csv", float_precision="round_trip")
    rows = []
    for scope, mask in [
        ("all", np.ones(len(d), dtype=bool)),
        ("distinct_physical", d.executed_physical_class_count > 1),
    ]:
        for label, col in GAPS.items():
            rows.append(
                dict(
                    scope=scope,
                    reference=label,
                    metric=col,
                    **describe(d.loc[mask, col]),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "report_gap_summary.csv", index=False)
    path_rows = []
    for path, part in d.groupby("trajectory_id", sort=True):
        for label, col in GAPS.items():
            path_rows.append(
                dict(trajectory_id=path, reference=label, **describe(part[col]))
            )
    pd.DataFrame(path_rows).to_csv(OUT / "report_path_gap_summary.csv", index=False)
    d.sort_values("expected_gap_to_old_fqi_selected_aud", ascending=False).head(
        20
    ).to_csv(OUT / "report_largest_local_gaps.csv", index=False)
    strata_rows = []
    strata_masks = {
        "All": np.ones(len(d), dtype=bool),
        "Distinct physical": d.executed_physical_class_count > 1,
        "SOC <= 1 MWh": d.low_soc,
        "SOC >= 19 MWh": d.high_soc,
        "Selected reserve": d.selected_reserve,
        "Energy spike": d.energy_spike,
        "Reserve spike": d.reserve_price_high,
    }
    for stratum, mask in strata_masks.items():
        for label, col in GAPS.items():
            strata_rows.append(
                dict(
                    stratum=stratum,
                    reference=label,
                    states=int(mask.sum()),
                    mean_gap_aud=float(d.loc[mask, col].mean()) if mask.any() else None,
                )
            )
    strata = pd.DataFrame(strata_rows)
    strata.to_csv(OUT / "report_strata_gaps.csv", index=False)
    replay_deltas = []
    for activation, part in r.groupby("activation_seed", sort=True):
        greedy = part.loc[part.policy == "hindsight_greedy", "marked_value_aud"].item()
        for _, row in part.iterrows():
            if row.policy != "hindsight_greedy":
                replay_deltas.append(
                    dict(
                        activation_seed=int(activation),
                        reference=row.policy,
                        greedy_minus_reference_aud=greedy - row.marked_value_aud,
                    )
                )
    pd.DataFrame(replay_deltas).to_csv(OUT / "report_replay_contrasts.csv", index=False)
    # All score scales below are AUD, and all distributions are sample-conditioned.
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for label, mask, color in [
        ("All sampled states", np.ones(len(d), dtype=bool), COLORS[0]),
        ("Distinct physical proposals", d.executed_physical_class_count > 1, COLORS[1]),
    ]:
        x = np.sort(d.loc[mask, "expected_library_span_aud"].to_numpy())
        axs[0].step(
            x, np.arange(1, len(x) + 1) / len(x), where="post", label=label, color=color
        )
    for (label, col), color in zip(GAPS.items(), COLORS):
        x = np.sort(d[col].to_numpy())
        axs[1].step(
            x, np.arange(1, len(x) + 1) / len(x), where="post", label=label, color=color
        )
    for ax in axs:
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Fraction of sampled state occurrences")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.15)
    axs[0].set_xlabel("Expected marked best-minus-worst score (AUD)")
    axs[1].set_xlabel("Expected marked best-minus-chosen score (AUD)")
    fig.suptitle("One-step hindsight opportunity; systematic/rare-rule July sample")
    save(fig, "opportunity_distribution")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    x = d.expected_gap_to_old_fqi_selected_aud
    y = d.q_expected_gap_to_old_fqi_selected_aud
    axs[0].scatter(x, y, s=9, alpha=0.3, color=COLORS[0], rasterized=True)
    limit = max(float(x.max()), float(y.max()), 0.01)
    axs[0].plot([0, limit], [0, limit], color="gray", lw=0.8)
    for axis in ["x", "y"]:
        getattr(axs[0], f"set_{axis}scale")("symlog", linthresh=0.01)
    axs[0].set_xlabel("Old FQI gap: linear inventory mark (AUD)")
    axs[0].set_ylabel("Old FQI gap: frozen FQI continuation (AUD)")
    axs[0].set_title("Continuation sensitivity, not independent truth")
    for (label, col), color in zip(GAPS.items(), COLORS):
        values = np.sort(d[col].to_numpy())[::-1]
        total = values.sum()
        share = np.cumsum(values) / total if total > 0 else np.zeros(len(values))
        axs[1].plot(
            np.arange(1, len(values) + 1) / len(values) * 100,
            share * 100,
            label=label,
            color=color,
        )
    axs[1].set_xlabel("Sampled states, ranked by each local gap (%)")
    axs[1].set_ylabel("Share of summed sampled local gaps (%)")
    axs[1].set_title("Concentration does not imply recoverable weekly value")
    axs[1].legend(fontsize=7)
    for ax in axs:
        ax.grid(alpha=0.15)
    save(fig, "continuation_and_concentration")
    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    policies = list(r.policy.drop_duplicates())
    for i, policy in enumerate(policies):
        part = r[r.policy == policy].sort_values("activation_seed")
        for j, (_, row) in enumerate(part.iterrows()):
            ax.scatter(
                i + (j - 1) * 0.12,
                row.marked_value_aud,
                s=32,
                color="#D55E00" if policy == "hindsight_greedy" else COLORS[0],
            )
    ax.set_xticks(range(len(policies)), [p.replace("_", "\n") for p in policies])
    ax.set_ylabel("Full-week marked value (AUD)")
    ax.set_title("Three reused request paths; hindsight greedy is not an upper bound")
    ax.grid(axis="y", alpha=0.15)
    save(fig, "hindsight_replay_values")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    names = list(strata_masks)
    counts = [int(strata_masks[name].sum()) for name in names]
    axs[0].barh(names, counts, color=COLORS[0])
    axs[0].invert_yaxis()
    axs[0].set_xlabel("Sampled state occurrences (overlapping strata)")
    for yidx, count in enumerate(counts):
        axs[0].text(count + 8, yidx, str(count), va="center", fontsize=8)
    axs[0].set_xlim(0, max(counts) * 1.15)
    for j, ((label, col), color) in enumerate(zip(GAPS.items(), COLORS)):
        vals = [
            float(d.loc[strata_masks[name], col].mean()) if counts[i] else np.nan
            for i, name in enumerate(names)
        ]
        axs[1].barh(
            np.arange(len(names)) + (j - 1) * 0.23,
            vals,
            height=0.22,
            label=label,
            color=color,
        )
    axs[1].set_yticks(range(len(names)), names)
    axs[1].invert_yaxis()
    axs[1].set_xlabel("Mean expected marked local gap (AUD)")
    axs[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, -0.18))
    fig.suptitle("Descriptive state strata; empty spike strata supply no evidence")
    save(fig, "state_strata")
    summary = dict(
        sampled_state_occurrences=len(d),
        unique_offsets=int(d.offset.nunique()),
        distinct_physical_fraction=float((d.executed_physical_class_count > 1).mean()),
        distinct_proposal_fraction=float((d.proposal_control_class_count > 1).mean()),
        expected_mark_best_vs_frozen_q_best_disagreement=float(
            (d.expected_best_expert != d.q_expected_best_expert).mean()
        ),
        scope="Descriptive systematic/rare-rule July state occurrences, no independent market inference or recoverable-profit sum",
        gap_summary=rows,
        replay_contrasts=replay_deltas,
    )
    (OUT / "report_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(table.to_string(index=False))
    print(pd.DataFrame(replay_deltas).to_string(index=False))


if __name__ == "__main__":
    main()
