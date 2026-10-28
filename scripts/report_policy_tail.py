"""Report fixed-policy tail rankings without selecting a learner or horizon."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/policy_tail"
EXPERTS = ["energy_only", "joint_nominal", "q_persistence", "fixed_mark"]
TOL = 1e-6
COLORS = ["#0072B2", "#CC79A7", "#009E73"]


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_case_traces():
    """Re-render the saved exploratory case data with compact publication labels."""
    data = pd.read_csv(OUT / "case_expected_prefixes.csv", float_precision="round_trip")
    states = pd.read_csv(OUT / "state_tail_scores.csv").set_index("sample_id")
    ids = data.sort_values("offset").sample_id.drop_duplicates().tolist()
    fig, axs = plt.subplots(
        len(ids),
        2,
        figsize=(9.5, 3.0 * len(ids)),
        squeeze=False,
        constrained_layout=True,
    )
    for i, sid in enumerate(ids):
        part = data[data.sample_id == sid]
        e = part[part.expert == "energy_only"].sort_values("interval_number")
        j = part[part.expert == "joint_nominal"].sort_values("interval_number")
        axs[i, 0].plot(
            j.interval_number * 5,
            j.marked_aud.to_numpy() - e.marked_aud.to_numpy(),
            color=COLORS[0],
        )
        axs[i, 0].axhline(0, color="gray", lw=0.8)
        axs[i, 0].set_ylabel("Joint − energy-only\nmarked value (AUD)")
        for label, values, color in [
            ("Energy-only first", e, "#D55E00"),
            ("Joint first", j, COLORS[0]),
        ]:
            axs[i, 1].plot(
                values.interval_number * 5, values.soc_mwh, label=label, color=color
            )
        axs[i, 1].set_ylabel("Mean inventory (MWh)")
        axs[i, 1].legend(fontsize=8)
        stamp = str(states.loc[sid, "timestamp"])[:16] + " NSW (UTC+10)"
        for ax in axs[i]:
            ax.set_xlabel("Elapsed minutes, including first action")
            ax.set_title(stamp, fontsize=9)
            ax.axvline(60, color="gray", ls=":", lw=0.8)
            ax.grid(alpha=0.15)
    fig.suptitle(
        "Representative cases: current-branch-averaged scores, common historical joint-MPC tail",
        fontsize=10,
    )
    save(fig, "material_case_traces")


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    d = pd.read_csv(OUT / "state_tail_scores.csv", float_precision="round_trip")
    assert len(d) == 1503 and d.sample_id.nunique() == 1503
    rows = []
    for _, state in d.iterrows():
        mark = np.array([state[f"M1_expected_{e}_aud"] for e in EXPERTS])
        mw = np.flatnonzero(mark.max() - mark <= TOL)
        q24 = np.array([state[f"Q24_expected_{e}_aud"] for e in EXPERTS])
        w24 = set(np.flatnonzero(q24.max() - q24 <= TOL))
        for h in [12, 24]:
            prefix = "Q12_prefix_expected" if h == 12 else "Q24_expected"
            q = np.array([state[f"{prefix}_{e}_aud"] for e in EXPERTS])
            winners = set(np.flatnonzero(q.max() - q <= TOL))
            shortfall = float(q.max() - q[mw].max())
            old = EXPERTS.index(state.old_fqi_selected_expert)
            adv = EXPERTS.index(state.advantage_selected_expert)
            rows.append(
                dict(
                    sample_id=state.sample_id,
                    trajectory_id=state.trajectory_id,
                    trajectory_seed=int(state.trajectory_seed),
                    activation_seed=int(state.activation_seed),
                    offset=int(state.offset),
                    timestamp=state.timestamp,
                    horizon_intervals=h,
                    mark_tail_winner_sets_disjoint=not bool(set(mw) & winners),
                    mark_best_set_tail_shortfall_aud=shortfall,
                    material_shortfall_over_1aud=shortfall > 1.0,
                    tail12_tail24_winner_sets_disjoint=not bool(winners & w24),
                    old_fqi_gap_aud=float(q.max() - q[old]),
                    advantage_gap_aud=float(q.max() - q[adv]),
                    joint_gap_aud=float(q.max() - q[1]),
                    library_span_aud=float(np.ptp(q)),
                    tail_correction_span_aud=float(np.ptp(q - mark)),
                    old_fqi_mark_gap_aud=float(mark.max() - mark[old]),
                    advantage_mark_gap_aud=float(mark.max() - mark[adv]),
                    joint_mark_gap_aud=float(mark.max() - mark[1]),
                    low_soc=bool(state.low_soc),
                    high_soc=bool(state.high_soc),
                    selected_reserve=bool(state.selected_reserve),
                )
            )
    rank = pd.DataFrame(rows)
    rank.to_csv(OUT / "report_rank_comparison.csv", index=False)
    summary = []
    for h, part in rank.groupby("horizon_intervals"):
        summary.append(
            dict(
                horizon_intervals=int(h),
                state_occurrences=len(part),
                disjoint_winner_sets=int(part.mark_tail_winner_sets_disjoint.sum()),
                material_shortfalls_over_1aud=int(
                    part.material_shortfall_over_1aud.sum()
                ),
                mean_mark_best_set_shortfall_aud=float(
                    part.mark_best_set_tail_shortfall_aud.mean()
                ),
                maximum_mark_best_set_shortfall_aud=float(
                    part.mark_best_set_tail_shortfall_aud.max()
                ),
                mean_tail_correction_span_aud=float(
                    part.tail_correction_span_aud.mean()
                ),
                median_tail_correction_span_aud=float(
                    part.tail_correction_span_aud.median()
                ),
                nonflat_tail_corrections=int(
                    (part.tail_correction_span_aud > TOL).sum()
                ),
                material_unique_origins=int(
                    part.loc[part.material_shortfall_over_1aud, "offset"].nunique()
                ),
                disjoint_unique_origins=int(
                    part.loc[part.mark_tail_winner_sets_disjoint, "offset"].nunique()
                ),
                mean_one_step_old_fqi_gap_aud=float(part.old_fqi_mark_gap_aud.mean()),
                mean_one_step_advantage_gap_aud=float(
                    part.advantage_mark_gap_aud.mean()
                ),
                mean_one_step_joint_gap_aud=float(part.joint_mark_gap_aud.mean()),
                mean_old_fqi_gap_aud=float(part.old_fqi_gap_aud.mean()),
                mean_advantage_gap_aud=float(part.advantage_gap_aud.mean()),
                mean_joint_gap_aud=float(part.joint_gap_aud.mean()),
            )
        )
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "report_horizon_summary.csv", index=False)
    rank[rank.horizon_intervals == 24].sort_values(
        "mark_best_set_tail_shortfall_aud", ascending=False
    ).head(20).to_csv(OUT / "report_largest_ranking_shortfalls.csv", index=False)
    path = (
        rank.groupby(["horizon_intervals", "trajectory_id"])[
            [
                "old_fqi_gap_aud",
                "advantage_gap_aud",
                "joint_gap_aud",
                "mark_best_set_tail_shortfall_aud",
                "tail_correction_span_aud",
            ]
        ]
        .mean()
        .reset_index()
    )
    path.to_csv(OUT / "report_path_means.csv", index=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5), constrained_layout=True)
    positions = np.arange(2)
    for j, (col, label, color) in enumerate(
        [
            ("disjoint_winner_sets", "Disjoint winner sets", COLORS[0]),
            (
                "material_shortfalls_over_1aud",
                "One-step best set loses > AUD 1",
                COLORS[1],
            ),
        ]
    ):
        bars = axs[0].bar(
            positions + (j - 0.5) * 0.32,
            summary[col],
            width=0.3,
            label=label,
            color=color,
        )
        axs[0].bar_label(bars, fontsize=8, padding=2)
    axs[0].set_xticks(positions, ["One-hour prefix", "Two-hour primary"])
    axs[0].set_ylabel("Sampled state occurrences, out of 1,503")
    axs[0].legend(fontsize=7)
    axs[0].set_ylim(0, max(summary.disjoint_winner_sets.max(), 1) * 1.28)
    for h, color in [(12, COLORS[0]), (24, COLORS[1])]:
        x = np.sort(rank.loc[rank.horizon_intervals == h, "tail_correction_span_aud"])
        axs[1].step(
            x,
            np.arange(1, len(x) + 1) / len(x),
            where="post",
            label=f"{h} intervals",
            color=color,
        )
    axs[1].set_xscale("symlog", linthresh=0.01)
    axs[1].set_xlabel("Across-expert span of tail correction Q − M1 (AUD)")
    axs[1].set_ylabel("Fraction of sampled state occurrences")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.15)
    fig.suptitle(
        "Fixed joint-MPC continuation: conditional historical ranking diagnostic"
    )
    save(fig, "ranking_and_inventory")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5), constrained_layout=True)
    p = rank[rank.horizon_intervals == 24]
    for ax, family, label, color in zip(
        axs,
        ["old_fqi", "advantage"],
        ["Old FQI choice", "Advantage choice on old FQI states"],
        COLORS,
    ):
        x = p[f"{family}_mark_gap_aud"]
        y = p[f"{family}_gap_aud"]
        ax.scatter(x, y, s=9, alpha=0.3, color=color, rasterized=True)
        limit = max(float(x.max()), float(y.max()), 0.01)
        ax.plot([0, limit], [0, limit], color="gray", lw=0.8)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_xlabel("One-step marked local shortfall (AUD)")
        ax.set_ylabel("Two-hour fixed-policy local shortfall (AUD)")
        ax.set_title(label)
        ax.grid(alpha=0.15)
    fig.suptitle(
        "Same choices, different continuation references; neither is true weekly regret"
    )
    save(fig, "local_shortfall_comparison")
    fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    p = path[path.horizon_intervals == 24]
    for j, (col, label, color) in enumerate(
        [
            ("old_fqi_gap_aud", "Old FQI", COLORS[0]),
            ("advantage_gap_aud", "Advantage", COLORS[1]),
            ("joint_gap_aud", "Original joint", COLORS[2]),
        ]
    ):
        ax.scatter(
            np.arange(len(p)) + (j - 1) * 0.18, p[col], s=24, label=label, color=color
        )
    ax.set_xticks(
        np.arange(len(p)),
        [v.replace("fqi_", "").replace("_iid_", " / ") for v in p.trajectory_id],
        rotation=30,
        ha="right",
    )
    ax.set_ylabel("Mean two-hour conditional local shortfall (AUD)")
    ax.set_xlabel("Forest seed / reused request path; one shared July market week")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.15)
    ax.set_title("Per-path paired descriptions, without independent-market inference")
    save(fig, "path_local_shortfalls")
    result = dict(
        role="Descriptive fixed-policy continuation diagnostic; no learner/horizon selection",
        primary_horizon=24,
        prefix_horizon=12,
        state_occurrences=len(d),
        unique_offsets=int(d.offset.nunique()),
        horizon_summary=summary.to_dict("records"),
        prefix_primary_disjoint_winner_sets=int(
            rank[rank.horizon_intervals == 12].tail12_tail24_winner_sets_disjoint.sum()
        ),
    )
    (OUT / "report_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_case_traces()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
