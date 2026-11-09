"""Build V27 figures and tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v27_regime_selection import CLEAN6, HIGHOPP7, TEST

INDEP = [
    "v27_val_2024_01_long_moderate",
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2024_12_short",
    "v27_val_2025_03_cluster",
    "v27_val_2025_05_long",
]

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
FIG = OUT / "figures"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.15,
            "grid.linestyle": ":",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "figure.dpi": 120,
        }
    )


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def rank_figure() -> None:
    base = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    regime = pd.read_csv(OUT / "v27_regime_pivot.csv", index_col=0)
    test = base[list(TEST)].mean(axis=1)
    independent = pd.read_csv(OUT / "v27_independent_pivot.csv", index_col=0)
    blocks = {
        "three events": (base, ["feb_2025_long", "apr_2025", "oct_2025"]),
        "clean six": (regime, list(CLEAN6)),
        "high-opportunity seven": (regime, list(HIGHOPP7)),
        "independent eight": (independent, INDEP),
    }
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.5), constrained_layout=True)
    for ax, (name, (pivot, events)) in zip(axes, blocks.items()):
        values = pivot[events].mean(axis=1) + 0.25 * pivot[events].min(axis=1)
        ax.scatter(values, test, s=40, color="#226b91")
        ax.set_xlabel("validation score (AUD)")
        ax.set_ylabel("test mean (AUD)")
        rho = values.corr(test, method="spearman")
        ax.set_title(f"{name}\nSpearman rho = {rho:.3f}")
        ax.axhline(test.mean(), color="#ae4937", linewidth=0.7, linestyle="--")
    save(fig, "fig_v27_rank")


def normalized_figure() -> None:
    pivot = pd.read_csv(OUT / "v27_regime_pivot.csv", index_col=0)
    scalar = pd.concat(
        [
            pd.read_csv(OUT / "v27_regime_scalar.csv").set_index("event").revenue,
            pd.read_csv(OUT / "v27_scalar_returns.csv").set_index("event").revenue,
        ]
    )
    events = list(CLEAN6)
    labels = [
        event.replace("v27_val_2025_", "").replace("_", " ") for event in events
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5), constrained_layout=True)
    x = np.arange(len(events))
    width = 0.26
    for offset, candidate, color, label in (
        (-width, "pool_0", "#226b91", "mild 2/2/1/0"),
        (0.0, "pool_3", "#267a62", "6/4/2/0"),
        (width, "pool_4", "#ae4937", "6/2/2/2"),
    ):
        ratios = (pivot.loc[candidate, events] / scalar.loc[events]).to_numpy(float)
        axes[0].bar(x + offset, ratios, width, color=color, label=label)
    axes[0].axhline(1.0, color="#162c36", linewidth=0.7)
    axes[0].set_xticks(x, labels, rotation=25, fontsize=7)
    axes[0].set_ylabel("fraction of scalar revenue")
    axes[0].set_title("(a) Clean-six normalized validation ratios")
    axes[0].legend(frameon=False, fontsize=7)
    normalized = pd.read_csv(OUT / "v27_normalized_selection.csv")
    subset = normalized[normalized.block == "clean6"]
    axes[1].bar(
        np.arange(len(subset)),
        subset.test_mean,
        color="#226b91",
    )
    axes[1].set_xticks(
        np.arange(len(subset)), subset.rule, rotation=25, fontsize=7
    )
    axes[1].set_ylabel("test mean (AUD)")
    axes[1].set_title("(b) Clean-six selection rules")
    axes[1].axhline(13105.0, color="#267a62", linestyle="--", linewidth=0.8)
    save(fig, "fig_v27_normalized")


def selection_figure() -> None:
    frame = pd.read_csv(OUT / "v27_normalized_selection.csv")
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    rules = frame.rule.unique()
    x = np.arange(len(rules))
    width = 0.38
    for offset, block, color in (
        (-width / 2, "clean6", "#226b91"),
        (width / 2, "highopp7", "#ae4937"),
    ):
        subset = frame[frame.block == block].set_index("rule").loc[rules]
        ax.bar(x + offset, subset.test_mean, width, color=color, label=block)
        for position, value, candidate in zip(
            x + offset, subset.test_mean, subset.candidate
        ):
            ax.text(
                position,
                value + 80,
                candidate.replace("pool_", ""),
                ha="center",
                fontsize=6,
            )
    ax.set_xticks(x, rules, rotation=20, fontsize=7)
    ax.set_ylabel("test mean (AUD)")
    ax.set_title("Normalized selection: selected ladder and test mean")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v27_selection")


def independent_figure() -> None:
    pivot = pd.read_csv(OUT / "v27_independent_pivot.csv", index_col=0)
    scalar = pd.read_csv(OUT / "v27_independent_scalar.csv").set_index("event").revenue
    labels = [
        event.replace("v27_val_", "").replace("_", " ") for event in INDEP
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.7), constrained_layout=True)
    x = np.arange(len(INDEP))
    width = 0.2
    for offset, candidate, color, label in (
        (-1.5 * width, "pool_0", "#226b91", "mild 2/2/1/0"),
        (-0.5 * width, "pool_2", "#267a62", "4/4/4/0"),
        (0.5 * width, "pool_3", "#c58b2a", "6/4/2/0"),
        (1.5 * width, "pool_11", "#ae4937", "12/8/4/0"),
    ):
        ratios = (pivot.loc[candidate, INDEP] / scalar.loc[INDEP]).to_numpy(float)
        axes[0].bar(x + offset, ratios, width, color=color, label=label)
    axes[0].axhline(1.0, color="#162c36", linewidth=0.7)
    axes[0].set_xticks(x, labels, rotation=30, fontsize=6)
    axes[0].set_ylabel("fraction of scalar revenue")
    axes[0].set_title("(a) Independent-block normalized ratios")
    axes[0].legend(frameon=False, fontsize=6)
    frame = pd.read_csv(OUT / "v27_independent_selection.csv")
    subset = frame[(frame.block == "indep8") & (frame.family == "normalized")]
    axes[1].bar(np.arange(len(subset)), subset.test_mean, color="#226b91")
    axes[1].set_xticks(np.arange(len(subset)), subset.rule, rotation=25, fontsize=6)
    axes[1].set_ylabel("test mean (AUD)")
    axes[1].set_title("(b) Independent-block selection rules")
    axes[1].axhline(13194.0, color="#267a62", linestyle="--", linewidth=0.8)
    save(fig, "fig_v27_independent")


def null_figure() -> None:
    pivot = pd.read_csv(OUT / "v27_independent_pivot.csv", index_col=0)
    scalar = pd.read_csv(OUT / "v27_independent_scalar.csv").set_index("event").revenue
    candidates = ["pool_0", "pool_2", "pool_3", "pool_9", "pool_11", "pool_12"]
    names = ["mild", "4/4/4/0", "6/4/2/0", "8/6/4/1", "12/8/4/0", "13/13/11/11"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5), constrained_layout=True)
    for ax, event, title in (
        (axes[0], "v27_val_2024_01_long_moderate", "(a) 2024-01 long moderate: null separator"),
        (axes[1], "v27_val_2024_06_calm", "(b) 2024-06 calm: over-protection penalty"),
    ):
        values = [float(pivot.loc[candidate, event]) for candidate in candidates]
        values.append(float(scalar[event]))
        ax.bar(np.arange(len(values)), values, color="#226b91")
        ax.set_xticks(
            np.arange(len(values)), names + ["scalar"], rotation=30, fontsize=7
        )
        ax.set_ylabel("event revenue (AUD)")
        ax.set_title(title)
    save(fig, "fig_v27_null")


def grid_figure() -> None:
    frame = pd.read_csv(OUT / "v27_grid_top_test.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    colors = [
        "#ae4937" if row.candidate == "grid_6_6_6_2" else
        "#267a62" if row.candidate == "grid_6_6_0_0" else
        "#226b91"
        for row in frame.itertuples(index=False)
    ]
    ax.scatter(frame.score, frame.test_mean, s=55, c=colors)
    for row in frame.itertuples(index=False):
        if row.candidate not in {
            "grid_6_6_6_2",
            "grid_6_6_0_0",
            "grid_4_4_4_0",
            "grid_6_6_4_2",
        }:
            continue
        ax.annotate(
            row.candidate.replace("grid_", ""),
            (row.score, row.test_mean),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7,
        )
    ax.set_xlabel("validation SN-MM score")
    ax.set_ylabel("test mean (AUD)")
    ax.set_title("210-grid top-10: validation anti-ranks test (rho = -0.904)")
    save(fig, "fig_v27_grid")


def tables() -> None:
    lines = ["# V27 generated tables\n"]
    for name, title in (
        ("v27_rank_information.csv", "Rank information"),
        ("v27_selection_rules.csv", "Three-event selection rules"),
        ("v27_regime_selection.csv", "Regime-diverse selection rules"),
        ("v27_normalized_selection.csv", "Normalized selection rules"),
        ("v27_reweighting_lp.csv", "Three-event exact reweighting"),
        ("v27_regime_reweighting_clean6.csv", "Clean-six exact reweighting"),
        ("v27_regime_reweighting_highopp7.csv", "High-opportunity exact reweighting"),
        ("v27_independent_selection.csv", "Independent-block selection"),
        ("v27_independent_loo.csv", "Independent-block leave-one-out"),
        ("v27_independent_bootstrap.csv", "Independent-block bootstrap"),
        ("v27_rank_bootstrap.csv", "Rank-correlation event bootstrap"),
        ("v27_grid_selection_validation.csv", "210-grid top validation candidates"),
        ("v27_grid_top_test.csv", "210-grid top-10 test performance"),
    ):
        path = OUT / name
        if path.exists():
            lines.append(f"\n## {title}\n")
            lines.append(pd.read_csv(path).head(20).to_markdown(index=False))
    (OUT / "v27_tables.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    style()
    rank_figure()
    normalized_figure()
    selection_figure()
    independent_figure()
    null_figure()
    grid_figure()
    tables()
    print("wrote V27 figures and tables")


if __name__ == "__main__":
    main()
