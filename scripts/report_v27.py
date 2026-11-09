"""Build V27 figures and tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v27_regime_selection import CLEAN6, HIGHOPP7, TEST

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
    blocks = {
        "three events": (base, ["feb_2025_long", "apr_2025", "oct_2025"]),
        "clean six": (regime, list(CLEAN6)),
        "high-opportunity seven": (regime, list(HIGHOPP7)),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), constrained_layout=True)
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
    tables()
    print("wrote V27 figures and tables")


if __name__ == "__main__":
    main()
