"""Build V28 figures and tables."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports/v28"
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


def normalization_figure() -> None:
    frame = pd.read_csv(OUT / "v28_normalization_robustness.csv")
    frame = frame[(frame.block == "indep8") & (frame.rule == "mean_min")]
    labels = {
        "ratio": "G/S",
        "gain_floor": "(G-S)/max(S,1000)",
        "gain_median": "(G-S)/median(S)",
        "log_ratio": "log ratio",
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = ["#267a62" if candidate == "pool_2" else "#ae4937" for candidate in frame.candidate]
    ax.bar(
        np.arange(len(frame)),
        frame.test_mean,
        color=colors,
    )
    for position, row in enumerate(frame.itertuples(index=False)):
        ax.text(
            position,
            row.test_mean + 60,
            row.candidate.replace("pool_", ""),
            ha="center",
            fontsize=7,
        )
    ax.set_xticks(np.arange(len(frame)), [labels[name] for name in frame.normalization], fontsize=7)
    ax.set_ylabel("test mean (AUD/event)")
    ax.set_title("Normalization selects different protective ladders")
    ax.axhline(13194.0, color="#267a62", linestyle="--", linewidth=0.8)
    save(fig, "fig_v28_normalization")


def dass_figure() -> None:
    frame = pd.read_csv(OUT / "v28_dass_summary.csv")
    designs = ["dass", "random", "chronological", "severity", "regime"]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(designs))
    width = 0.36
    for offset, size, color in ((-width / 2, 6, "#226b91"), (width / 2, 8, "#c58b2a")):
        values = [
            float(frame[(frame.design == design) & (frame["size"] == size)].test_mean.iloc[0])
            for design in designs
        ]
        ax.bar(x + offset, values, width, color=color, label=f"|S|={size}")
    ax.set_xticks(x, designs, rotation=20, fontsize=7)
    ax.set_ylabel("mean test (AUD/event)")
    ax.set_title("DASS does not beat random or chronological coverage")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v28_dass")


def equivalence_figure() -> None:
    payload = json.loads((OUT / "v28_equivalence.json").read_text())
    candidates = payload["candidates"]
    matrix = pd.DataFrame(
        [[payload["pair_equivalence_counts"][a][b] for b in candidates] for a in candidates],
        index=candidates,
        columns=candidates,
    )
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    image = ax.imshow(matrix.to_numpy(), cmap="Blues", vmin=0, vmax=5)
    ax.set_xticks(np.arange(len(candidates)), [c.replace("grid_", "") for c in candidates], rotation=45, fontsize=6)
    ax.set_yticks(np.arange(len(candidates)), [c.replace("grid_", "") for c in candidates], fontsize=6)
    ax.set_title("Bid-vector equivalence count across five events")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "fig_v28_equivalence")


def tables() -> None:
    lines = ["# V28 generated tables\n"]
    for name, title in (
        ("v28_normalization_robustness.csv", "Normalization robustness"),
        ("v28_independent10_selection.csv", "Ten-event selection"),
        ("v28_independent10_loo.csv", "Ten-event leave-one-out"),
        ("v28_independent10_bootstrap.csv", "Ten-event bootstrap"),
        ("v28_dass_summary.csv", "DASS vs baselines"),
    ):
        path = OUT / name
        if path.exists():
            lines.append(f"\n## {title}\n")
            lines.append(pd.read_csv(path).head(25).to_markdown(index=False))
    (OUT / "v28_tables.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    style()
    normalization_figure()
    dass_figure()
    equivalence_figure()
    tables()
    print("wrote V28 figures and tables")


if __name__ == "__main__":
    main()
