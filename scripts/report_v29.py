"""Build V29 figures and tables."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v27_regime_selection import TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v29"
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


def duration_figure() -> None:
    raw = pd.read_csv(OUT / "v29_duration_returns.csv")
    controllers = ["mild", "def_4_4_4_0", "def_6_4_2_0", "def_12_8_4_0", "def_6_6_6_2", "scalar"]
    labels = ["mild", "4/4/4/0", "6/4/2/0", "12/8/4/0", "6/6/6/2", "scalar"]
    capacities = [10.0, 20.0, 40.0]
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    x = np.arange(len(controllers))
    width = 0.26
    for offset, capacity, color in zip((-width, 0.0, width), capacities, ("#226b91", "#267a62", "#c58b2a")):
        subset = raw[(raw.capacity == capacity) & (raw.event.isin(TEST))]
        values = [float(subset[subset.controller == c].revenue.mean()) for c in controllers]
        ax.bar(x + offset, values, width, color=color, label=f"{int(capacity)} MWh")
    ax.set_xticks(x, labels, rotation=20, fontsize=7)
    ax.set_ylabel("test mean (AUD/event)")
    ax.set_title("Optimal protection depends on battery duration")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v29_duration")


def equivalence_figure() -> None:
    payload = json.loads((OUT / "v29_equivalence_full.json").read_text())
    counts = payload["class_counts"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), constrained_layout=True)
    labels = ["2024-05", "Jan 2026"]
    values = [counts["v27_val_2024_05_long_highopp"], counts["jan_2026"]]
    axes[0].bar(labels, values, color=["#ae4937", "#226b91"])
    axes[0].set_ylabel("behavioral classes (of 210)")
    axes[0].set_title("(a) Distinct bid-vector classes")
    for index, value in enumerate(values):
        axes[0].text(index, value + 3, str(value), ha="center", fontsize=8)
    sizes = sorted([len(group) for group in payload["groups"]["jan_2026"]], reverse=True)
    axes[1].bar(np.arange(len(sizes)), sizes, color="#226b91")
    axes[1].set_xlabel("class rank (Jan 2026)")
    axes[1].set_ylabel("ladders in class")
    axes[1].set_title("(b) Class-size distribution")
    save(fig, "fig_v29_equivalence")


def tables() -> None:
    lines = ["# V29 generated tables\n"]
    for name, title in (
        ("v29_duration_selection.csv", "Duration selection"),
        ("v29_equivalence_full.json", "Full equivalence class counts"),
        ("v29_objective_summary.csv", "Sign and rank-stability objectives"),
        ("v29_sa1_selection.csv", "SA1 replication"),
    ):
        path = OUT / name
        if path.exists():
            lines.append(f"\n## {title}\n")
            if path.suffix == ".csv":
                lines.append(pd.read_csv(path).head(25).to_markdown(index=False))
            else:
                payload = json.loads(path.read_text())
                lines.append("```json\n" + json.dumps(payload.get("class_counts", payload), indent=2)[:4000] + "\n```")
    (OUT / "v29_tables.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    style()
    duration_figure()
    equivalence_figure()
    tables()
    print("wrote V29 figures and tables")


if __name__ == "__main__":
    main()
