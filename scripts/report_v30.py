"""Build V30 figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports/v30"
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


def cabs_figure() -> None:
    frame = pd.read_csv(OUT / "v30_cabs_returns.csv")
    pivot = frame.pivot_table(index=["panel", "event"], columns="controller", values="revenue")
    diff = (pivot["cabs_robust"] - pivot["scalar"]).sort_values()
    colors = ["#ae4937" if value < 0 else "#267a62" for value in diff]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.bar(np.arange(len(diff)), diff.values, color=colors)
    ax.axhline(0, color="#162c36", linewidth=0.8)
    ax.set_xticks(
        np.arange(len(diff)),
        [f"{panel.split('_')[0]}:{event.replace('v27_val_', '').replace('sa1_', '')}" for panel, event in diff.index],
        rotation=75,
        fontsize=5,
    )
    ax.set_ylabel("CABS − scalar (AUD/event)")
    ax.set_title("CABS loses at onsets; wins on calm events are small")
    save(fig, "fig_v30_cabs")


def onset_figure() -> None:
    payload = json.loads((OUT / "v30_onset_hazard.json").read_text())
    bins = payload["bins"]
    labels = [row["trailing_bin"] for row in bins]
    rates = [100 * row["onset_rate_2h"] for row in bins]
    shares = payload["onset_share_by_trailing_bin"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(np.arange(len(bins)), rates, color="#226b91")
    for index, row in enumerate(bins):
        ax.text(
            index,
            rates[index] + 0.1,
            f"{100 * shares.get(row['trailing_bin'], 0):.0f}% of onsets",
            ha="center",
            fontsize=6,
        )
    ax.set_xticks(np.arange(len(bins)), labels, rotation=20, fontsize=7)
    ax.set_ylabel("P(severe interval within 2 h), %")
    ax.set_xlabel("trailing 24 h severe fraction")
    ax.set_title("Onset hazard rises with recent severity, but 61% of onsets come from zero")
    save(fig, "fig_v30_onset")


def main() -> None:
    style()
    cabs_figure()
    onset_figure()
    print("wrote V30 figures")


if __name__ == "__main__":
    main()
