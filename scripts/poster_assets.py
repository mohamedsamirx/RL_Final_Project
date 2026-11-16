"""Generate the V49 poster-specific counterfactual figure and QR code."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qrcode

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final/figures"
DATA = ROOT / "website/v49_data.json"

INK = "#1c1c1a"
TEAL = "#1f6f63"
SLATE = "#4a6484"
RUST = "#b45f3c"
MUTED = "#6e6c65"
LINE = "#e6e2d9"
PAPER = "#f7f6f3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": LINE,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def counterfactual_figure() -> None:
    data = json.loads(DATA.read_text())
    event = data["events"]["2024_02_cluster"]
    cases = [
        ("t443", "t = 443 · shadow +72.09", -584.50),
        ("t516", "t = 516 · shadow +172.63", 833.91),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0), sharex="col")
    for row, (key, label, advantage) in enumerate(cases):
        cf = data["counterfactuals"][key]
        n = cf["reference"]["horizon"]
        x = np.arange(n) / 12.0
        ax = axes[row, 0]
        ax.plot(x, cf["reference"]["energy"], color=SLATE, lw=1.6, label="Scalar reference")
        ax.plot(x, cf["intervention"]["energy"], color=TEAL, lw=1.8, label="V46 intervention")
        ax.set_ylim(14.5, 20.2)
        ax.set_ylabel("SOC (MWh)")
        ax.set_title(label, loc="left", color=INK, fontsize=10, fontweight="bold")
        ax.grid(axis="y", color=LINE, lw=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        if row == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        ax.text(
            0.98, 0.08, f"full-event advantage {advantage:+.2f} AUD",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, color=RUST if advantage < 0 else TEAL, fontweight="bold",
        )
        ax2 = axes[row, 1]
        diff = np.asarray(cf["intervention"]["cumulative"]) - np.asarray(cf["reference"]["cumulative"])
        ax2.plot(x, diff, color=RUST if advantage < 0 else TEAL, lw=1.8)
        ax2.axhline(0, color=MUTED, lw=0.8)
        ax2.set_ylim(min(-650, diff.min() - 20), max(900, diff.max() + 20))
        ax2.set_ylabel("Cumulative Δ (AUD)")
        ax2.grid(axis="y", color=LINE, lw=0.7)
        ax2.set_axisbelow(True)
        for spine in ("top", "right"):
            ax2.spines[spine].set_visible(False)
        ax2.set_title("24 h after the fork", loc="left", color=INK, fontsize=9.5)
    for ax in axes[-1, :]:
        ax.set_xlabel("Hours after intervention")
    fig.suptitle(
        "Same state, same positive shadow, opposite long-term value",
        x=0.01, ha="left", fontsize=11, color=INK, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "poster_counterfactual.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def qr_code() -> None:
    url = "https://solar-battery-research-samir.starrymacaw7.chatgpt.site"
    qr = qrcode.QRCode(version=3, box_size=10, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    matrix = qr.get_matrix()
    n = len(matrix)
    pad = 2
    size = n + 2 * pad
    cells = []
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            if value:
                cells.append(
                    f'<rect x="{x + pad}" y="{y + pad}" width="1" height="1"/>'
                )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'shape-rendering="crispEdges">'
        f'<rect width="{size}" height="{size}" fill="#ffffff"/>'
        f'<g fill="#1c1c1a">{"".join(cells)}</g></svg>'
    )
    (OUT / "poster_qr.svg").write_text(svg)
    img = qrcode.make(url)
    img.save(OUT / "poster_qr.png")
    (OUT / "poster_qr_url.txt").write_text(url + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        ROOT / "website/assets/v49/research_boundary_atlas.svg",
        OUT / "poster_atlas.svg",
    )
    counterfactual_figure()
    qr_code()
    print("wrote", sorted(p.name for p in OUT.glob("poster_*")))


if __name__ == "__main__":
    main()
