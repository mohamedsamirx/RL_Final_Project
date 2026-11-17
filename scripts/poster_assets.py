"""Generate poster-specific V49 scientific figures and QR code."""

from __future__ import annotations

import json
import os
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
SITE_URL = os.environ.get(
    "V49_SITE_URL", "https://mohamedsamirx.github.io/rl-final-project-site/"
).rstrip("/") + "/"

INK = "#1c1c1a"
TEAL = "#1f6f63"
SLATE = "#4a6484"
RUST = "#b45f3c"
MUTED = "#6e6c65"
LINE = "#e6e2d9"
PALE = "#e7f1ec"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.edgecolor": LINE,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def clean(ax):
    ax.grid(axis="y", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def boundary_and_bids() -> None:
    data = json.loads(DATA.read_text())
    delta = data["battery"]["delta_mwh"]
    eta = data["battery"]["eta_discharge"]
    dt = 1 / 12
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), gridspec_kw={"width_ratios": [1.05, 1]})

    e = np.linspace(15.7, 16.55, 700)
    allowance = lambda r: np.minimum(delta, np.maximum(0, e - r))
    rule = np.maximum(0, np.minimum(20, 16 - 4 * np.maximum(0, e - 16)))
    power = lambda a: np.minimum(5.0, a * eta / dt)
    ax = axes[0]
    ax.axvspan(16, 16 + delta, color=PALE, zorder=0)
    ax.plot(e, power(allowance(16)), color=SLATE, lw=1.8, label="Scalar R = 16")
    ax.plot(e, power(allowance(15.8)), color=RUST, lw=1.8, ls="--", label="Constant R = 15.80")
    ax.plot(e, power(allowance(rule)), color=TEAL, lw=2.2, label="V46 release")
    ax.axvline(16.05, color=INK, lw=0.8, ls=":")
    ax.axvline(16 + delta, color=MUTED, lw=0.8, ls=":")
    ax.set_xlim(15.7, 16.55)
    ax.set_ylim(0, 5.2)
    ax.set_xlabel("Stored energy E (MWh)")
    ax.set_ylabel("Protected-band offer (MW)")
    ax.set_title("Exact effective boundary", loc="left", color=INK, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.text(16.08, 4.7, "0.4392 MWh", fontsize=8.2, color=TEAL, fontweight="bold")
    clean(ax)

    event = data["bids"]["2024_02_cluster"]
    state = event["energies"]["16.1"]
    bands = [85, 150, 350, 1500, 5000, 15000]
    x = np.arange(len(bands))
    width = 0.24
    colors = {"scalar": SLATE, "constant": RUST, "rule": TEAL}
    ax = axes[1]
    for j, policy in enumerate(("scalar", "constant", "rule")):
        values = state["policies"][policy]["qd"]
        ax.bar(x + (j - 1) * width, values, width, color=colors[policy],
               label={"scalar": "R = 16", "constant": "R = 15.80", "rule": "V46"}[policy])
    ax.axvline(np.where(np.array(bands) >= event["price_aud_mwh"])[0][0] - 0.5,
               color=RUST, lw=1.0, ls="--")
    ax.set_xticks(x, ["85", "150", "350", "1.5k", "5k", "15k"])
    ax.set_xlabel("Discharge price band (AUD/MWh)")
    ax.set_ylabel("Offered quantity (MW)")
    ax.set_ylim(0, 5.2)
    ax.set_title("Actual optimizer bids at E = 16.10 MWh", loc="left", color=INK, fontweight="bold")
    ax.text(0.02, 0.94, f"realized price {event['price_aud_mwh']:.0f}", transform=ax.transAxes,
            fontsize=8.0, color=RUST, va="top")
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "poster_boundary_bids.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def economic_14() -> None:
    data = json.loads(DATA.read_text())
    rows = data["experiment"]
    labels = [row["label"] for row in rows]
    y = np.arange(len(rows))
    gs = [row["policies"]["rule"]["net_aud"] - row["policies"]["scalar"]["net_aud"] for row in rows]
    gc = [row["policies"]["rule"]["net_aud"] - row["policies"]["constant"]["net_aud"] for row in rows]
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    for i, row in enumerate(rows):
        color = TEAL if row["panel"] == "selection5" else SLATE
        ax.plot([gs[i]], [i + 0.12], marker="o", ms=4.6, color=color, zorder=3)
        ax.plot([gc[i]], [i - 0.12], marker="s", ms=4.3, color=RUST, zorder=3,
                markerfacecolor=RUST if row["panel"] == "selection5" else "white",
                markeredgecolor=RUST)
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(y, labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("V46 net gain over baseline (AUD/event)")
    ax.set_xlim(-150, 470)
    ax.grid(axis="x", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.scatter([], [], color=TEAL, marker="o", label="vs R = 16 · selected")
    ax.scatter([], [], color=SLATE, marker="o", label="vs R = 16 · complement")
    ax.scatter([], [], color=RUST, marker="s", label="vs tuned R = 15.80")
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax.set_title("All 14 paired events: the tuned baseline removes most of the gain",
                 loc="left", color=INK, fontweight="bold", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "poster_economic14.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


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
        x = np.arange(n) * 5 / 60
        ax = axes[row, 0]
        ax.plot(x, cf["reference"]["energy"], color=SLATE, lw=1.5, label="Scalar reference")
        ax.plot(x, cf["intervention"]["energy"], color=TEAL, lw=1.7, label="V46 intervention")
        ax.axvline(24, color=MUTED, lw=0.8, ls=":")
        ax.text(24.4, 19.8, "24 h", fontsize=7.5, color=MUTED, va="top")
        ax.set_ylim(9.5, 20.2)
        ax.set_ylabel("SOC (MWh)")
        ax.set_title(label, loc="left", color=INK, fontsize=9, fontweight="bold")
        clean(ax)
        if row == 0:
            ax.legend(frameon=False, fontsize=8.0, loc="lower left")
        ax.text(
            0.98, 0.08, f"full-event advantage {advantage:+.2f} AUD",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.0, color=RUST if advantage < 0 else TEAL, fontweight="bold",
        )
        ax2 = axes[row, 1]
        diff = (
            np.asarray(cf["intervention"]["cumulative"])
            - np.asarray(cf["reference"]["cumulative"])
            + cf["terminal_mark_aud"]
            * (np.asarray(cf["intervention"]["energy"]) - np.asarray(cf["reference"]["energy"]))
        )
        ax2.plot(x, diff, color=RUST if advantage < 0 else TEAL, lw=1.8)
        ax2.axhline(0, color=MUTED, lw=0.8)
        ax2.axvline(24, color=MUTED, lw=0.8, ls=":")
        ax2.set_ylabel("Net Δ incl. terminal (AUD)")
        clean(ax2)
        ax2.set_title("Full remaining event; endpoint = headline", loc="left", color=INK, fontsize=8.5)
    for ax in axes[-1, :]:
        ax.set_xlabel("Hours after intervention")
    fig.suptitle(
        "Same state, same positive shadow, opposite long-term value",
        x=0.01, ha="left", fontsize=10.5, color=INK, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "poster_counterfactual.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def inverse_figure() -> None:
    data = json.loads(DATA.read_text())["inverse"]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.3), gridspec_kw={"width_ratios": [0.9, 0.9, 1.4]})
    labels = ["Feb", "Nov", "Apr"]
    reduced = data["reduced"]
    axes[0].bar(labels, [row["slack"] for row in reduced], color=[TEAL, SLATE, RUST])
    axes[0].set_title("Reduced 3-state slack", loc="left", color=INK, fontweight="bold", fontsize=8)
    axes[0].set_ylabel("AUD")
    clean(axes[0])
    full = data["full"]
    axes[1].bar(labels, [row["objective_regret"] * 1e8 for row in full], color=TEAL)
    axes[1].set_title("Single-state regret ×10⁻⁸", loc="left", color=INK, fontweight="bold", fontsize=8)
    axes[1].set_ylabel("AUD")
    clean(axes[1])
    caps = [150.0, 500.0, 1000.0, 5000.0, 10000.0, None]
    x = np.arange(len(caps))
    for event, color in zip(("v27_val_2024_02_cluster", "v27_val_2024_11_long", "v27_val_2025_04_short"),
                            (TEAL, SLATE, RUST)):
        rows = [next(r for r in data["joint"] if r["event"] == event and r["slope_cap"] == cap) for cap in caps]
        vals = [r["slack"] for r in rows]
        axes[2].plot(x, vals, color=color, lw=1.2, label=labels[["v27_val_2024_02_cluster",
                                                               "v27_val_2024_11_long",
                                                               "v27_val_2025_04_short"].index(event)])
        for i, row in enumerate(rows):
            axes[2].scatter(
                x[i], vals[i], s=30,
                facecolor=color if row["converged"] else "white",
                edgecolor=color, zorder=3, linewidth=1.1,
            )
    axes[2].set_xticks(x, ["150", "500", "1k", "5k", "10k", "∞"])
    axes[2].set_title("Joint 3-state slack by cap", loc="left", color=INK, fontweight="bold", fontsize=8)
    axes[2].set_xlabel("Maximum supergradient")
    axes[2].set_ylabel("AUD")
    axes[2].legend(frameon=False, fontsize=7.5, loc="upper right")
    clean(axes[2])
    fig.suptitle("13/18 converged certificates; 5 unresolved; 49/63 robust converged — no universal theorem",
                 x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "poster_inverse.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def qr_code() -> None:
    url = SITE_URL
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
                cells.append(f'<rect x="{x + pad}" y="{y + pad}" width="1" height="1"/>')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'shape-rendering="crispEdges"><rect width="{size}" height="{size}" fill="#ffffff"/>'
        f'<g fill="#1c1c1a">{"".join(cells)}</g></svg>'
    )
    (OUT / "poster_qr.svg").write_text(svg)
    qrcode.make(url).save(OUT / "poster_qr.png")
    (OUT / "poster_qr_url.txt").write_text(url + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        ROOT / "website/assets/v49/research_boundary_atlas.svg",
        OUT / "poster_atlas.svg",
    )
    boundary_and_bids()
    economic_14()
    counterfactual_figure()
    inverse_figure()
    qr_code()
    print("wrote", sorted(p.name for p in OUT.glob("poster_*")))


if __name__ == "__main__":
    main()
