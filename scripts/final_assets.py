"""Build the figures for the final course report and presentation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final/figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1C1C1A"
TEAL = "#1F6F63"
AMBER = "#B45F3C"
RED = "#B45F3C"
GRAY = "#6E6C65"
LIGHT = "#E7F1EC"
CREAM = "#F7F6F3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.edgecolor": "#D1D5DB",
    "axes.labelcolor": "#374151",
    "xtick.color": "#374151",
    "ytick.color": "#374151",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def economic() -> None:
    scalar = json.loads((ROOT / "reports/v47/v47_scalar_challenge.json").read_text())
    rule_p = scalar["rule_panel"]["mean_event_gain"]
    rule_c = scalar["rule_complement"]["mean_event_gain"]
    const_p = scalar["selected_panel"]["mean_event_gain"]
    const_c = scalar["selected_complement"]["mean_event_gain"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(2)
    w = 0.28
    ax.bar(x - w, [rule_p, rule_c], w, color=NAVY, label="V46 SOC-release rule")
    ax.bar(x, [const_p, const_c], w, color=TEAL, label="Tuned constant R=15.80")
    ax.bar(x + w, [0, 0], w, color=GRAY, label="Scalar R=16 (baseline)")
    for i, (a, b) in enumerate([(rule_p, const_p), (rule_c, const_c)]):
        ax.text(i - w, a + 4, f"{a:.1f}", ha="center", va="bottom", fontsize=9, color=NAVY)
        ax.text(i, b + 4, f"{b:.1f}", ha="center", va="bottom", fontsize=9, color=TEAL)
    ax.set_xticks(x, ["Five-event selection panel", "Nine-event complement"])
    ax.set_ylabel("Mean event gain over scalar R=16 (AUD)")
    ax.set_title("Most of the V46 gain is a lower reserve level", loc="left", color=NAVY)
    ax.set_ylim(0, 200)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "fig1_economic.png")


def allowance() -> None:
    delta = 0.43920675745948756
    e = np.linspace(0, 20, 4001)
    scalar = np.minimum(delta, np.maximum(0, e - 16.0))
    v46 = np.minimum(delta, np.maximum(0, 5 * (e - 16.0)))
    const = np.minimum(delta, np.maximum(0, e - 15.80))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.2, 1]})
    for ax, lo, hi, title in ((axes[0], 0, 20, "Effective protected allowance"), (axes[1], 15.75, 16.55, "Boundary layer")):
        ax.plot(e, scalar, color=GRAY, lw=2, label="Scalar R=16")
        ax.plot(e, v46, color=NAVY, lw=2.4, label="V46 rule")
        ax.plot(e, const, color=TEAL, lw=2, ls="--", label="Constant 15.80")
        ax.axvspan(16.0, 16.0 + delta, color=LIGHT, zorder=0)
        ax.axvline(16.05, color=AMBER, lw=1.2, ls=":")
        ax.axvline(16.0 + delta, color=GRAY, lw=1.0, ls=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.02, delta * 1.08)
        ax.set_xlabel("State of charge E (MWh)")
        ax.set_ylabel("a$_R$(E) (MWh)")
        ax.set_title(title, loc="left", color=NAVY)
        ax.grid(color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].annotate("16.4392", xy=(16.4392, 0.02), xytext=(17.2, 0.10),
                     fontsize=8, color=GRAY, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    axes[0].annotate("16.0878", xy=(16.0878, delta), xytext=(16.9, 0.33),
                     fontsize=8, color=NAVY, arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
    axes[1].annotate("16.05", xy=(16.05, 0.25), xytext=(16.10, 0.36),
                     fontsize=8, color=AMBER)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "fig2_allowance.png")


def constant_challenge() -> None:
    frame = pd.read_csv(ROOT / "reports/v47/v47_scalar_panel_summary.csv")
    comp = pd.read_csv(ROOT / "reports/v47/v47_scalar_complement_summary.csv")
    consts = frame[frame.controller.str.startswith("const_")].copy()
    consts["r"] = consts.controller.str.replace("const_", "").astype(float)
    consts = consts.sort_values("r")
    ccomp = comp.set_index("controller")
    rule_p = float(frame.loc[frame.controller == "rule", "mean_event_gain"].iloc[0])
    rule_c = float(comp.loc[comp.controller == "rule", "mean_event_gain"].iloc[0])
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.plot(consts.r, consts.mean_event_gain, marker="o", color=NAVY, lw=2, label="Panel five")
    ax.plot(consts.r, [ccomp.loc[c, "mean_event_gain"] for c in consts.controller],
            marker="s", color=TEAL, lw=2, label="Complement nine")
    ax.axhline(rule_p, color=NAVY, lw=1.2, ls="--", alpha=0.7,
               label="V46 rule (panel)")
    ax.axhline(rule_c, color=TEAL, lw=1.2, ls="--", alpha=0.7,
               label="V46 rule (complement)")
    ax.scatter([15.80], [consts.loc[consts.r == 15.80, "mean_event_gain"].iloc[0]],
               s=90, color=AMBER, zorder=5)
    ax.annotate("R=15.80\nbest constant", xy=(15.80, consts.loc[consts.r == 15.80, "mean_event_gain"].iloc[0]),
                xytext=(16.15, 120), fontsize=8, color=AMBER,
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.9))
    ax.set_xlabel("Constant reserve R (MWh)")
    ax.set_ylabel("Mean event gain over scalar (AUD)")
    ax.set_title("Fine constant challenge: the tuned constant captures most of the gain", loc="left", color=NAVY)
    ax.grid(color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
    save(fig, "fig3_constant_challenge.png")


def advantage() -> None:
    frame = pd.read_csv(ROOT / "reports/v49/v49_advantage.csv")
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    pos = frame[frame.advantage_aud > 0]
    neg = frame[frame.advantage_aud < 0]
    ax.scatter(pos.scalar_shadow, pos.advantage_aud, s=55, color=TEAL, edgecolor="white", linewidth=0.6, label="Positive advantage")
    ax.scatter(neg.scalar_shadow, neg.advantage_aud, s=55, color=RED, edgecolor="white", linewidth=0.6, label="Negative advantage")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    for _, row in frame.iterrows():
        if row.event == "v27_val_2024_02_cluster" and row.t in (443, 516):
            ax.annotate(
                "cluster t=443\n−584.5" if row.t == 443 else "cluster t=516\n+833.9",
                xy=(row.scalar_shadow, row.advantage_aud),
                xytext=(100, -260) if row.t == 443 else (145, 520),
                fontsize=8, color=RED if row.t == 443 else TEAL,
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7),
            )
    ax.set_xlabel("Scalar reserve shadow price at the state (AUD/MWh)")
    ax.set_ylabel("Realized one-step advantage (AUD)")
    ax.set_title("Local shadow price does not rank long-term advantage", loc="left", color=NAVY)
    ax.grid(color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.text(0.98, 0.02, "28 action-differing states  ·  Spearman −0.098", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=GRAY)
    save(fig, "fig4_advantage.png")


def representability() -> None:
    reduced = json.loads((ROOT / "reports/v49/v49_representability.json").read_text())
    joint = json.loads((ROOT / "reports/v49/v49_representability_joint.json").read_text())
    event_keys = [
        "v27_val_2024_02_cluster",
        "v27_val_2024_11_long",
        "v27_val_2025_04_short",
    ]
    events = ["cluster t=516", "2024-11 t=2216", "2025-04 t=1073"]
    red_slacks = [
        next(r["slack"] for r in reduced["results"] if r["event"] == e)
        for e in event_keys
    ]
    caps = [150.0, 500.0, 1000.0, 5000.0, 10000.0, None]
    cap_labels = ["150", "500", "1k", "5k", "10k", "∞"]
    colors = [NAVY, TEAL, AMBER]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.4), gridspec_kw={"width_ratios": [1, 1.55]})
    axes[0].bar(events, red_slacks, color=colors)
    axes[0].set_title("Reduced 3-state risk-neutral", loc="left", color=NAVY)
    axes[0].set_ylabel("Inverse slack (AUD)")
    axes[0].tick_params(axis="x", rotation=20)
    for i, v in enumerate(red_slacks):
        axes[0].text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=8)
    x = np.arange(len(caps))
    for color, event, label in zip(colors, event_keys, events):
        rows = [
            next(r for r in joint["rows"] if r["event"] == event and r["slope_cap"] == cap)
            for cap in caps
        ]
        vals = [r["slack"] for r in rows]
        axes[1].plot(x, vals, color=color, lw=1.6, label=label, zorder=2)
        for j, row in enumerate(rows):
            filled = bool(row["cvar_converged"])
            axes[1].scatter(
                x[j], vals[j], s=58, zorder=3,
                facecolor=color if filled else "white",
                edgecolor=color, linewidth=1.4,
            )
    axes[1].set_xticks(x, cap_labels)
    axes[1].set_xlabel("Maximum supergradient cap (AUD/MWh)")
    axes[1].set_title("Joint 3-state full CVaR/charging", loc="left", color=NAVY)
    axes[1].set_ylabel("Inverse slack (AUD)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].text(
        0.02, 0.02,
        "filled = converged certificate  ·  open = unconverged",
        transform=axes[1].transAxes, fontsize=7.5, color=GRAY,
    )
    for ax in axes:
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle(
        "Joint test: 13/18 certified, 5/18 unconverged; no representable case",
        x=0.01, ha="left", fontsize=11, color=NAVY,
    )
    save(fig, "fig5_representability.png")


def main() -> None:
    economic()
    allowance()
    constant_challenge()
    advantage()
    representability()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
