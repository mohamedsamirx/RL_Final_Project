"""Build crisp, directly-labeled SVG/PNG figures for the A1 poster and interactive site."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = ROOT / "reports/v50_coopt/v50_coopt_summary.json"
MVS_JSON = ROOT / "reports/v50_coopt/v50_mvs_diagnostic.json"
ADV_JSON = ROOT / "reports/v49/v49_advantage.json"
FIG_DIR = ROOT / "reports/final/figures"
WEB_ASSETS = ROOT / "website/assets"

NAVY = "#183d59"
TEAL = "#007b73"
AMBER = "#c46d1b"
RUST = "#a2412a"
SLATE = "#64748b"


def _save_svg_and_png(fig: plt.Figure, stem: str, copy_web: bool = False) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_ASSETS.mkdir(parents=True, exist_ok=True)
    svg_path = FIG_DIR / f"{stem}.svg"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(svg_path, metadata={"Date": None})
    fig.savefig(png_path, dpi=200)
    # Strip trailing whitespace deterministically
    svg_txt = "\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n"
    svg_path.write_text(svg_txt)
    if copy_web:
        (WEB_ASSETS / f"{stem}.svg").write_text(svg_txt)
    plt.close(fig)


def build_controller_ladder(s: dict[str, Any]) -> None:
    order = [
        ("myopic_coopt", "Myopic (H=1)"),
        ("stationary_sdp", "Diurnal SDP"),
        ("neural_adp", "Neural-ADP Co-Opt"),
        ("mpc_milp", "Rolling MILP MPC"),
        ("learned_mpc_vphi", "Causal L-MPC + Vφ"),
        ("oracle_milp", "MILP Benchmark"),
    ]
    nsw = s["summary"]["nsw1_7"]
    all15 = s["summary"]["all15"]
    sa1 = s["summary"]["sa1_8"]

    fig, ax = plt.subplots(figsize=(7.6, 3.25), layout="constrained")
    y = np.arange(len(order))
    h = 0.25
    pct_nsw = [nsw[k]["pct_oracle_inc"] for k, _ in order]
    pct_all = [all15[k]["pct_oracle_inc"] for k, _ in order]
    pct_sa1 = [sa1[k]["pct_oracle_inc"] for k, _ in order]

    ax.barh(y + h, pct_nsw, height=h, color=NAVY, label="NSW1 Held-Out (7 win)")
    ax.barh(y, pct_all, height=h, color=TEAL, label="All Held-Out (15 win)")
    ax.barh(y - h, pct_sa1, height=h, color=AMBER, alpha=0.88, label="SA1 Zero-Shot (8 win)")

    for i, (k, _) in enumerate(order):
        aud_all = all15[k]["mean_inc_aud"]
        aud_nsw = nsw[k]["mean_inc_aud"]
        top_x = max(pct_nsw[i], pct_all[i], pct_sa1[i])
        if k == "learned_mpc_vphi":
            txt = f"NSW1 {pct_nsw[i]:.1f}% (+{aud_nsw:,.0f}) · All {pct_all[i]:.1f}%"
        else:
            txt = f"{pct_all[i]:.1f}% (+{aud_all:,.0f}/win)"
        ax.text(min(top_x + 1.4, 101.5), y[i], txt, va="center", fontsize=8.4, weight="bold" if i == 4 else "normal", color=NAVY)

    ax.set(
        yticks=y,
        yticklabels=[lbl for _, lbl in order],
        xlim=(0, 134),
        xlabel="% of Perfect-Foresight MILP Benchmark (Incremental Value)",
    )
    ax.grid(axis="x", alpha=0.20)
    ax.legend(loc="lower right", frameon=False, fontsize=8.4)
    _save_svg_and_png(fig, "v50_controller_ladder", copy_web=True)


def build_value_stacking(s: dict[str, Any]) -> None:
    evs = s["events"]
    stack_keys = [
        ("solar_curtail_only", "Curtail"),
        ("myopic_coopt", "Myopic H=1"),
        ("stationary_sdp", "Diurnal SDP"),
        ("neural_adp_energy_only", "ADP No-FCAS"),
        ("neural_adp", "Neural-ADP"),
        ("mpc_milp", "Roll MPC"),
        ("learned_mpc_vphi", "L-MPC + Vφ"),
        ("oracle_milp", "Benchmark"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.25), layout="constrained")
    x = np.arange(len(stack_keys))
    curt, arb_net, fcas_tot = [], [], []
    for k, _ in stack_keys:
        curt.append(np.mean([e["policies"][k]["neg_curtail_gain_aud"] for e in evs]))
        e_g = np.mean([e["policies"][k]["energy_arb_and_curtail_aud"] - e["policies"][k]["neg_curtail_gain_aud"] for e in evs])
        w_c = np.mean([e["policies"][k]["wear_cost_aud"] for e in evs])
        arb_net.append(e_g - w_c)
        fcas_tot.append(np.mean([e["policies"][k]["fcas_rev_aud"] for e in evs]))

    curt = np.asarray(curt)
    arb_net = np.asarray(arb_net)
    fcas_tot = np.asarray(fcas_tot)
    pos_arb = np.maximum(arb_net, 0.0)
    neg_arb = np.minimum(arb_net, 0.0)

    ax.bar(x, curt, color="#475569", width=0.58, label="Neg-price curtailment")
    ax.bar(x, pos_arb, bottom=curt, color=NAVY, width=0.58, label="Arbitrage + clipped PV − wear")
    ax.bar(x, neg_arb, color=RUST, width=0.58)
    ax.bar(x, fcas_tot, bottom=curt + pos_arb, color=TEAL, width=0.58, label="4-FCAS capacity + activation")

    totals = curt + arb_net + fcas_tot
    for i, tot in enumerate(totals):
        ax.text(
            x[i],
            max(tot, curt[i] + pos_arb[i] + fcas_tot[i]) + 2200,
            f"+{tot:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            weight="bold" if stack_keys[i][0] in ("neural_adp", "learned_mpc_vphi") else "normal",
            color=NAVY,
        )

    ax.axhline(0, color=SLATE, lw=0.8)
    ax.set(
        xticks=x,
        xticklabels=[lbl for _, lbl in stack_keys],
        ylim=(min(neg_arb.min() * 1.2, -500), totals.max() * 1.16),
        ylabel="Mean Gain / Window (AUD)",
    )
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.20)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0, ncol=1)
    _save_svg_and_png(fig, "v50_value_stacking", copy_web=True)


def build_mvs_critic() -> None:
    mvs = json.loads(MVS_JSON.read_text())
    e_grid = np.asarray(mvs["e_grid"], dtype=float)
    e_mid = 0.5 * (e_grid[:-1] + e_grid[1:])
    val_map = np.asarray(mvs["critic_val_mean_slopes_by_tod"], dtype=float).T  # (20, 288)
    prof = mvs["profiles"]

    fig, (ax_hm, ax_cr) = plt.subplots(
        1, 2, figsize=(8.8, 3.15), gridspec_kw={"width_ratios": [1.05, 1.15]}, layout="constrained"
    )
    cmap = LinearSegmentedColormap.from_list("mvs", ["#f4f7f8", "#b9e1d9", "#2a9d8f", "#183d59", "#c46d1b"])
    im = ax_hm.imshow(
        np.clip(val_map, 0.0, 340.0),
        aspect="auto",
        origin="lower",
        extent=[0.0, 24.0, 0.0, 20.0],
        cmap=cmap,
        vmin=0.0,
        vmax=340.0,
    )
    ax_hm.set(
        xticks=[0, 6, 12, 18, 24],
        xticklabels=["0h", "6h", "12h", "18h", "24h"],
        yticks=[0, 5, 10, 15, 20],
        xlabel="Time of day τ",
        ylabel="SOC E (MWh)",
    )
    ax_hm.set_title("Learned MVS Surface λφ(τ, E)", loc="left", fontsize=9.8, weight="bold", color=NAVY)
    ax_hm.text(12.2, 14.5, "Midday PV\nsurplus\n(<30)", ha="center", va="center", fontsize=7.6, weight="bold", color=NAVY)
    ax_hm.text(18.2, 4.2, "Evening\nramp\n(>300)", ha="center", va="center", fontsize=7.6, weight="bold", color="white")
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.048, pad=0.03)
    cbar.set_label("AUD/MWh", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)

    # Right: PAVA-concave reservation slopes vs SOC (context-shift demonstration)
    c_elev = np.asarray(prof["critic_evening_elevated"])
    c_sdp = np.asarray(prof["sdp_evening_ramp"])
    c_calm = np.asarray(prof["critic_evening_calm_pv"])
    c_mid = np.asarray(prof["critic_midday_solar"])

    ax_cr.step(e_mid, c_elev, where="mid", color=RUST, lw=2.3, label=f"18h Elevated ({c_elev[len(c_elev)//2]:.0f} mid)")
    ax_cr.step(e_mid, c_sdp, where="mid", color=NAVY, lw=1.9, ls="--", label=f"18h Static SDP ({c_sdp[len(c_sdp)//2]:.0f})")
    ax_cr.step(e_mid, c_calm, where="mid", color=TEAL, lw=2.3, label=f"18h Calm + PV ({c_calm[len(c_calm)//2]:.0f})")
    ax_cr.step(e_mid, c_mid, where="mid", color=SLATE, lw=1.8, ls=":", label=f"12h Midday PV ({c_mid[len(c_mid)//2]:.0f})")

    ax_cr.set(
        xlim=(0, 20),
        ylim=(-25, 360),
        xlabel="Stored energy E (MWh)",
        ylabel="Marginal value λφ(E) (AUD/MWh)",
    )
    ax_cr.legend(loc="upper right", frameon=False, fontsize=8.0)
    ax_cr.set_title("Context Shift Around 18:00 Ramp", loc="left", fontsize=9.8, weight="bold", color=NAVY)
    ax_cr.grid(alpha=0.20)
    _save_svg_and_png(fig, "v50_mvs_critic", copy_web=True)


def build_causal_learning_proof(s: dict[str, Any]) -> None:
    rep = s["replays"]["v27_val_2025_06_long_highopp"]
    rrp = np.asarray(rep["oracle_milp"]["rrp"], dtype=float)
    # 24h window centered nicely around the main high-price spike
    peak_i = int(np.argmax(rrp))
    s0 = max(0, min(peak_i - 120, len(rrp) - 288))
    s1 = s0 + 288
    hrs = np.arange(s1 - s0) / 12.0

    soc_lmpc = np.asarray(rep["learned_mpc_vphi"]["e_mwh"][s0:s1], dtype=float)
    soc_nadp = np.asarray(rep["neural_adp"]["e_mwh"][s0:s1], dtype=float)
    soc_mpc = np.asarray(rep["mpc_milp"]["e_mwh"][s0:s1], dtype=float)

    fig, (ax_traj, ax_slope) = plt.subplots(
        2, 1, figsize=(8.2, 4.9), gridspec_kw={"height_ratios": [1.05, 1.0]}, layout="constrained"
    )

    # Top subplot: 24h spike window closed-loop SOC comparison + spot RRP background
    ax_rrp = ax_traj.twinx()
    ax_rrp.spines["top"].set_visible(False)
    ax_rrp.fill_between(hrs, 0.0, np.clip(rrp[s0:s1], 0.0, 2000.0), color="#f2ded9", alpha=0.55)
    ax_rrp.plot(hrs, np.clip(rrp[s0:s1], 0.0, 2000.0), color=RUST, lw=0.9, alpha=0.65)
    ax_rrp.set(ylim=(0, 2350), ylabel="RRP (AUD, cap 2k)")
    ax_rrp.yaxis.label.set_color(RUST)
    ax_rrp.tick_params(axis="y", colors=RUST, labelsize=7.8)

    ax_traj.set_zorder(ax_rrp.get_zorder() + 1)
    ax_traj.patch.set_visible(False)
    ax_traj.plot(hrs, soc_lmpc, color=TEAL, lw=2.3, label="Causal L-MPC+Vφ")
    ax_traj.plot(hrs, soc_nadp, color=AMBER, lw=1.9, label="Neural-ADP")
    ax_traj.plot(hrs, soc_mpc, color=NAVY, lw=1.7, ls="--", label="Rolling MPC")

    ax_traj.text(8.5, 13.2, f"Peak RRP {rrp[s0:s1].max():,.0f}\nAUD/MWh", ha="center", va="center", fontsize=7.8, color=RUST, weight="bold")
    ax_traj.legend(loc="upper right", frameon=False, fontsize=8.0, ncol=3)

    ax_traj.set(xlim=(0, 24), ylim=(-0.6, 22.8), xlabel="Hours in 24h NSW1 Held-Out Window (2025-06)", ylabel="SOC (MWh)")
    ax_traj.set_title("Closed-Loop Trajectory Decisions During Spike Event", loc="left", fontsize=9.8, weight="bold", color=NAVY)
    ax_traj.grid(alpha=0.18)

    # Bottom subplot: Paired slopegraph showing per-window gains with direct win counts
    evs = s["events"]
    nsw_evs = [e for e in evs if e["region"] == "nsw1"]
    sa1_evs = [e for e in evs if e["region"] == "sa1"]

    y1 = np.array([e["policies"]["learned_mpc_no_vphi"]["incremental_over_passive_aud"] / 1000.0 for e in nsw_evs])
    y2 = np.array([e["policies"]["learned_mpc_vphi"]["incremental_over_passive_aud"] / 1000.0 for e in nsw_evs])
    z1 = np.array([e["policies"]["neural_adp"]["incremental_over_passive_aud"] / 1000.0 for e in sa1_evs])
    z2 = np.array([e["policies"]["sa1_adapted_neural_adp"]["incremental_over_passive_aud"] / 1000.0 for e in sa1_evs])

    # Cluster A: x=0 -> x=1 (NSW1 No-V -> Causal L-MPC+V)
    for a, b in zip(y1, y2):
        ax_slope.plot([0.0, 1.0], [a, b], color="#8fa5b2", lw=1.0, alpha=0.65)
    ax_slope.scatter(np.zeros_like(y1), y1, s=24, color=SLATE, alpha=0.8, zorder=3)
    ax_slope.scatter(np.ones_like(y2), y2, s=26, color=TEAL, alpha=0.85, zorder=3)
    ax_slope.plot([0.0, 1.0], [y1.mean(), y2.mean()], color=TEAL, lw=2.8, zorder=4)
    ax_slope.scatter([0.0, 1.0], [y1.mean(), y2.mean()], marker="D", s=68, color=[SLATE, TEAL], edgecolors="white", zorder=5)
    ax_slope.text(0.5, max(y2.mean(), y1.mean()) + 28, f"NSW1 Vφ Gain\n7/7 wins · +17.1k", ha="center", fontsize=8.0, weight="bold", color=TEAL)

    # Cluster B: x=1.8 -> x=2.8 (SA1 Zero-Shot N-ADP -> SA1-Adapted N-ADP)
    for a, b in zip(z1, z2):
        ax_slope.plot([1.8, 2.8], [a, b], color="#dfb895", lw=1.0, alpha=0.75)
    ax_slope.scatter(np.full_like(z1, 1.8), z1, s=24, color=SLATE, alpha=0.8, zorder=3)
    ax_slope.scatter(np.full_like(z2, 2.8), z2, s=26, color=AMBER, alpha=0.85, zorder=3)
    ax_slope.plot([1.8, 2.8], [z1.mean(), z2.mean()], color=AMBER, lw=2.8, zorder=4)
    ax_slope.scatter([1.8, 2.8], [z1.mean(), z2.mean()], marker="D", s=68, color=[SLATE, AMBER], edgecolors="white", zorder=5)
    ax_slope.text(2.3, z2.mean() + 34, f"SA1 Adaptation\n8/8 wins · +18.7k", ha="center", fontsize=8.0, weight="bold", color=AMBER)

    ax_slope.axvline(1.4, color="#d7dfe4", lw=1.1, ls=":")
    ax_slope.set(
        xlim=(-0.35, 3.15),
        xticks=[0.0, 1.0, 1.8, 2.8],
        xticklabels=["L-MPC\n(no Vφ)", "Causal\nL-MPC+Vφ", "Zero-Shot\nN-ADP", "SA1-Adapt\nN-ADP"],
        ylabel="Gain / Window (k AUD)",
    )
    ax_slope.set_title("Paired Same-Architecture Ablations (Per-Window Paired Slopes)", loc="left", fontsize=9.8, weight="bold", color=NAVY)
    ax_slope.grid(axis="y", alpha=0.20)

    _save_svg_and_png(fig, "v50_causal_learning_proof", copy_web=True)


def build_shadow_quadrant() -> None:
    adv = json.loads(ADV_JSON.read_text())
    rows = adv["results"]
    sh = np.array([r["scalar_shadow"] for r in rows], dtype=float)
    ad = np.array([r["advantage_aud"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7.6, 2.75), layout="constrained")
    ax.axhspan(-700, 0, facecolor="#f8ece8", alpha=0.75)
    ax.axhspan(0, 960, facecolor="#e7f4f1", alpha=0.65)
    ax.axhline(0, color=SLATE, lw=1.0)
    ax.axvline(0, color=SLATE, lw=0.8)

    pos_m = ad >= 0
    neg_m = ad < 0
    ax.scatter(sh[pos_m], ad[pos_m], s=42, color=TEAL, alpha=0.88, edgecolors="white", linewidths=0.7, zorder=3)
    ax.scatter(sh[neg_m], ad[neg_m], s=48, color=RUST, alpha=0.92, edgecolors="white", linewidths=0.7, zorder=4)

    # Highlight t443 (-584.50) and t516 (+833.91)
    i_min = int(np.argmin(ad))
    i_max = int(np.argmax(ad))
    ax.scatter([sh[i_min], sh[i_max]], [ad[i_min], ad[i_max]], s=86, facecolors="none", edgecolors=NAVY, linewidths=1.5, zorder=5)
    ax.annotate(
        f"Step 443: shadow +{sh[i_min]:.1f} → {ad[i_min]:+.1f} AUD",
        xy=(sh[i_min], ad[i_min]),
        xytext=(sh[i_min] + 24, ad[i_min] + 130),
        arrowprops=dict(arrowstyle="->", color=RUST, lw=1.1),
        fontsize=8.2,
        weight="bold",
        color=RUST,
    )
    ax.annotate(
        f"Step 516: shadow +{sh[i_max]:.1f} → +{ad[i_max]:.1f} AUD",
        xy=(sh[i_max], ad[i_max]),
        xytext=(sh[i_max] - 118, ad[i_max] - 65),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1),
        fontsize=8.2,
        weight="bold",
        color=TEAL,
    )
    ax.text(
        112,
        420,
        f"28/28 positive local shadows\n7 realize losses · Spearman ρ = {adv['spearman_shadow_advantage']:.3f}",
        fontsize=8.0,
        color=NAVY,
        weight="bold",
    )

    ax.set(
        xlim=(-5, max(sh.max() * 1.12, 220)),
        ylim=(-690, 940),
        xlabel="Local LP Reserve Shadow Dual (AUD/MWh · 5 MW standalone model, δ=0.4392)",
        ylabel="Full-Event Δ (AUD)",
    )
    ax.grid(alpha=0.18)
    _save_svg_and_png(fig, "poster_shadow_quadrant", copy_web=True)


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "v50-poster-figs",
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
        }
    )
    s = json.loads(SUMMARY_JSON.read_text())
    build_controller_ladder(s)
    build_value_stacking(s)
    build_mvs_critic()
    build_causal_learning_proof(s)
    build_shadow_quadrant()
    print("Built all 5 SVG/PNG figures in", FIG_DIR, "and synced SVGs to", WEB_ASSETS)


if __name__ == "__main__":
    main()
