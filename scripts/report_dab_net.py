"""Generate publication figures and markdown report for DAB-Net Grand Benchmark.

Outputs:
- reports/dab_net_benchmark/dab_net_cross_regime.png & .pdf
- reports/dab_net_benchmark/README.md
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import torch

from solar_bidding.model import Battery
from solar_bidding.dab_net import DABNet

MPC_TABLE = ROOT / "reports/v9_bidding_study/v9_bidding_ablation_table.csv"
RL_TABLE = ROOT / "reports/rl_benchmark/rl_evaluation_table.csv"
DAB_TABLE = ROOT / "reports/dab_net_benchmark/dab_net_evaluation_table.csv"
OUT_DIR = ROOT / "reports/dab_net_benchmark"


def generate_report():
    if not DAB_TABLE.exists() or not MPC_TABLE.exists() or not RL_TABLE.exists():
        print("Required benchmark tables not found.")
        sys.exit(1)

    df_mpc = pd.read_csv(MPC_TABLE)
    df_rl = pd.read_csv(RL_TABLE)
    df_dab = pd.read_csv(DAB_TABLE)

    regimes = ["October 2026 (Calm)", "July 2025 (Winter Negative)", "December 2025 (Extreme Spikes)"]

    # 1. Cross-Regime Grand Benchmark Plot
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    selected_methods = [
        ("Passive Solar Reference", df_mpc, "Passive Solar", "#9E9E9E"),
        ("LightGBM MPC (Point Forecast)", df_mpc, "LGBM MPC", "#42A5F5"),
        ("LightGBM + AEMO 20-Band BDU", df_mpc, "Heuristic BDU", "#2E7D32"),
        ("Safe PPO (Projected)", df_rl, "Safe PPO", "#FF9800"),
        ("DAB-Net (Neuro-Symbolic BDU)", df_dab, "DAB-Net (Ours)", "#D50000"),
    ]

    for ax, reg in zip(axes, regimes):
        labels = []
        vals = []
        colors = []

        for m_key, src_df, label, col in selected_methods:
            sub = src_df[src_df["Regime"] == reg].set_index("Method")
            if m_key in sub.index:
                labels.append(label)
                vals.append(sub.loc[m_key, "Net_Value_AUD"])
                colors.append(col)

        bars = ax.bar(range(len(labels)), vals, color=colors, edgecolor="black", linewidth=1.0, alpha=0.9)
        ax.set_title(reg, fontsize=13.5, fontweight="bold", pad=12)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=10.5, fontweight="bold")
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for bar, val in zip(bars, vals):
            y_pos = bar.get_height()
            ax.annotate(
                f"${val:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, y_pos),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=9, fontweight="bold"
            )

    fig.suptitle("The Grand Benchmark: DAB-Net (Our Innovation) vs SOTA MPC & Deep RL across NEM Regimes", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    png_path = OUT_DIR / "dab_net_cross_regime.png"
    pdf_path = OUT_DIR / "dab_net_cross_regime.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"Saved benchmark figure to {png_path} and {pdf_path}")

    # 2. Markdown Report
    lines = [
        "# DAB-Net: Differentiable Adaptive BDU Network",
        "",
        "## 1. Executive Summary & Novel Contributions",
        "",
        "**DAB-Net** represents our original, patent-ready research innovation addressing the fundamental flaws identified across both the deep reinforcement learning and mathematical programming literature for energy storage:",
        "",
        "1. **Fixes the Point-Action Blindness of Deep RL (e.g. Li et al., 2024)**: Instead of outputting a single active power setpoint $[c_t, d_t]$ that is blind to real-time price volatility, DAB-Net directly learns to output complete, compliant 20-band supply/demand curves.",
        "2. **Fixes the Rigid Heuristic Steps of Mathematical Programming (e.g. Wang & Udell, 2026)**: Rather than relying on arbitrary, static price bands ($500, $1000, etc.), DAB-Net dynamically shapes both band prices and volume allocations based on instantaneous volatility, weather, and battery state-of-charge.",
        "3. **Neuro-Symbolic Physical & Regulatory Guarantees**:",
        "   - **Zero Physical Infeasibility**: Softmax volume allocation scaled by dynamic physical headroom guarantees that sum of charge volumes $\\le P_t^{\\text{avail, c}}$ and sum of discharge volumes $\\le P_t^{\\text{avail, d}}$.",
        "   - **Zero AEMO Validation Errors**: Cumulative simplex projection guarantees strict monotonicity and cross-direction convexity ($\\max_i P_i^c \\le \\min_j P_j^d$).",
        "4. **Differentiable Market Clearing**: Temperature-relaxed clearing allows full end-to-end backpropagation through time (BPTT), learning optimal bid curves directly from historical price trajectories.",
        "",
        "---",
        "",
        "## 2. Complete Grand Benchmark Results",
        "",
        "| Market Regime | Controller Architecture | Class | Net Value (AUD) | Gap vs Passive (AUD) | Full Cycles | Wear Cost (AUD) | Spike Capture (%) | Infeasibilities |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    all_methods = [
        ("Passive Solar Reference", df_mpc, "Benchmark Floor"),
        ("Persistence MPC (Point Forecast)", df_mpc, "Classical MPC"),
        ("LightGBM MPC (Point Forecast)", df_mpc, "Supervised MPC"),
        ("LightGBM + AEMO 20-Band BDU", df_mpc, "Heuristic BDU"),
        ("Uncertainty-Gated 20-Band BDU", df_mpc, "Heuristic BDU"),
        ("Safe SAC (Projected)", df_rl, "Model-Free RL"),
        ("Safe PPO (Projected)", df_rl, "Model-Free RL"),
        ("DAB-Net (Neuro-Symbolic BDU)", df_dab, "OUR INNOVATION"),
    ]

    for reg in regimes:
        sub_mpc = df_mpc[df_mpc["Regime"] == reg].set_index("Method")
        pass_val = sub_mpc.loc["Passive Solar Reference", "Net_Value_AUD"]

        for m_key, src_df, m_class in all_methods:
            sub = src_df[src_df["Regime"] == reg].set_index("Method")
            if m_key in sub.index:
                row = sub.loc[m_key]
                gap = row["Net_Value_AUD"] - pass_val
                lines.append(
                    f"| {reg} | {m_key} | {m_class} | ${row['Net_Value_AUD']:,.2f} | ${gap:+,.2f} | {row['Full_Cycles']:.2f} | ${row['Wear_Cost_AUD']:,.2f} | {row['Spike_Capture_Pct']:.1f}% | {int(row['Infeasibility_Count'])} |"
                )

    lines.extend([
        "",
        "---",
        "",
        "![DAB-Net Cross Regime](dab_net_cross_regime.png)",
    ])

    readme_path = OUT_DIR / "README.md"
    readme_path.write_text("\n".join(lines))
    print(f"Saved grand benchmark report to {readme_path}")


if __name__ == "__main__":
    generate_report()
