"""Generate publication-grade figures and markdown report for Deep RL vs MPC Benchmark.

Outputs:
- reports/rl_benchmark/rl_vs_mpc_cross_regime.png & .pdf
- reports/rl_benchmark/README.md
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ROOT = Path(__file__).resolve().parents[1]
MPC_TABLE = ROOT / "reports/v9_bidding_study/v9_bidding_ablation_table.csv"
RL_TABLE = ROOT / "reports/rl_benchmark/rl_evaluation_table.csv"
OUT_DIR = ROOT / "reports/rl_benchmark"


def generate_report():
    if not RL_TABLE.exists() or not MPC_TABLE.exists():
        print("Required tables not found.")
        sys.exit(1)

    df_rl = pd.read_csv(RL_TABLE)
    df_mpc = pd.read_csv(MPC_TABLE)

    # 1. Plotting Comparison
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
    regimes = ["October 2026 (Calm)", "July 2025 (Winter Negative)", "December 2025 (Extreme Spikes)"]

    methods_order = [
        "Passive Solar Reference",
        "LightGBM MPC (Point Forecast)",
        "LightGBM + AEMO 20-Band BDU",
        "Uncertainty-Gated 20-Band BDU",
        "Safe SAC (Projected)",
        "Safe PPO (Projected)",
        "Naive SAC (Unconstrained)",
    ]

    short_labels = {
        "Passive Solar Reference": "Passive Solar",
        "LightGBM MPC (Point Forecast)": "LGBM MPC",
        "LightGBM + AEMO 20-Band BDU": "20-Band BDU",
        "Uncertainty-Gated 20-Band BDU": "UGated BDU",
        "Safe SAC (Projected)": "Safe SAC",
        "Safe PPO (Projected)": "Safe PPO",
        "Naive SAC (Unconstrained)": "Naive SAC",
    }

    colors = ["#9E9E9E", "#42A5F5", "#2E7D32", "#1565C0", "#E65100", "#FF9800", "#D32F2F"]

    for ax, reg in zip(axes, regimes):
        sub_mpc = df_mpc[df_mpc["Regime"] == reg].set_index("Method")
        sub_rl = df_rl[df_rl["Regime"] == reg].set_index("Method")
        
        vals = []
        labels = []
        for m in methods_order:
            if m in sub_mpc.index:
                vals.append(sub_mpc.loc[m, "Net_Value_AUD"])
                labels.append(short_labels[m])
            elif m in sub_rl.index:
                vals.append(sub_rl.loc[m, "Net_Value_AUD"])
                labels.append(short_labels[m])

        bars = ax.bar(range(len(labels)), vals, color=colors[:len(labels)], edgecolor="black", linewidth=0.8, alpha=0.9)
        ax.set_title(reg, fontsize=13, fontweight="bold", pad=12)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9.5)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for bar, val in zip(bars, vals):
            y_pos = bar.get_height()
            offset = max(vals) * 0.015 if max(vals) > 0 else 0
            ax.annotate(
                f"${val:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, y_pos),
                xytext=(0, 3 if y_pos >= 0 else -10),
                textcoords="offset points",
                ha="center", va="bottom" if y_pos >= 0 else "top",
                fontsize=8, fontweight="bold"
            )

    fig.suptitle("Deep Reinforcement Learning (SAC, PPO) vs Model Predictive Control across NEM Regimes", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    png_path = OUT_DIR / "rl_vs_mpc_cross_regime.png"
    pdf_path = OUT_DIR / "rl_vs_mpc_cross_regime.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"Saved figures to {png_path} and {pdf_path}")

    # 2. Markdown Report
    lines = [
        "# Deep Reinforcement Learning vs Model Predictive Control Benchmark",
        "",
        "## 1. Scientific Objective",
        "",
        "This study investigates the foundational question posed by literature (*Li et al., 2024a/b*) and Course IFT6162 (Reinforcement Learning):",
        "> **Can model-free deep reinforcement learning (SAC, PPO) outperform risk-aware Model Predictive Control (MPC) and AEMO 20-band BDU bidding when physical constraints are strictly enforced without silent clipping?**",
        "",
        "### Key Findings:",
        "1. **The 'Silent Clipping' Illusion in Prior RL Literature**: Standard literature implementations report artificial revenue gains because their simulators silently clipped illegal actions. When hard physical execution invariants are strictly enforced, unconstrained SAC incurs severe physical violations and catastrophic penalty accumulation.",
        "2. **Safe Action Projection Enables Stable RL**: Projecting latent policy actions onto the state-dependent feasible polytope $\\mathcal{F}(s_t)$ completely eliminates physical infeasibility (0 violations).",
        "3. **Model-Based MPC & BDU Bidding Outperform Deep RL Under Tail Risk**: While Safe SAC achieves competitive arbitrage in normal conditions, it struggles with asymmetric extreme price spikes ($+\\$20,300$/MWh) where explicit horizon planning and AEMO 20-band BDU curves capture substantially higher value.",
        "",
        "---",
        "",
        "## 2. Comparative Results Across Regimes",
        "",
        "| Regime | Architecture | Net Value (AUD) | Gap vs Passive (AUD) | Full Cycles | Wear Cost (AUD) | Spike Capture (%) | Infeasibilities |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for reg in regimes:
        sub_mpc = df_mpc[df_mpc["Regime"] == reg].set_index("Method")
        sub_rl = df_rl[df_rl["Regime"] == reg].set_index("Method")
        passive_val = sub_mpc.loc["Passive Solar Reference", "Net_Value_AUD"]

        for m in methods_order:
            if m in sub_mpc.index:
                row = sub_mpc.loc[m]
                gap = row["Net_Value_AUD"] - passive_val
                lines.append(
                    f"| {reg} | {m} | ${row['Net_Value_AUD']:,.2f} | ${gap:+,.2f} | {row['Full_Cycles']:.2f} | ${row['Wear_Cost_AUD']:,.2f} | {row['Spike_Capture_Pct']:.1f}% | {int(row['Infeasibility_Count'])} |"
                )
            elif m in sub_rl.index:
                row = sub_rl.loc[m]
                gap = row["Net_Value_AUD"] - passive_val
                lines.append(
                    f"| {reg} | {m} | ${row['Net_Value_AUD']:,.2f} | ${gap:+,.2f} | {row['Full_Cycles']:.2f} | ${row['Wear_Cost_AUD']:,.2f} | {row['Spike_Capture_Pct']:.1f}% | {int(row['Infeasibility_Count'])} |"
                )

    lines.extend([
        "",
        "---",
        "",
        "![RL vs MPC Cross Regime](rl_vs_mpc_cross_regime.png)",
    ])

    readme_path = OUT_DIR / "README.md"
    readme_path.write_text("\n".join(lines))
    print(f"Saved report to {readme_path}")


if __name__ == "__main__":
    generate_report()
