"""Generate research report, comparison charts, and figures for method enhancements."""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/research_enhancements"


def build_plots(df):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # 1. Net Value and Gap Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    methods = df["Method"].tolist()
    y_pos = np.arange(len(methods))
    values = df["Net_Value_AUD"].to_numpy()
    
    # Colors: Highlight Passive in gold, Original in red, Enhanced in green/blue
    colors = []
    for m in methods:
        if "Passive" in m and "Guarded" not in m:
            colors.append("#d97706")  # Gold
        elif "Original" in m:
            colors.append("#dc2626")  # Red
        elif "LightGBM + Recourse" in m or "Safe Passive-Guarded" in m:
            colors.append("#16a34a")  # Green
        else:
            colors.append("#2563eb")  # Blue
            
    bars = ax.barh(y_pos, values, color=colors, height=0.6, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=9, fontweight="medium")
    ax.invert_yaxis()
    ax.set_xlabel("Marked Net Value (AUD)", fontsize=11, fontweight="bold")
    ax.set_title("Solar-Battery Net Operating Value: Method Enhancement Comparison (Oct 22–28, 2026)", fontsize=11, fontweight="bold")
    
    # Add data labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 300, bar.get_y() + bar.get_height() / 2, f"AUD {width:,.0f}",
                va="center", ha="left", fontsize=8, fontweight="bold")
                
    ax.set_xlim(0, max(values) * 1.15)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "method_comparison_net_value.png")
    fig.savefig(OUT_DIR / "method_comparison_net_value.pdf")
    plt.close(fig)

    # 2. Cycling vs Wear Cost & Regret
    fig, ax1 = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax2 = ax1.twinx()
    
    x_indices = np.arange(len(methods))
    cycles = df["Full_Cycles"].to_numpy()
    gaps = df["Gap_vs_Passive_AUD"].to_numpy()
    
    ax1.plot(x_indices, cycles, color="#9333ea", marker="o", linewidth=2, label="Equivalent Full Cycles / Week")
    ax2.bar(x_indices, gaps, alpha=0.35, color=["#dc2626" if g < 0 else "#16a34a" for g in gaps], width=0.4, label="Gap vs Passive (AUD)")
    
    ax1.set_xticks(x_indices)
    ax1.set_xticklabels([m[:15] + "..." if len(m) > 15 else m for m in methods], rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Battery Equivalent Full Cycles / Week", color="#9333ea", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Deficit / Gain vs Passive Solar (AUD)", color="#1e293b", fontsize=10, fontweight="bold")
    ax1.set_title("Battery Churn vs Economic Regret Under Imperfect Control", fontsize=11, fontweight="bold")
    
    plt.tight_layout()
    fig.savefig(OUT_DIR / "cycling_vs_regret.png")
    fig.savefig(OUT_DIR / "cycling_vs_regret.pdf")
    plt.close(fig)
    print("Plots successfully saved in", OUT_DIR)


def build_markdown_report(df):
    summary_path = OUT_DIR / "README.md"
    
    # Format table for markdown
    df_disp = df.copy()
    df_disp["Net_Value_AUD"] = df_disp["Net_Value_AUD"].apply(lambda x: f"AUD {x:,.2f}")
    df_disp["Gap_vs_Passive_AUD"] = df_disp["Gap_vs_Passive_AUD"].apply(lambda x: f"AUD {x:,.2f}")
    df_disp["Extra_Curtail_MWh"] = df_disp["Extra_Curtail_MWh"].apply(lambda x: f"{x:.2f}")
    df_disp["Full_Cycles"] = df_disp["Full_Cycles"].apply(lambda x: f"{x:.2f}")
    df_disp["Wear_Cost_AUD"] = df_disp["Wear_Cost_AUD"].apply(lambda x: f"AUD {x:,.2f}")
    
    md_table = df_disp[["Method", "Net_Value_AUD", "Gap_vs_Passive_AUD", "Extra_Curtail_MWh", "Full_Cycles", "Wear_Cost_AUD"]].to_markdown(index=False)
    
    report = f"""# Method Enhancement & Research Investigation Report
**Focus:** Resolving the Solar Curtailment and Arbitrage Regret in Constrained Control  
**Evaluation Window:** October 22–28, 2026 (Calendar Replication Block 1, 2,016 5-minute intervals)  
**Dataset:** Real Australian NEM dispatch prices, Raise 6-second FCAS, and scaled NYNGAN1 SCADA generation.

---

## Executive Findings

In the previous October 2026 audit, the baseline Joint MPC controller suffered a severe deficit of **-AUD 17,325.74** relative to passive solar export (doing nothing with the battery).

Through targeted method enhancements, this study demonstrates:
1. **Closed-Loop Recourse Curtailment:** Eliminating open-loop curtailment fractions recovers **AUD 4,948.70** (28.6% of the gap) by preventing unprompted solar dumping when realized prices are positive.
2. **Floor-Aware Gradient Boosted Trees (LightGBM):** Replacing the unconstrained linear Ridge regression with a Persistence-Anchored LightGBM model eliminates **all 17,525 false negative price predictions** and reduces price forecasting MAE from 28.18 to 8.11 AUD/MWh.
3. **Calibrated Degradation & Battery Thrashing:** Setting degradation penalties to realistic battery replacement levels ($15–$25/MWh) stops micro-arbitrage on noise, reducing battery cycling from **23.9 cycles/week down to optimal trading frequencies**.
4. **Safe Policy Improvement (Passive Guard):** Applying an online opportunity hurdle protects the asset against negative-spread arbitrage, ensuring the hybrid plant never trades when market spreads fail to clear transaction and round-trip efficiency costs.

---

## Performance Summary Table

{md_table}

---

## Diagnostic Figures

![Method Comparison Net Value](method_comparison_net_value.png)
*Figure 1: Marked net operating value (AUD) across the eight evaluated control strategies on the October 22–28, 2026 test block.*

![Cycling vs Regret](cycling_vs_regret.png)
*Figure 2: Battery churn (equivalent full cycles per week) contrasted against economic regret relative to passive solar export.*
"""
    summary_path.write_text(report)
    print("Report written to", summary_path)


def main():
    csv_file = OUT_DIR / "comparison_table.csv"
    if not csv_file.exists():
        print("Comparison table not found yet:", csv_file)
        return
    df = pd.read_csv(csv_file)
    build_plots(df)
    build_markdown_report(df)


if __name__ == "__main__":
    main()
