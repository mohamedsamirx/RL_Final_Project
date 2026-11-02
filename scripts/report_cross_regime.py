"""Generate cross-regime comparison figures and markdown report."""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/cross_regime_study"


def build_plots(df):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # 1. Grouped Bar Chart of Net Value Across Regimes
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    
    regimes = df["Regime"].unique()
    methods = df["Method"].unique()
    n_regimes = len(regimes)
    n_methods = len(methods)
    
    x = np.arange(n_regimes)
    width = 0.8 / n_methods
    
    palette = ["#d97706", "#dc2626", "#ea580c", "#2563eb", "#16a34a", "#9333ea"]
    
    for i, method in enumerate(methods):
        sub = df[df["Method"] == method]
        vals = [sub[sub["Regime"] == r]["Net_Value_AUD"].values[0] if len(sub[sub["Regime"] == r]) > 0 else 0 for r in regimes]
        bars = ax.bar(x + (i - n_methods / 2 + 0.5) * width, vals, width, label=method, color=palette[i % len(palette)], edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=10, fontweight="bold")
    ax.set_ylabel("Marked Net Operating Value (AUD)", fontsize=11, fontweight="bold")
    ax.set_title("Cross-Regime Performance Comparison: Calm vs Winter vs Extreme Spikes", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=9)
    
    plt.tight_layout()
    fig.savefig(OUT_DIR / "cross_regime_comparison.png")
    fig.savefig(OUT_DIR / "cross_regime_comparison.pdf")
    plt.close(fig)

    # 2. Incremental Value (Gap vs Passive) across Regimes
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    for i, method in enumerate(methods):
        if "Passive" in method:
            continue
        sub = df[df["Method"] == method]
        gaps = [sub[sub["Regime"] == r]["Gap_vs_Passive_AUD"].values[0] for r in regimes]
        ax.plot(regimes, gaps, marker="o", linewidth=2, label=method, color=palette[i % len(palette)])

    ax.axhline(0, color="black", linestyle="--", alpha=0.7, label="Passive Solar Reference Floor")
    ax.set_ylabel("Incremental Value vs Passive (AUD)", fontsize=10, fontweight="bold")
    ax.set_title("Incremental Strategy Advantage Over Doing Nothing (Passive Solar)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8.5)
    
    plt.tight_layout()
    fig.savefig(OUT_DIR / "incremental_gap_cross_regime.png")
    fig.savefig(OUT_DIR / "incremental_gap_cross_regime.pdf")
    plt.close(fig)
    print("Cross-regime plots saved successfully.")


def build_markdown_report(df):
    summary_path = OUT_DIR / "README.md"
    
    df_disp = df.copy()
    df_disp["Net_Value_AUD"] = df_disp["Net_Value_AUD"].apply(lambda x: f"AUD {x:,.2f}")
    df_disp["Gap_vs_Passive_AUD"] = df_disp["Gap_vs_Passive_AUD"].apply(lambda x: f"AUD {x:,.2f}")
    df_disp["Full_Cycles"] = df_disp["Full_Cycles"].apply(lambda x: f"{x:.2f}")
    df_disp["Wear_Cost_AUD"] = df_disp["Wear_Cost_AUD"].apply(lambda x: f"AUD {x:,.2f}")
    
    md_table = df_disp[["Regime", "Method", "Net_Value_AUD", "Gap_vs_Passive_AUD", "Full_Cycles", "Wear_Cost_AUD"]].to_markdown(index=False)
    
    report = f"""# Cross-Regime Storage Control & Spike Stress Study
**Scope:** Multi-Seasonal Generalization Across Calm, Negative-Price, and Extreme Spike Regimes  
**Assets:** 20 MW Solar, 20 MWh / 10 MW Battery, 15 MW Grid Connection, 4 MW Contingency FCAS.

---

## Performance Summary Table

{md_table}

---

## Cross-Regime Figures

![Cross Regime Comparison](cross_regime_comparison.png)
*Figure 1: Net operating value (AUD) across Calm (Oct 2026), Winter Negative (July 2025), and Extreme Spike (Dec 2025) regimes.*

![Incremental Gap Cross Regime](incremental_gap_cross_regime.png)
*Figure 2: Incremental value relative to passive solar export across all three market regimes.*
"""
    summary_path.write_text(report)
    print("Report written to", summary_path)


def main():
    csv_file = OUT_DIR / "cross_regime_table.csv"
    if not csv_file.exists():
        print("Waiting for CSV:", csv_file)
        return
    df = pd.read_csv(csv_file)
    build_plots(df)
    build_markdown_report(df)


if __name__ == "__main__":
    main()
