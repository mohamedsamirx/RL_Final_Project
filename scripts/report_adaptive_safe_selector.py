"""Generate visualization figures and markdown report for Adaptive SPI Meta-Selector."""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/adaptive_safe_selector"


def build_plots(df):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # 1. Grouped Bar Chart of Net Value Across Regimes for SPI
    fig, ax = plt.subplots(figsize=(13, 6), dpi=300)
    
    regimes = df["Regime"].unique()
    methods = df["Method"].unique()
    n_regimes = len(regimes)
    n_methods = len(methods)
    
    x = np.arange(n_regimes)
    width = 0.85 / n_methods
    
    palette = ["#94a3b8", "#ef4444", "#3b82f6", "#10b981", "#8b5cf6", "#f59e0b", "#06b6d4"]
    
    for i, method in enumerate(methods):
        sub = df[df["Method"] == method]
        vals = [sub[sub["Regime"] == r]["Net_Value_AUD"].values[0] if len(sub[sub["Regime"] == r]) > 0 else 0 for r in regimes]
        bars = ax.bar(x + (i - n_methods / 2 + 0.5) * width, vals, width, label=method, color=palette[i % len(palette)], edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=10, fontweight="bold")
    ax.set_ylabel("Marked Net Operating Value (AUD)", fontsize=11, fontweight="bold")
    ax.set_title("Adaptive SPI Meta-Selector: Cross-Regime Performance Comparison", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8.5)
    
    plt.tight_layout()
    fig.savefig(OUT_DIR / "spi_cross_regime_comparison.png")
    fig.savefig(OUT_DIR / "spi_cross_regime_comparison.pdf")
    plt.close(fig)

    # 2. Incremental Gap vs Passive
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    for i, method in enumerate(methods):
        if "Passive Solar" in method:
            continue
        sub = df[df["Method"] == method]
        gaps = [sub[sub["Regime"] == r]["Gap_vs_Passive_AUD"].values[0] for r in regimes]
        ax.plot(regimes, gaps, marker="o", linewidth=2.2, label=method, color=palette[i % len(palette)])

    ax.axhline(0, color="black", linestyle="--", alpha=0.7, label="Passive Solar Baseline (AUD 0.00)")
    ax.set_ylabel("Incremental Value vs Passive (AUD)", fontsize=10, fontweight="bold")
    ax.set_title("Incremental Strategy Advantage Over Doing Nothing (Passive Solar)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    
    plt.tight_layout()
    fig.savefig(OUT_DIR / "spi_incremental_gap.png")
    fig.savefig(OUT_DIR / "spi_incremental_gap.pdf")
    plt.close(fig)


def build_markdown_report(df):
    regimes = df["Regime"].unique()
    
    md = [
        "# Adaptive Safe Policy Improvement (SPI) Meta-Selector: Experimental Report",
        "**Multi-Regime Benchmarking: Calm, Winter Negative-Price, and Extreme Spike Stress**\n",
        "## 1. Overview & Research Objective",
        "This empirical report evaluates the **Adaptive Safe Policy Improvement (SPI) Meta-Selector**, which implements",
        "dynamic policy switching between predictive machine learning controllers (Floor-Aware LightGBM Recourse MPC) and",
        "certified safe baselines (Passive Solar Export / Persistence Recourse MPC). Grounded in the theoretical framework of",
        "Laroche et al. (ICML 2019) and Kakade & Langford (ICML 2002), the meta-selector evaluates candidate actions against a",
        "rigorous physical degradation hurdle and epistemic model disagreement metric before committing battery cycling.\n",
        "## 2. Cross-Regime Performance Table\n",
    ]
    
    cols = ["Regime", "Method", "Net_Value_AUD", "Gap_vs_Passive_AUD", "Full_Cycles", "Total_Curtail_MWh", "Candidate_Execution_Pct"]
    sub_df = df[cols].copy()
    sub_df.columns = ["Regime", "Method", "Net Value (AUD)", "Gap vs Passive (AUD)", "Full Cycles", "Curtail (MWh)", "Cand Exec %"]
    
    # Format
    sub_df["Net Value (AUD)"] = sub_df["Net Value (AUD)"].apply(lambda x: f"${x:,.2f}")
    sub_df["Gap vs Passive (AUD)"] = sub_df["Gap vs Passive (AUD)"].apply(lambda x: f"${x:+,.2f}")
    sub_df["Full Cycles"] = sub_df["Full Cycles"].apply(lambda x: f"{x:.2f}")
    sub_df["Curtail (MWh)"] = sub_df["Curtail (MWh)"].apply(lambda x: f"{x:.2f}")
    sub_df["Cand Exec %"] = sub_df["Cand Exec %"].apply(lambda x: f"{x:.1f}%" if pd.notnull(x) else "N/A")
    
    md.append(sub_df.to_markdown(index=False))
    md.append("\n## 3. Figures & Visualizations")
    md.append("- **Grouped Value Comparison:** `spi_cross_regime_comparison.png`")
    md.append("- **Incremental Strategy Advantage:** `spi_incremental_gap.png`\n")
    
    md_text = "\n".join(md)
    (OUT_DIR / "spi_evaluation_report.md").write_text(md_text)
    print(f"Report written to {OUT_DIR / 'spi_evaluation_report.md'}")


def main():
    csv_path = OUT_DIR / "adaptive_spi_table.csv"
    if not csv_path.exists():
        print(f"Table not found at {csv_path}")
        return
    df = pd.read_csv(csv_path)
    build_plots(df)
    build_markdown_report(df)


if __name__ == "__main__":
    main()
