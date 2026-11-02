# Adaptive Safe Policy Improvement (SPI) Meta-Selector: Experimental Report
**Multi-Regime Benchmarking: Calm, Winter Negative-Price, and Extreme Spike Stress**

## 1. Overview & Research Objective
This empirical report evaluates the **Adaptive Safe Policy Improvement (SPI) Meta-Selector**, which implements
dynamic policy switching between predictive machine learning controllers (Floor-Aware LightGBM Recourse MPC) and
certified safe baselines (Passive Solar Export / Persistence Recourse MPC). Grounded in the theoretical framework of
Laroche et al. (ICML 2019) and Kakade & Langford (ICML 2002), the meta-selector evaluates candidate actions against a
rigorous physical degradation hurdle and epistemic model disagreement metric before committing battery cycling.

## 2. Cross-Regime Performance Table

| Regime                         | Method                            | Net Value (AUD)   | Gap vs Passive (AUD)   |   Full Cycles |   Curtail (MWh) | Cand Exec %   |
|:-------------------------------|:----------------------------------|:------------------|:-----------------------|--------------:|----------------:|:--------------|
| October 2026 (Calm)            | Passive Solar Reference           | $55,205.62        | $+0.00                 |          0    |           45.96 | N/A           |
| October 2026 (Calm)            | Ridge (Open-Loop Baseline)        | $37,937.53        | $-17,268.09            |         23.94 |          220.57 | N/A           |
| October 2026 (Calm)            | Persistence + Recourse            | $56,477.95        | $+1,272.33             |          8.25 |           76.93 | N/A           |
| October 2026 (Calm)            | LightGBM + Recourse               | $53,590.53        | $-1,615.09             |          3.6  |           96.65 | N/A           |
| October 2026 (Calm)            | SPI Meta-Selector (Base: Passive) | $53,573.90        | $-1,631.72             |          3.6  |           96.65 | 83.4%         |
| October 2026 (Calm)            | SPI Meta-Selector (Base: Persist) | $55,549.32        | $+343.70               |          6.72 |           95.59 | 83.4%         |
| October 2026 (Calm)            | SPI Meta-Selector + Spike Guard   | $55,549.32        | $+343.70               |          6.72 |           95.59 | 83.4%         |
| July 2025 (Winter Negative)    | Passive Solar Reference           | $12,957.53        | $+0.00                 |          0    |           25.09 | N/A           |
| July 2025 (Winter Negative)    | Ridge (Open-Loop Baseline)        | $25,509.58        | $+12,552.05            |          9.89 |           94.6  | N/A           |
| July 2025 (Winter Negative)    | Persistence + Recourse            | $24,807.43        | $+11,849.90            |          9.01 |          107.51 | N/A           |
| July 2025 (Winter Negative)    | LightGBM + Recourse               | $30,045.05        | $+17,087.52            |         14.07 |           85.4  | N/A           |
| July 2025 (Winter Negative)    | SPI Meta-Selector (Base: Passive) | $30,044.80        | $+17,087.27            |         14.07 |           85.4  | 99.9%         |
| July 2025 (Winter Negative)    | SPI Meta-Selector (Base: Persist) | $30,045.05        | $+17,087.52            |         14.07 |           85.4  | 99.9%         |
| July 2025 (Winter Negative)    | SPI Meta-Selector + Spike Guard   | $30,045.05        | $+17,087.52            |         14.07 |           85.4  | 99.9%         |
| December 2025 (Extreme Spikes) | Passive Solar Reference           | $55,693.24        | $+0.00                 |          0    |           32.34 | N/A           |
| December 2025 (Extreme Spikes) | Ridge (Open-Loop Baseline)        | $93,945.71        | $+38,252.47            |         19.83 |          144.39 | N/A           |
| December 2025 (Extreme Spikes) | Persistence + Recourse            | $97,456.86        | $+41,763.62            |         11.22 |          122.43 | N/A           |
| December 2025 (Extreme Spikes) | LightGBM + Recourse               | $86,099.95        | $+30,406.71            |         12.57 |           91.76 | N/A           |
| December 2025 (Extreme Spikes) | SPI Meta-Selector (Base: Passive) | $87,775.74        | $+32,082.50            |         11.94 |           88.76 | 98.7%         |
| December 2025 (Extreme Spikes) | SPI Meta-Selector (Base: Persist) | $88,572.15        | $+32,878.91            |         12.03 |           88.59 | 98.7%         |
| December 2025 (Extreme Spikes) | SPI Meta-Selector + Spike Guard   | $98,753.88        | $+43,060.64            |         11.08 |           85.06 | 98.7%         |

## 3. Figures & Visualizations
- **Grouped Value Comparison:** `spi_cross_regime_comparison.png`
- **Incremental Strategy Advantage:** `spi_incremental_gap.png`
