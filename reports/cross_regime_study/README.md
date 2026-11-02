# Cross-Regime Storage Control & Spike Stress Study
**Scope:** Multi-Seasonal Generalization Across Calm, Negative-Price, and Extreme Spike Regimes  
**Assets:** 20 MW Solar, 20 MWh / 10 MW Battery, 15 MW Grid Connection, 4 MW Contingency FCAS.

---

## Performance Summary Table

| Regime                         | Method                     | Net_Value_AUD   | Gap_vs_Passive_AUD   |   Full_Cycles | Wear_Cost_AUD   |
|:-------------------------------|:---------------------------|:----------------|:---------------------|--------------:|:----------------|
| October 2026 (Calm)            | Passive Solar Reference    | AUD 55,205.62   | AUD 0.00             |          0    | AUD 0.00        |
| October 2026 (Calm)            | Ridge (Open-Loop Baseline) | AUD 37,937.53   | AUD -17,268.09       |         23.94 | AUD 957.53      |
| October 2026 (Calm)            | Ridge + Recourse           | AUD 42,898.40   | AUD -12,307.22       |         23.94 | AUD 957.53      |
| October 2026 (Calm)            | Persistence + Recourse     | AUD 56,477.95   | AUD 1,272.33         |          8.25 | AUD 330.04      |
| October 2026 (Calm)            | LightGBM + Recourse        | AUD 53,590.53   | AUD -1,615.09        |          3.6  | AUD 143.93      |
| October 2026 (Calm)            | Safe Guarded (Wear $15)    | AUD 51,971.30   | AUD -3,234.32        |          1.17 | AUD 701.32      |
| July 2025 (Winter Negative)    | Passive Solar Reference    | AUD 12,957.53   | AUD 0.00             |          0    | AUD 0.00        |
| July 2025 (Winter Negative)    | Ridge (Open-Loop Baseline) | AUD 25,509.58   | AUD 12,552.05        |          9.89 | AUD 395.77      |
| July 2025 (Winter Negative)    | Ridge + Recourse           | AUD 25,608.54   | AUD 12,651.01        |          9.89 | AUD 395.77      |
| July 2025 (Winter Negative)    | Persistence + Recourse     | AUD 24,807.43   | AUD 11,849.90        |          9.01 | AUD 360.56      |
| July 2025 (Winter Negative)    | LightGBM + Recourse        | AUD 30,045.05   | AUD 17,087.52        |         14.07 | AUD 562.92      |
| July 2025 (Winter Negative)    | Safe Guarded (Wear $15)    | AUD 25,436.31   | AUD 12,478.79        |          6.78 | AUD 4,068.57    |
| December 2025 (Extreme Spikes) | Passive Solar Reference    | AUD 55,693.24   | AUD 0.00             |          0    | AUD 0.00        |
| December 2025 (Extreme Spikes) | Ridge (Open-Loop Baseline) | AUD 93,945.71   | AUD 38,252.47        |         19.83 | AUD 793.08      |
| December 2025 (Extreme Spikes) | Ridge + Recourse           | AUD 97,236.23   | AUD 41,542.99        |         19.83 | AUD 793.08      |
| December 2025 (Extreme Spikes) | Persistence + Recourse     | AUD 97,456.86   | AUD 41,763.62        |         11.22 | AUD 448.61      |
| December 2025 (Extreme Spikes) | LightGBM + Recourse        | AUD 86,099.95   | AUD 30,406.71        |         12.57 | AUD 502.93      |
| December 2025 (Extreme Spikes) | Safe Guarded (Wear $15)    | AUD 83,079.33   | AUD 27,386.09        |          9.56 | AUD 5,737.32    |

---

## Cross-Regime Figures

![Cross Regime Comparison](cross_regime_comparison.png)
*Figure 1: Net operating value (AUD) across Calm (Oct 2026), Winter Negative (July 2025), and Extreme Spike (Dec 2025) regimes.*

![Incremental Gap Cross Regime](incremental_gap_cross_regime.png)
*Figure 2: Incremental value relative to passive solar export across all three market regimes.*
