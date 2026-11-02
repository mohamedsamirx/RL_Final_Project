# Cross-Regime Storage Control & Price Spike Dynamics: Literature Review
**Date:** November 1, 2026  
**Focus:** How Forecasting Models and BESS Controllers Fail and Succeed Across Market Regimes (Calm, Negative-Price, and Extreme Spikes)

---

## 1. The Core Asymmetry of Electricity Price Spikes

In wholesale electricity markets like the Australian NEM, prices are characterized by severe non-normality:
- **Price Cap:** $20,300 / MWh (or $15,000–$17,500 historically).
- **Price Floor:** −$1,000 / MWh.
- **Ordinary Median:** $50 – $100 / MWh.

Because the upside is bounded at $20,300 and the median is $80, a single 5-minute interval at the market cap delivers:
$$\text{Revenue} = 20{,}300 \times 10\text{ MW} \times \frac{5}{60}\text{ h} = \text{AUD } 16{,}916.67.$$
A single five-minute spike interval can equal the entire operating revenue of an ordinary week!

### The Asymmetric Regret of Forecasting Errors:
As established by **Prakash, Bruce, & MacGill (Energy Economics, 2025)** and **Ebrahimi et al. (2026)**:
1. **False-Negative Spike Error (Under-prediction):**  
   If the forecaster fails to predict a spike, the battery remains idle, partially charged, or discharges prematurely during lower pre-spike prices. When the spike hits, the battery has limited or zero deliverable energy.
2. **False-Positive Spike Error (Over-prediction):**  
   If the forecaster hallucinates a spike that never materializes, the battery charges expensively in anticipation and holds stored energy, missing ordinary daytime export or FCAS opportunities.
3. **Lag Error in Autoregressive / Persistence Models:**  
   Naive persistence $p_{t+h} = p_{t-1}$ is inherently reactive. During a single-interval flash spike, persistence reacts *at* the peak, projecting $20,300 / MWh for the next 6 hours! The optimizer attempts to discharge an already drained battery, or if partially full, discharges during the subsequent normal interval when prices have already collapsed back to $70 / MWh.

---

## 2. Theoretical Behavior Across the Three Regimes

| Regime | Price Profile | Key Risk | Best Forecaster Type | Best Control Policy |
|---|---|---|---|---|
| **Regime 1: Calm / Diurnal (Oct 2026)** | $0 to $200 / MWh, high autocorrelation, positive prices | Hallucinated negative prices causing voluntary curtailment; micro-cycling on noise | **Persistence / Persistence-Anchored GBDT** | **Recourse MPC with Calibrated Wear ($15/MWh)** |
| **Regime 2: Negative-Price Dominant (July 2025)** | Heavy daytime solar excess, RRP down to -$30/MWh | Failing to curtail solar during negative prices; charging too late | **Floor-Aware GBDT / Diurnal Regime Forecaster** | **Recourse MPC with Economic Curtailment Allowed ($p < 0$)** |
| **Regime 3: Extreme Spikes (Dec 2025)** | Flash spikes to $20,300/MWh and deep negative dips to -$1,000/MWh | Battery empty during spikes; persistence chasing ghost spikes post-event | **Hybrid Forecaster (GBDT with Spike Classifiers) or Point Planner with State Guard** | **Pre-spike State-of-Charge Preservation / Reserve Headroom Guard** |

---

## 3. Method Enhancements to Test Across Regimes

To establish cross-regime robustness, we compare the following policies across **December 2025**, **July 2025**, and **October 2026**:
1. **Passive Solar Export (Baseline Floor):** $c=0, d=0, r=0$, export $\min(z_t, C)$.
2. **Original Joint MPC (Ridge + Open-Loop):** Linear Ridge, open-loop curtailment fraction, $1 wear.
3. **Ridge + Recourse Curtailment:** Linear Ridge, closed-loop recourse curtailment.
4. **Persistence + Recourse Curtailment:** Pure persistence forecast with closed-loop recourse.
5. **LightGBM + Recourse Curtailment:** Multi-horizon floor-aware GBDT with closed-loop recourse.
6. **Adaptive Safe Policy (SPI-Guard):** Dynamic switching to passive solar when spread hurdles fail.

---

## 4. Key Questions to Answer

1. *Does Persistence fail on December 2025 spikes as predicted by the lag-error theory?*
2. *Does LightGBM outperform Persistence when spikes occur because it learns non-linear pre-spike volatility patterns?*
3. *Does Closed-Loop Recourse Curtailment consistently protect solar export across all three regimes?*
4. *What is the cross-regime ranking of the methods?*
