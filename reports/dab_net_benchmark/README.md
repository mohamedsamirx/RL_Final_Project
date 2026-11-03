# DAB-Net: Differentiable Adaptive BDU Network

## 1. Executive Summary & Novel Contributions

**DAB-Net** represents our original, patent-ready research innovation addressing the fundamental flaws identified across both the deep reinforcement learning and mathematical programming literature for energy storage:

1. **Fixes the Point-Action Blindness of Deep RL (e.g. Li et al., 2024)**: Instead of outputting a single active power setpoint $[c_t, d_t]$ that is blind to real-time price volatility, DAB-Net directly learns to output complete, compliant 20-band supply/demand curves.
2. **Fixes the Rigid Heuristic Steps of Mathematical Programming (e.g. Wang & Udell, 2026)**: Rather than relying on arbitrary, static price bands ($500, $1000, etc.), DAB-Net dynamically shapes both band prices and volume allocations based on instantaneous volatility, weather, and battery state-of-charge.
3. **Neuro-Symbolic Physical & Regulatory Guarantees**:
   - **Zero Physical Infeasibility**: Softmax volume allocation scaled by dynamic physical headroom guarantees that sum of charge volumes $\le P_t^{\text{avail, c}}$ and sum of discharge volumes $\le P_t^{\text{avail, d}}$.
   - **Zero AEMO Validation Errors**: Cumulative simplex projection guarantees strict monotonicity and cross-direction convexity ($\max_i P_i^c \le \min_j P_j^d$).
4. **Differentiable Market Clearing**: Temperature-relaxed clearing allows full end-to-end backpropagation through time (BPTT), learning optimal bid curves directly from historical price trajectories.

---

## 2. Complete Grand Benchmark Results

| Market Regime | Controller Architecture | Class | Net Value (AUD) | Gap vs Passive (AUD) | Full Cycles | Wear Cost (AUD) | Spike Capture (%) | Infeasibilities |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| October 2026 (Calm) | Passive Solar Reference | Benchmark Floor | $55,205.62 | $+0.00 | 0.00 | $0.00 | 0.0% | 0 |
| October 2026 (Calm) | Persistence MPC (Point Forecast) | Classical MPC | $58,952.75 | $+3,747.12 | 8.13 | $325.12 | 0.0% | 0 |
| October 2026 (Calm) | LightGBM MPC (Point Forecast) | Supervised MPC | $57,655.32 | $+2,449.70 | 3.69 | $147.71 | 0.0% | 0 |
| October 2026 (Calm) | LightGBM + AEMO 20-Band BDU | Heuristic BDU | $55,412.76 | $+207.14 | 0.17 | $6.67 | 0.0% | 0 |
| October 2026 (Calm) | Uncertainty-Gated 20-Band BDU | Heuristic BDU | $57,219.61 | $+2,013.99 | 1.64 | $65.41 | 0.0% | 0 |
| October 2026 (Calm) | Safe SAC (Projected) | Model-Free RL | $52,798.12 | $-2,407.50 | 9.05 | $362.17 | 0.0% | 0 |
| October 2026 (Calm) | Safe PPO (Projected) | Model-Free RL | $61,219.42 | $+6,013.80 | 7.22 | $288.95 | 0.0% | 0 |
| October 2026 (Calm) | DAB-Net (Neuro-Symbolic BDU) | OUR INNOVATION | $55,463.35 | $+257.73 | 0.26 | $10.53 | 0.0% | 0 |
| July 2025 (Winter Negative) | Passive Solar Reference | Benchmark Floor | $12,957.53 | $+0.00 | 0.00 | $0.00 | 0.0% | 0 |
| July 2025 (Winter Negative) | Persistence MPC (Point Forecast) | Classical MPC | $25,406.19 | $+12,448.66 | 9.15 | $366.20 | 0.0% | 0 |
| July 2025 (Winter Negative) | LightGBM MPC (Point Forecast) | Supervised MPC | $29,811.04 | $+16,853.51 | 14.06 | $562.51 | 0.0% | 0 |
| July 2025 (Winter Negative) | LightGBM + AEMO 20-Band BDU | Heuristic BDU | $24,799.83 | $+11,842.30 | 3.38 | $135.35 | 0.0% | 0 |
| July 2025 (Winter Negative) | Uncertainty-Gated 20-Band BDU | Heuristic BDU | $26,067.46 | $+13,109.94 | 3.92 | $156.69 | 0.0% | 0 |
| July 2025 (Winter Negative) | Safe SAC (Projected) | Model-Free RL | $8,031.81 | $-4,925.71 | 10.74 | $429.65 | 0.0% | 0 |
| July 2025 (Winter Negative) | Safe PPO (Projected) | Model-Free RL | $22,060.13 | $+9,102.60 | 6.91 | $276.32 | 0.0% | 0 |
| July 2025 (Winter Negative) | DAB-Net (Neuro-Symbolic BDU) | OUR INNOVATION | $13,566.05 | $+608.53 | 0.26 | $10.53 | 0.0% | 0 |
| December 2025 (Extreme Spikes) | Passive Solar Reference | Benchmark Floor | $55,693.24 | $+0.00 | 0.00 | $0.00 | 0.0% | 0 |
| December 2025 (Extreme Spikes) | Persistence MPC (Point Forecast) | Classical MPC | $97,697.31 | $+42,004.07 | 11.12 | $444.69 | 29.9% | 0 |
| December 2025 (Extreme Spikes) | LightGBM MPC (Point Forecast) | Supervised MPC | $89,994.54 | $+34,301.30 | 12.65 | $505.88 | 43.1% | 0 |
| December 2025 (Extreme Spikes) | LightGBM + AEMO 20-Band BDU | Heuristic BDU | $120,026.90 | $+64,333.66 | 5.69 | $227.58 | 35.8% | 0 |
| December 2025 (Extreme Spikes) | Uncertainty-Gated 20-Band BDU | Heuristic BDU | $123,888.22 | $+68,194.99 | 6.06 | $242.21 | 41.1% | 0 |
| December 2025 (Extreme Spikes) | Safe SAC (Projected) | Model-Free RL | $91,175.11 | $+35,481.87 | 12.79 | $511.58 | 58.9% | 0 |
| December 2025 (Extreme Spikes) | Safe PPO (Projected) | Model-Free RL | $100,493.34 | $+44,800.10 | 6.60 | $263.92 | 41.5% | 0 |
| December 2025 (Extreme Spikes) | DAB-Net (Neuro-Symbolic BDU) | OUR INNOVATION | $122,377.48 | $+66,684.24 | 0.90 | $35.93 | 70.5% | 0 |

---

![DAB-Net Cross Regime](dab_net_cross_regime.png)