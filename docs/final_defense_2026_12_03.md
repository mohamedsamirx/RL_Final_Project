# IFT6162 poster defense rehearsal

Poster session: **Thursday, December 3, 2026, 13:30–15:30 at Mila**. [Official project brief](https://pierrelucbacon.com/rlbook/interactive/projects.html)

## One-minute elevator pitch

> A co-located 20 MW solar farm and 20 MWh / 10 MW battery behind a 15 MW grid connection has to commit energy bids and 4-FCAS reserves before seeing the next 5-minute price, solar irradiance, or reserve activations. Solving each interval greedily (`Myopic H=1`) fails badly, capturing only 7.4% of the Perfect-Foresight MILP benchmark over 15 held-out AEMO windows.
>
> We formulate the full joint control problem $x_{t+1}=f(x_t, u_t, w_t)$ using strictly causal $\mathcal{F}_{t-1}$ observations, worst-case reserve sustainment ($\delta_{\mathrm{joint}}=0.8772\,\mathrm{MWh}$), and online solar curtailment recourse — guaranteeing **zero violations across all 29,664 intervals**. Comparing against Rolling MILP MPC (Li et al. 2024) and Stationary Diurnal SDP (Zheng et al. 2023) trained pre-Feb 2025: inside the identical 10-band LP, residual PAVA-concave **Neural-ADP** improves on `12/15` windows (`+8,337 AUD/win`, `6/7` in NSW1); inside the direct MILP, **Causal Learned-MPC + $V_\phi$** (with zero future market look-ahead, using $\phi_t \in \mathcal{F}_{t-1}$ plus deterministic terminal clock $\tau_{t+H}$) captures **57.0%** of the MILP benchmark in NSW1 (**+79,792 AUD/win**, **+11,884/day**, **7/7 wins**, `+15,798` over Rolling MPC), while pre-2026 **SA1-Adapted Neural-ADP** wins **8/8** (**+18,678 AUD/win** to `+37,072`). Finally, on the earlier 5 MW standalone-battery study ($\delta=0.4392\,\mathrm{MWh}$), local shadow duals ($\rho = -0.098$) and static reserve curves fail to capture multi-step continuation value.

## Six poster panels

1. **System & Control Formulation ($x_{t+1}=f(x_t,u_t,w_t)$):** 20 MW solar + 20 MWh / 10 MW battery behind 15 MW connection, joint energy + 4-FCAS (`R6, L6, RReg, LReg`) capacity allocation under historical AEMO prices and simulated reserve activations. Guarantees **0 / 29,664 violations** ($\delta_{\mathrm{joint}} = 0.8772\,\mathrm{MWh}$).
2. **Held-Out 15-Window Benchmark & Same-Architecture Comparison:** 7 NSW1 (6 reused earlier-study events + 1 fresh 5-day Nov 2026 window) + 8 2026 SA1 windows. All 15 MILP benchmarks solved to status `0` (max MIP gap $9.2\times 10^{-5}$). Highlights paired LP (`Neural-ADP` vs. `SDP`) and paired MILP (`Causal L-MPC + V_\phi` vs. `Rolling MPC`).
3. **Value Stacking & Co-Location Synergy:** Neg-price curtailment (`+4,850 AUD/win`), 4-FCAS (`+3,750 AUD/win` in L-MPC), and clipped-PV recovery (`52.0 MWh/win` on NSW1; `33.7 MWh/win` overall) deliver `+7,979 AUD/win` (`+11.7%`) synergy over separate assets.
4. **Learned Concave Critic $V_\phi$ & MVS:** Residual $\operatorname{PAVA}_\downarrow$-concave critic trained on approximate hindsight-DP slopes from a discretized model shifts reservation slopes dynamically with context (`134` vs `86 AUD/MWh` at 18:00 ramp) using strictly $\mathcal{F}_{t-1}$ inputs.
5. **Trajectory Decisions, Ablations & SA1 Adaptation:** Synchronized 24h spike SoC trajectory (`17,026 AUD/MWh` NSW1 peak) + paired slopegraphs showing **`+17,055 AUD/win` (`7/7`, NSW1)** and **`+11,385 AUD/win` (`13/15`, all 15)** directly from $V_\phi$, plus **SA1-Adapted Neural-ADP (`8/8` wins, `+37,072`, `+9,801` vs adapted SDP)**.
6. **Earlier 5 MW Standalone-Battery Diagnostics & Verification ($\delta = 0.4392\,\mathrm{MWh}$):** 28-point shadow-vs-advantage scatter ($\rho=-0.098$, `t=443` `−584.50` vs `t=516` `+833.91 AUD`), `R_adapt` (`+147.2` vs `R=16`, `90.1%` via `R=15.80`), `49/63` inverse certificates, `24.7065 AUD` CVaR minimax, and `533 passed` tests including the end-to-end future-mutation causality check.

## Key Q&A Points

- **Causality fix:** Earlier prototype indexed terminal critic features at `t+H`; we fixed all 3 L-MPC paths to evaluate $\Delta_\phi(\phi_t)$ strictly on $\mathcal{F}_{t-1}$ with deterministic future clock $\tau_{t+H}$, verified via `test_end_to_end_controllers_strictly_causal_under_future_mutation` (`<= 1e-10`), and reran all 15 windows and SA1 ablations cleanly (`+79,792` NSW1 `7/7`, `+17,055` from $V_\phi$; Neural-ADP `#1` in adapted SA1 at `+37,072`, `8/8`).
- **5 MW vs. 10 MW separation:** The `0.4392 MWh` boundary belongs strictly to the earlier 5 MW standalone-battery study; the 10 MW joint PV+BESS+FCAS battery has $\delta_{\mathrm{joint}} = 0.8772\,\mathrm{MWh}$.
