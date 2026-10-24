# Literature review and implementation decisions

Reviewed 2026-10-24. This is a targeted starting review, not a systematic review.
The two supplied papers were downloaded from arXiv and read as PDF text, including
formulation and experimental sections. Newer entries below are screened leads;
abstract-level evidence is explicitly identified.

## Li et al. (2024): temporal-aware storage bidding

[Paper and PDF](https://arxiv.org/abs/2402.19110), §§III–V, Table I.

The authors combine transformer temporal features with SAC. The state contains
previous SoC, the previous seven-market price vector, and temporal features.
Actions select operating mode, energy volume, and fast/slow/delayed reserve
quantities. Rewards include arbitrage shaping and degradation; they are not simply
unmodified settlement cash. Physical bounds also use action clipping.

Experiments use 2016 prices in five NEM regions: January–October training,
November–December evaluation. The battery has 10 MWh nominal storage, 2 MW power,
1 MW maximum ancillary power, 5–95% SoC, and 95% efficiencies. Comparators include
LSTM/transformer forecast plus deterministic MPC/MILP, MLP DRL, and hindsight
optimization. Forecast look-ahead is 48 five-minute intervals.

**Adopt:** chronological testing, strong forecast-plus-optimization comparisons,
explicit reserve headroom. **Do not assume:** its reward equals our economic metric,
its old settlement regime matches recent NEM rules, or attention weights establish
causal explanation. Our implementation is an adaptation, not a reproduction.

## Li et al. (2024): solar-storage coordination

[Paper and PDF](https://arxiv.org/abs/2401.15853), §III and §IV.

The paper uses separate solar and battery MDPs with attention/convolution features
and DDPG. Solar observations include lagged price, output, deviation and time;
battery observations add energy and recent curtailment statistics. Decisions
include solar offers, battery energy bids, planned absorption of curtailed solar,
and charge/discharge mode. Battery rewards combine arbitrage, curtailment incentives
and degradation.

Experiments use five-minute Rugby Run solar data and Queensland prices from 2020,
with eleven months for training and December for testing. Comparators include
GRU forecast plus deterministic MPC/MILP, stochastic MPC with 120 scenarios, and
MLP-DDPG.

**Adopt:** shared solar-storage constraints and separate solar/battery value
attribution. **Important mismatch:** measured SCADA alone does not reveal otherwise
available curtailed generation. Our profile-replay experiment cannot reproduce its
curtailment-recovery claim. Neither supplied paper alone is our combined modern
solar-plus-reserve implementation.

## Newer research screened

1. [LLM-coordination in auto-bidding of frequency regulation: Cross-attention
   distributional reinforcement agentic learning (Applied Energy, 2025)](https://doi.org/10.1016/j.apenergy.2025.126702).
   Publisher abstract describes Australian energy/FCAS bidding with distributional
   SAC and uncertainty modeling. **Abstract screened only; no reproduction or code
   audit.** Useful evidence that uncertainty-aware joint bidding is an active area;
   adding an LLM orchestration layer is outside this course pilot.
2. [Multi-market value-stacking: Battery control for combined imbalance
   participation and non-uniform FCR bidding (ACM, 2026)](https://doi.org/10.1145/3765611.3815430).
   Abstract describes Monte Carlo reserve allocation followed by RL energy control,
   with cycle budgets and time-varying obligations. **Abstract screened only.**
   European market mechanisms cannot be transferred directly to NEM FCAS.

## Course reading

- [Receding-Horizon Control](https://pierrelucbacon.com/rlbook/receding-horizon-control/):
  solve a finite plan, execute its first action, observe, replan. This is our loop.
- [MPC Variants and Reliable Operation](https://pierrelucbacon.com/rlbook/mpc-variants-reliability/):
  economic objectives, uncertainty, discrete modes, and solver reliability inform
  our constraints and explicit solver failure handling. This pilot fails loudly
  on an unsolved MILP; a deployed controller would need a timed feasible fallback.

## Selected learning contribution

First test **direct learned joint forecasts plus the same constrained MILP** against
persistence and previous-day forecasts. This isolates the forecasting contribution.
Ridge regression is deliberately simple and CPU-only. It is learned control through
a model, not a trained RL policy. The project still needs a course-scope decision
on whether direct RL or decision-focused learning is required for the final report.

Risk-aware scenario MPC and a compact SAC policy are next-phase experiments, not
completed methods. A scenario method must enforce a common first action and
non-anticipative recourse; solving independently with future information is invalid.

## Market primary sources

- [AEMO dispatch archive](https://www.nemweb.com.au/Reports/ARCHIVE/DispatchIS_Reports/)
- [AEMO solar telemetry archive](https://www.nemweb.com.au/Reports/ARCHIVE/Dispatch_SCADA/)
- [AEMO 2025 NSW appendix identifying NYNGAN1](https://aemo.com.au/-/media/files/electricity/nem/planning_and_forecasting/enhanced-locational-information/2025/2025-eli-report-appendix-a3-new-south-wales.pdf)
- [AEMO FCAS model in NEMDE (2024)](https://www.aemo.com.au/-/media/files/electricity/nem/security_and_reliability/dispatch/policy_and_process/fcas-model-in-nemde.pdf)
- [AEMO very fast FCAS transition](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/system-operations/ancillary-services/very-fast-fcas-market-transition)
- [AEMO September 2026 BESS/solar FCAS registration guide consultation outcome](https://www.aemo.com.au/consultations/current-and-closed-consultations/fcas-registration-guides-bess-wind-farms-and-solar-farms-consultation)

The modern market has eight contingency services. We model only Raise 6-second.
Actual FCAS registration, trapeziums, activation and dispatch clearing are not
validated by this pilot's simplified capacity model. Current registration guides
must be reviewed before claiming market compliance.
