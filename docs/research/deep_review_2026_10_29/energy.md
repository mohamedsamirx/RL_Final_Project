# Energy-market primary-source review

Seven full texts were examined in the specified formulation, methods and evaluation sections; one additional source was only partially accessible. Re-reads and new examinations are distinguished in the source ledger. No paper implementation was reproduced.

## Temporal-Aware Deep Reinforcement Learning for Energy Storage Bidding in Energy and Contingency Reserve Markets (2024)

[Primary source](https://arxiv.org/html/2402.19110). Re-read: prior full-text review in literature_review.md and fcas_review.md.

Examined: III system model and activation; IV MDP/SAC and reward; V settings, benchmarks, revenue and interpretation; VI.

The original energy/contingency-reserve study remains a relevant price-taking RL comparator. Its chronological multi-region split is stronger than replaying a repeatedly optimized episode, but the reserve/activation and reward assumptions still need matching. It motivates joint market control; it does not establish that our selector improves on a strong forecast-driven MPC.

## Attentive Convolutional Deep Reinforcement Learning for Optimizing Solar-Storage Systems in Real-Time Electricity Markets (2024)

[Primary source](https://arxiv.org/html/2401.15853). Re-read: prior full-text review in literature_review.md.

Examined: II solar availability, settlement, curtailment and battery constraints; III two MDPs and AC-DDPG; IV setup and all comparisons; V.

The solar-storage paper directly motivates coordinating solar and battery control. Its treatment of recoverable curtailed solar requires available generation, whereas our SCADA records dispatched output. Preserve this measurement boundary: we cannot infer curtailment recovery or emissions reductions from our current replay.

## On the participation of energy storage systems in reserve markets using Decision Focused Learning (2025)

[Primary source](https://orbi.umons.ac.be/bitstream/20.500.12907/52795/1/1-s2.0-S2352467725000591-main.pdf). Expanded re-read: prior full PDF examined in fcas_review.md.

Examined: 1 PTO and real-time correction; 2 DFL/KKT/loss; 3 datasets, hyperparameters, benchmarking and sensitivity; 4 conclusion.

This study differentiates through reserve operation and real-time correction, connecting activation forecasts to economic loss. Belgian aFRR differs from our contingency-reserve model, and random held-out days within a year address a different generalization question from chronological regime changes. Revisit activation-aware learning only after the present control objective is aligned.

## Multi-market value-stacking: Battery control for combined imbalance participation and non-uniform FCR bidding (2026)

[Primary source](https://arxiv.org/html/2605.23964). Full-text upgrade: prior abstract screening in literature_review.md and fcas_review.md.

Examined: 2 physical/FCR/settlement model; 3 ex-post Monte Carlo bids, terminal adjustment, DDQN masking/override; 4 data/split/results; 5 limitations.

The two-stage design combines reserve commitments with residual-flexibility RL control. Reserve bids are selected after observing realized frequency and prices, providing an upper-bound benchmark rather than a causal bidding result. This makes information timing a central comparison axis and rules out using its headline gain as a deployable revenue target for our system.

## Coordinated Trading Strategies for Battery Storage in Reserve and Spot Markets (2025)

[Primary source](https://arxiv.org/html/2406.08390). New in this review; version v4 dated 2025-02-20, original preprint 2024.

Examined: 3 Markov price scenarios, monotone bid clearing, SDDP and constraints; 4 implementation; 5 in-sample evaluation/modified prices; 6 limitations; 7.

SDDP coordinates sequential spot and reserve markets. The original case finds little coordination benefit; gains appear under modified reserve prices. Evaluation uses simulated in-sample paths, and four-hour resolution limits cycling opportunities. The important transferable hypothesis is that coordination value depends on market economics and temporal resolution; added control complexity need not improve returns.

## Enhancing Battery Storage Energy Arbitrage With Deep Reinforcement Learning and Time-Series Forecasting (2024)

[Primary source](https://arxiv.org/html/2410.20005). New in this review.

Examined: 2 battery/MDP/reward; 3 DQN/PPO and forecasting; 4 chronology; 5 five-run results, forecast ablations and oracle limitation; 6.

Combining several forecast horizons with DQN improves the reported arbitrage training outcome. The reported year is the RL optimization episode, rather than an independent frozen-agent evaluation year. This is useful evidence that imperfect forecasts can be valuable, but supports testing a mechanism rather than borrowing its gain as an out-of-sample benchmark.

## Sizing of Battery Considering Renewable Energy Bidding Strategy with Reinforcement Learning (2026)

[Primary source](https://arxiv.org/html/2602.19428). New in this review.

Examined: II bidding/imbalance/degradation; III DRQN/design-gradient algorithm; IV weekly and annual experiments/failures; V.

Joint sizing and recurrent policy training connects to design/control co-optimization in robotics. Reported averages exclude unsuccessful runs, and no independent market test is identified in the examined sections. Retain every failure in our ledger and distinguish improvement during optimization from a frozen-policy result.

## The scheduling role of future pricing information in electricity markets with rising deployments of energy storage: An Australian National Electricity Market case study (2025)

[Primary source](https://doi.org/10.1016/j.eneco.2025.108191). Partial-text upgrade from previous abstract-only entry in spike_forensics_review.md.

Examined: Publisher-indexed excerpts: introduction, 2.2.1.3, 3.2.1.5, discussion and Appendix B; full page blocked.

Publisher access was blocked. Indexed excerpts suggest separating the value of future prices from dispatch assumptions. This is contextual screening only; no full-text result or quantitative comparison is used.
