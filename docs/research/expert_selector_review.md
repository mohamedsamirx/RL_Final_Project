# Research behind the state-aware selector

## Material Passport

2026-10-27. Primary-source method review for the first expert-selector development experiment. It motivates a finite-horizon batch RL implementation; it does not establish novelty, convergence or publication readiness. The research agent reviewed the full battery-FQI, options-switching and 2026 RL/MPC texts; the main agent inspected the FQI formulation, checked the primary records and accessed the battery text through Agent Reach's Jina route after a publisher rate limit.

## Close precedents

**Ernst, Geurts and Wehenkel (2005), [Tree-Based Batch Mode Reinforcement Learning](https://jmlr.org/papers/volume6/ernst05a/ernst05a.pdf).** Sections 2–3 describe successive regression on one-step transitions, starting at zero and updating targets with a greedy next-state value. The iteration count extends the represented horizon. The work distinguishes guarantees for certain approximation architectures from the empirical behavior of extremely randomized trees. Our 24 undiscounted, finite-lookahead backups do not inherit its discounted infinite-horizon convergence results. A multi-output tree regressor with four expert heads is an implementation choice, not a new fitted-Q algorithm.

**Mbuwir et al. (2017), [Battery Energy Management in a Microgrid Using Batch Reinforcement Learning](https://www.mdpi.com/1996-1073/10/11/1846), Energies 10(11), 1846.** The full text applies batch FQI to a residential battery with time, SOC and exogenous/forecast information, using discrete battery operating actions and simulation benchmarks. This is close prior art for battery fitted-Q control and forecast-conditioned state design. Our actions instead invoke constrained energy/reserve MPC experts and our training transitions use a specified two-outcome reserve request model. The paper's forecasts, residential objectives and reported performance are not reproduced here.

**Sutton, Singh, Precup and Ravindran (1998), [Improved Switching among Temporally Abstract Actions](https://papers.nips.cc/paper_files/paper/1998/file/9597353e41e6957b5e7aa79214fcb256-Paper.pdf).** The full paper formalizes selecting and interrupting existing controllers through options and semi-Markov decisions. Controller switching is established prior art. Our expert selection is reconsidered every five minutes, so it is a one-step meta-action, not a claim to implement multi-step option learning. Improvement results that rely on correct value information cannot be transferred to our approximate learned selector.

**van Laatum et al. (2026), [Improving greenhouse fruit-production control by integrating reinforcement learning into short-horizon model predictive control](https://arxiv.org/abs/2607.07365), July preprint.** The reviewed method combines an RL rollout with a short-horizon MPC using terminal information and selects the first input of the better predicted trajectory. It is a recent precedent for RL/MPC candidate selection under feedback, in a different application. Our tree-based score learner over four existing battery controllers is not a reproduction, and the greenhouse simulation results do not validate energy-market performance.

**Kumar et al. (2020), [Conservative Q-Learning for Offline Reinforcement Learning](https://proceedings.neurips.cc/paper/2020/file/0d2b2061826a5df3221116a5085a6052-Paper.pdf).** The paper motivates conservative value learning under offline distribution shift and optimistic out-of-distribution action values. Here all four expert actions are generated at each sampled SOC, so missing behavior-action coverage is reduced. State/date extrapolation and bootstrapped value error remain. The known simulator, coarse SOC grid and compressed observations do not satisfy every logged-data theoretical assumption; we neither implement CQL nor borrow its lower-bound guarantee.

## Design consequences

1. A one-step payoff regressor is a myopic selector. FQI adds a learned continuation through next SOC and next causal context. The identical first-update learner is therefore a necessary comparator.
2. To test the contribution of inventory information, remove the SOC feature while retaining the same data, architecture, random seeds and feasible expert library. The no-SOC expert still receives actual SOC for physical execution.
3. Reserve activation has two next states. Compute the probability-weighted sum of each branch's reward plus its own greedy continuation, rather than applying a nonlinear Q function to average SOC.
4. The economic reward includes an action-independent passive-solar subtraction and a linear inventory potential difference. With gamma one, finite reward sums telescope to the same marked incremental value; a discount or terminal convention change would need a new derivation.
5. July is already observed development data. A positive result there is a development signal only. Lock a conditional fresh period before fitting, and acquire it only if the fixed development criterion passes.

## Evidence boundaries

This is counterfactual **model-based batch learning** from a known simulator with real exogenous market observations, not an agent trained by actual market interaction. Feasibility comes from the original constrained expert library and executor; it is not a learned safety certificate. The market observation is compressed and not proven Markov, trees extrapolate between sampled states, and the finite-lookahead meta-policy need not optimize the full scoring week. No algorithmic priority, guaranteed gain or novel options theorem is claimed.

The application-specific research angle is whether sequential state information improves decisions among matched energy/reserve controls after strong simpler baselines, and which failure modes survive independent dates. That is a testable question; a favorable answer is not assumed.

## Post-outcome follow-up lead

[Wang et al. (2016), Dueling Network Architectures for Deep Reinforcement Learning](https://proceedings.mlr.press/v48/wangf16.html) explicitly separates state value from action advantages and motivates that representation for similar-valued actions. The primary abstract/record was inspected for this follow-up lead; its architecture is not implemented in this experiment. A descriptive diagnostic of saved tree predictions finds common state variation much larger than the expert differences. That does not identify the cause of this prototype's errors. It motivates a separately designed advantage-focused comparison, with this established prior art acknowledged.
