# Research first: uncertainty-aware solar–battery control

Reviewed 2026-10-24. Targeted primary-source review for the next experiment, not a
systematic review. External papers motivate a testable design; their results are
not assumed to transfer to this asset or NEM market model.

## 1. Scenario MPC can help, but it need not

[Kumar et al., A Stochastic MPC Framework for Stationary Battery Systems
(2017 preprint)](https://optimization-online.org/wp-content/uploads/2017/05/6044.pdf).
Read the full PDF, especially the formulation and limited-data scenario generation.
The authors combine energy, regulation and demand-charge decisions in a two-stage
receding-horizon problem with common immediate commitments and scenario-dependent
later decisions. Their scenario generator uses covariance shrinkage for limited
historical data. This supports preserving joint temporal dependencies and checking
scenario quality. Their PJM/load/regulation setting differs from ours. We do not
import its revenue claims, data, or assumption that later scenario-specific
recourse adequately represents our information pattern.

[van der Heijden et al., Closed-loop simulation testing of a probabilistic DR
framework for DAM participation applied to BESS (2023)](https://palensky.org/pdf/Heijden2023.pdf).
Read the full PDF, including formulation and conclusions. They compare probabilistic
price scenarios, expected-cost and CVaR control with point/perfect forecasts. Their
experiment does not show a profit improvement over the point forecast. Scenario
count/reduction and the forecast's price-curve shape matter; increased risk aversion
can sacrifice profit. This is directly relevant negative evidence: our hypothesis
must allow uncertainty modeling to fail, or to improve downside behavior while
reducing average value.

## 2. Dependence matters, not just marginal intervals

[Grothe, Kächele and Krüger, From point forecasts to multivariate probabilistic
forecasts: The Schaake shuffle for day-ahead electricity price forecasting
(arXiv 2022; Energy Economics 2023)](https://arxiv.org/abs/2204.10154).
Abstract and bibliographic metadata screened. The paper motivates dependence-aware
multivariate price forecasts rather than independent hourly quantiles. Our simple
adaptation samples an entire held-out error trajectory jointly across lead times
and price/solar signals. It is **not** an implementation of their copula method.
A seven-day calibration library cannot establish stable tail probabilities.

[O'Connor et al., Conformal Prediction for Electricity Price Forecasting in the
Day-Ahead and Real-Time Balancing Market (2025)](https://arxiv.org/abs/2502.04935).
Abstract screened only. The work studies time-series-adapted conformal intervals
and a simulated battery trading application. It motivates evaluating coverage and
width as well as economic value. Our bootstrap is not conformal prediction, and
we claim no finite-sample coverage theorem or exchangeability of market errors.

## 3. Newer work emphasizes what happens when uncertainty is realized

[Pinter et al., Stochastic Model Predictive Control based on Mixed Random Variables
for Economic Energy Management (2026 preprint)](https://arxiv.org/html/2603.29586).
Read the model/operational-response sections and experimental description. It
optimizes battery power intervals and an explicit realized-response policy for
residential net-load uncertainty. It distinguishes fixed-battery and fixed-grid
responses and enforces physical limits on realizations rather than only expected
energy. This supports documenting our actual actuator and projection policy.
Our common charge/discharge plus curtailment-fraction design is simpler and is not
a reproduction of that interval-based method. Residential tariffs, hourly resolution
and net load differ from five-minute NEM price-taking control.

[Ghosh et al., Adaptive Relaxation based Non-Conservative Chance Constrained
Stochastic MPC (2025 version)](https://arxiv.org/abs/2406.01973).
Abstract and publication/version metadata screened. Their discussion of overly
conservative stochastic constraints reinforces a failure mode to measure. We retain
hard battery bounds and do not adopt their chance-constraint relaxation or claim
their violation-frequency result.

## 4. Information timing and selected approximation

A multistage policy can depend only on uncertainty already observed. See the
primary mathematical discussion in [Dupačová, Consigli and Wallace, Scenarios for
multistage stochastic programs](https://www.karlin.mff.cuni.cz/~kopa/papers/vanc-ed.pdf)
(search excerpt screened; full PDF fetch was unavailable). Independently optimizing
all future actions for each realized path would grant information unavailable to
the real controller. Merely averaging such pathwise profits is not our method.

We choose a deliberately conservative **open-loop scenario plan**: charge,
discharge and curtailment fraction at every lead time are shared across paths.
This is sufficient for non-anticipation. Only the first action is executed; the
next five-minute solve provides feedback. It is not a full scenario tree or a
claim to optimal multistage recourse. Conservativeness may hurt value, especially
because uncertain solar paths must all respect the connection limit with the same
planned fraction. That effect is part of the experiment and must not be confused
with evidence that all stochastic control is ineffective.

## 5. Hypotheses, ablations and evidence boundary

- H1: jointly bootstrapped paths change value beyond a residual-mean adjustment.
- H2: a validation-selected CVaR penalty improves held-out downside incremental
  battery value at an acceptable cost in mean value. It may select zero penalty.
- H3: validation tuning strengthens the simple rule and narrows an earlier apparent
  learning advantage.

Compare original rule, sign-aware fixed rule, validation-tuned sign-aware rule,
point MPC, bootstrap-mean MPC, risk-neutral scenario MPC, risk-selected scenario
MPC, and hindsight. Hold physics, six-hour horizon, terminal valuation, forecasting
fit, actuator interpretation and evaluation dates fixed within this new study.
Risk uses incremental battery value over passive solar so exogenous solar revenue
cannot conceal battery losses.

The implementation is an original small adaptation. No external code or model
weights were copied. The primary experiment continues to exclude reserve income;
reserve enablement, activation and registration remain separate unfinished work.
