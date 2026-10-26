# What the common-plan scenario controller can learn from forecasts

This methods note accompanies the exploratory V4 study. It states an exact
property of the implemented optimization model; it is not a general claim about
scenario MPC, a novel stochastic-control theorem, or a guarantee about execution.

## State, actions and information

At a five-minute decision origin t, the observed battery energy is E_t. The
learned forecaster issues S paths of H leads, with energy price p_sh, reserve price
q_sh and scaled solar z_sh. The planner chooses one common sequence
u_h=(c_h,d_h,f_h,e_h,m_h,r_h): charge, discharge, solar-curtailment fraction,
nominal post-interval energy, charge-mode binary and enabled reserve.

There is no s index on those decisions. After executing the first interval,
including observed solar and any synthetic reserve request, the next MILP starts
from the realized SOC. This creates feedback between solves, not contingent
future policies inside a solve. Nominal planning assumes zero activation;
headroom and an energy guard protect the first interval against full activation.

## Proposition: decision-relevant statistics at zero risk

For the current physical constraints and risk_weight=0, the decision-dependent
part of the expected objective and the feasible set are determined by

\[
\mu_{p,h},\quad \mu_{q,h},\quad
\kappa_h=\frac{1}{S}\sum_s p_{sh}z_{sh},\quad
z_h^- = \min_s z_{sh},\quad z_h^+=\max_s z_{sh}.
\]

The ensemble mean solar \(\mu_{z,h}\) is additionally needed to construct the
mean-only ablation. The original objective has action-independent constants
whose expectation is not necessarily determined by these five quantities; they
do not alter the optimizer. Exact equality of full reported objective values
also requires retaining the appropriate expected constant.

**Proof.** With interval length \(\Delta=1/12\) hour and wear coefficient w, the
action-dependent scenario contribution is

\[
R_s(u)=\Delta\sum_h\left[
 p_{sh}(d_h-c_h)-p_{sh}z_{sh}f_h+q_{sh}r_h-w(c_h+d_h)
\right]+v e_H+K_s.
\]

The passive-solar baseline and initial inventory enter \(K_s\), independently of
u. Here \(R_s\) is the model's incremental return relative to that scenario's
passive-solar baseline, including marked inventory. Scenario-dependent constants
matter for risk-aware tail ordering even though they disappear from a zero-risk
argmax. Taking the finite expectation yields

\[
\overline R(u)=\Delta\sum_h\left[
 \mu_{p,h}(d_h-c_h)-\kappa_h f_h+
 \mu_{q,h}r_h-w(c_h+d_h)\right]+v e_H+\overline K.
\]

Because \(0\leq f_h\leq1\), solar export is monotone in z for fixed u. Enforcing
the upper connection limit at \(z_h^+\) and the lower limit at \(z_h^-\) is
equivalent to enforcing them for every scenario. Battery energy, mode, power and
reserve-energy constraints contain no additional scenario values. This gives
the stated reduction. Binary modes do not change the expectation argument.

Two banks with equal listed statistics therefore have the same optimizer set,
even if their energy-price variance or temporal dependence differs. Numerical
solvers can return different members of that set at ties. A first-action
equality claim requires a specified tie rule; the experiment does not assume it.

## What this does and does not imply

The familiar identity
\(\kappa_h=\mu_{p,h}\mu_{z,h}+\operatorname{Cov}_S(p_h,z_h)\)
shows why replacing a joint forecast by separate means can change curtailment
decisions even in risk-neutral planning. The empirical covariance uses denominator
S because it is a finite scenario expectation, not an unbiased sample estimator.
Solar extrema affect feasibility rather than price MSE. In particular, a forecast
score improvement that does not alter these decision-relevant quantities cannot
improve this exact zero-risk optimization problem through another hidden channel.

This statement concerns one optimization origin. It does not establish equal
closed-loop outcomes for different forecast algorithms, guarantee finite-solver
tie equality or imply uncertainty has no value in stochastic control generally.
Scenario-dependent recourse, stochastic state transitions, chance constraints,
nonlinear objectives or learned activation can invalidate this reduction.

## CVaR and the role of joint paths

The risk-aware objective is

\[
\max_u\;\overline R(u)-\lambda\min_\tau\left[
\tau+\frac{1}{S(1-\alpha)}\sum_s(-R_s(u)-\tau)_+
\right].
\]

CVaR is applied to each complete horizon return, including its scenario-specific
constant, not separately to each price or to observed daily returns. These are
different notions of risk. Joint temporal dependence can change the distribution
of horizon returns even when every zero-risk statistic remains identical. Our
two-scenario unit example aligns [100,100] and [0,0], then alternates [100,0] and
[0,100]. A fixed discharge has the same mean return but a different worst-scenario
return. This is an explanation of the model, not a historical event experiment.

For one deterministic path, CVaR(-R)=-R. For every lambda>=0,
max R-lambda*CVaR(-R) has the same argmax as max R. That factorial cell is an
explicit alias. The result depends on the chosen mean-plus-CVaR objective and
does not say that a separate hard risk constraint has no effect.

## Interventions and decomposition

Repeated six-hour CVaR optimization does not automatically solve a static
full-episode CVaR objective or a nested conditional risk objective. Those require
an explicitly stated risk/information formulation. See Muni et al. (2026),
[primary text](https://arxiv.org/html/2602.03778v2). We evaluate realized daily
outcomes separately and claim no dynamic-risk optimality or time-consistency
guarantee for the implemented receding-horizon policy.

M uses product-of-means curtailment costs and mean-solar connection bounds.
The cross-moment intervention changes only the curtailment coefficient to kappa.
The envelope intervention changes only the connection bounds to the original
scenario extrema. S combines both and equals the zero-risk original model.
B is the preserved original model with lambda=.25 and alpha=.75.

For realized block values V, the exact descriptive identity is

\[
V_B-V_A=(V_M-V_A)+(V_{M+K}-V_M)+(V_{M+E}-V_M)
+(V_S-V_{M+K}-V_{M+E}+V_M)+(V_B-V_S).
\]

These terms are forecast replacement, cross-moment coefficient, solar envelope,
their interaction, and the risk-objective change. The algebra telescopes, but
the financial terms come from separate closed-loop trajectories, not from one
fixed dispatch. It is a controller intervention decomposition conditional on
these data, not a population causal mediation analysis. It also does not turn
in-sample scenario objective gains into out-of-sample revenue guarantees.

## Learning direction suggested by the model

A useful next candidate is to predict decision-relevant moments rather than
optimize an undifferentiated sequence-error score. Learn energy/reserve means and
the cross-moment, while keeping an explicitly calibrated solar envelope as
context. A cost-learning surrogate can then condition on a fixed feasible set
per training instance. This is a proposed representation study, not an implemented
improved controller, and learning unconstrained cross-moments may sacrifice the
interpretability of a physically realizable joint distribution.

The next comparison should retain ordinary ridge, calibrated scenarios and
initialization, with equal oracle-call budgets and training-only standardization.
It must distinguish a better cost representation from stronger recourse, a changed
risk objective or a changed feasibility envelope. Independent evaluation dates
must be chosen before seeing outcomes. No universal novelty claim is made for
moment prediction or decision-focused learning.

## References

- Elmachtoub and Grigas, [Smart “Predict, then Optimize”](https://arxiv.org/abs/1710.08005).
- Rockafellar and Uryasev, [Optimization of Conditional Value-at-Risk](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf).
- Kumar et al., [A Stochastic MPC Framework for Stationary Battery Systems](https://optimization-online.org/wp-content/uploads/2017/05/6044.pdf).
- [Targeted V4 review and implementation scope](../research/v4_mechanism_review.md).
