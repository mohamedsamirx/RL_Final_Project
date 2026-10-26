# Research before the SPO+ intervention

## Material Passport

Prepared 25 October 2026, America/Toronto. Targeted primary-source review, not a
systematic review or an exhaustive novelty assessment. Agent Reach's Jina route
was used for paper metadata and native browsing for primary full text. Private
data and unpublished manuscript content were not uploaded to external models.
Agent reading is not a human-read or authorship endorsement.

## What relevant papers already do

**Wang and Hasuike (2026), Decision-Induced Ranking Explains Prediction Inflation
and Excessive Turnover in SPO-Based Portfolio Optimization.** The July v4 text
studies inflated signals and unstable reallocations in portfolios; Section 3.3
compares clipping/min–max rescaling before optimization and partial portfolio
adjustment. This makes “SPO predictions inflate, so clip them” an existing idea,
not our novelty. Its problem, risk/transaction costs and intervention differ from
our physical battery/control setting; it does not establish that a straight-through
clipping derivative helps our closed-loop objective.
[Primary v4 full text](https://arxiv.org/html/2605.01176v4).

**Schutte et al. (2026), Scalable Decision-Focused Learning through Cost-Sensitive
Regression.** The paper combines instance costs, asymmetric penalties and
scale-invariant parameter normalization. Section 3.3 relies on positive scaling
of the complete linear cost vector preserving its argmin. That is distinct from
training-coordinate preconditioning. We should not insert independently
standardized energy and reserve prices into a physical MILP and call that an
equivalent objective. This paper is an alternative loss direction to compare
later, not an implemented method or a validation of our experiment.
[Primary full text](https://arxiv.org/html/2605.18005v1).

**Bengio, Léonard and Courville (2013), Estimating or Propagating Gradients Through
Stochastic Neurons for Conditional Computation.** Straight-through estimation
heuristically copies an upstream direction through a hard operation. We adapt
that established heuristic to the clipping derivative, while retaining the exact
same forward outputs. This does not turn the resulting direction into an exact
subgradient or transfer a general consistency/convergence theorem.
[Primary PDF](https://arxiv.org/pdf/1308.3432).

**Gupta and Huang (NeurIPS 2024), Decision-Focused Learning with Directional
Gradients.** This work develops perturbation-gradient losses from directional
derivatives of a plug-in objective, with theoretical and empirical comparisons.
It is a relevant alternative if surrogate mismatch remains after optimization
controls. It is not the straight-through rule used here. Adding that loss now
would change another major component and obscure the present mechanism test.
[Primary proceedings PDF](https://papers.neurips.cc/paper_files/paper/2024/file/907a9fb75a408f6c3a2ae1bf84c39e44-Paper-Conference.pdf).

## The distinction that changes our implementation

Three operations are often conflated:

1. Normalize a complete objective cost vector by one positive scalar.
2. Change energy/reserve price scales inside a physical objective while keeping
   wear and terminal energy value unchanged.
3. Change predictor parameter coordinates, apply the chain rule, and still issue
   costs to the optimizer in their original physical units.

Only the first is the usual objective-scaling invariance. The second changes
tradeoffs. The third preserves the optimization model but changes an adaptive
optimizer's physical-unit update geometry. This study uses the third operation.

For a one-interval discharge d, no solar or reserve, the inventory-adjusted
benefit relative to idle is

    (p - wear - terminal/eta_discharge) * d * (1/12).

With p=70, wear=1, terminal=80 and eta=.95, discharging is unfavorable. Doubling
only p makes it favorable. Doubling p, wear and terminal together preserves the
original ranking. A three-solve limiting-case test checks this against the actual
MILP. This elementary identity is a diagnostic example, not a new theorem.

## Why this experiment precedes a smooth head

A sigmoid/softplus bounded head generally changes the function class, initial
forecasts, derivative scales and saturation behavior at once. At an exact bound,
a finite smooth latent representation may not even exist. Choosing a new
initialization to make it work introduces another intervention.

The present exact-mask/straight-through comparison keeps the physical linear
coefficients, initial forecast values and forward clipping identical. It targets
whether suppressing already nonzero oracle directions contributes to the observed
optimization behavior. It is a cleaner first diagnostic; it is not a claim that
STE is a theoretically superior training algorithm. Both rules can still produce
saturated predictions, and the underlying oracle direction can itself be zero.

The physical/normalized-coordinate factor tests channel-relative updates under
Adam. Gradients and the anchor are derived in physical space, clipped by the same
physical norm, then converted through the chain rule. We log actual physical
updates rather than assume a smaller gradient implies a smaller Adam step.
The .001/.01 rate grid is fixed before outcomes; no hidden tuning by test value.

There is an exact explanatory equivalence in real arithmetic. With positive
channel scale s, the coordinate gradient is s*g, its Adam moments are s*m and
s²*v, and the physical step is

    -learning_rate * s * m_hat / (sqrt(v_hat) + epsilon/s).

Thus this intervention is physical-coordinate Adam with output-wise rates
learning_rate*s and output-wise epsilon/s, provided the same physical gradient
and clipping/anchor are used. A multi-step numerical test checks the equivalence.
The new name “training-scaled” describes a coordinate choice, not a distinct
learning principle. Any benefit may be credited to preconditioning, while the
mask factor still tests a genuinely different backward estimator.

A zero direct clipped-cost derivative also does not imply a zero parameter step:
the physical anchor, past Adam moments and shared features can move that output.
Our interpretation refers to suppressed instantaneous oracle directions, not
permanently frozen parameters or an inevitable explanation of validation failure.

## Ideas worth pursuing after the evidence

- If masking is harmful under matched updates, test a smoothly bounded residual
  head with initialization/calibration effects controlled separately.
- If scaling just shifts the useful learning-rate range, describe it as
  preconditioning rather than a new decision-learning contribution.
- If training loss improves but validation value does not, compare an alternative
  surrogate or decision-relevant moment targets before increasing model size.
- If any candidate wins reused validation, lock independent dates and regions
  before evaluating it. A validation winner is not independent confirmation.

The contribution being tested is an auditable, matched intervention on a concrete
negative result. Existing clipping, normalization and straight-through ideas are
credited; novelty and broad usefulness remain open questions.

## Beyond optimizer conditioning: a more substantive method question

**Kortmann, Sanders and Ulbig (July 2026), Data-Driven Sequential Market
Optimization for Front-of-the-Meter Battery Energy Storage Systems.** The paper
models sequential European market stages and derives bids from residual-capacity
opportunity costs. Its market timings and representative-day validation differ
from our NSW controller. It establishes that opportunity-cost bidding is existing
work, while giving a useful stronger-model direction. Read Sections III-A/B and
the limits of the validation scope.
[Primary full text](https://arxiv.org/html/2607.24075v1).

**Sang et al. (2023), Electricity Price Prediction for Energy Storage System
Arbitrage: A Decision-focused Approach.** The abstract describes an ESS-specific
hybrid prediction/decision loss and stochastic-gradient training. This is another
reason not to claim that combining price error with a decision objective for
storage is new. This reading is metadata/abstract-level; no full implementation
or empirical replication is claimed.
[Primary record](https://arxiv.org/abs/2305.00362).

Our existing activation accounting suggests a sharper hypothesis. For a fixed
base action, activation fraction a, interval length dt and locally linear future
stored-energy value v, the incremental reserve contribution per MW is

    dt * [q + a * (p - wear - v / eta_discharge)].

This extends the saved illustrative activation ledger, not a new general theorem.
With uncertain activation, the relevant term is the expectation of the product;
separate marginal means need not suffice. A nonnegative market reserve-price
forecast q cannot naturally represent a negative net value once delivery consumes
valuable stored energy. Forcing a price head to encode both quantities can obscure
what it is learning, even after its optimizer is better conditioned.

A useful next candidate therefore separates the market-price forecast from an
inventory-dependent reserve opportunity-cost correction or learned terminal
value. Compare this with the common fixed training-median mark under the same
forecast and activation assumptions. The value approximation and its shape
constraints must be declared and tested; binary modes and negative prices do not
justify assuming a universal simple value shape. No activation frequency can be
learned from our constructed stress schedule and called a real contingency rate.

The existing planner already accounts for power/energy headroom and the resulting
trading opportunity costs. The proposed correction targets delivered-energy
valuation missing from its zero-activation nominal dynamics; it is not a claim
that all opportunity costs are absent. The formula holds a base action fixed and
does not include induced curtailment, rescheduling or nonlinear future value.
Negative latent decision-cost coefficients can be meaningful control preferences;
they should not automatically be interpreted as negative calibrated market-price
beliefs. Keeping these meanings separate is part of the proposed comparison.

This direction is proposed, not implemented or validated here. Its possible
contribution would be a narrowly controlled valuation/information result with
correct delivered-energy accounting and independent evaluation, not the generic
idea of learning a value function or opportunity-cost bids. The current optimizer
intervention must be completed and reported before attributing failure to that
larger model mismatch.
