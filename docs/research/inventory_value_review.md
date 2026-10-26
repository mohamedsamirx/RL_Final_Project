# Inventory-dependent reserve value: primary-source review

## Material Passport

Research methods review, prepared 26 October 2026. This is a targeted reading for
the locked experiment, not an exhaustive novelty search or a human-read claim.
Agent Reach's Jina Reader route and primary arXiv texts were used; no private
project data were sent to external models. The experimental protocol and dates
were fixed before acquiring their signals. Poster/course and customer work are
explicitly outside this milestone.

## Relevant prior work and the distinction we test

**Zheng, Liu, Xu and Shi, Energy Storage Price Arbitrage via Opportunity Value
Function Prediction (2022).** Sections II-B/III construct historical opportunity
values with dynamic programming, predict marginal values over SOC from historical
price features, and use them in a model-based controller. This is the closest
learning template, so “learn a value curve instead of prices” is established.
Our adaptation uses fixed ridge features and six-hour energy/solar MILP labels,
then changes only the reserve filter beyond a common energy MPC. We do not
replicate its neural architecture, analytic DP or reported performance.
[Primary text](https://arxiv.org/html/2211.07797v2).

**Zheng, Qin, Wu, Murtaugh and Xu, Energy Storage State-of-Charge Market Model
(2022/2023).** The paper constructs segmented SOC bids and studies their clearing
and opportunity-cost representation. Sections IV/V distinguish the bidder from
the market-clearing mechanism. Our experiment assumes accepted reserve and does
not implement those bid segments or a system-operator clearing model. Its price-
taker/pricing results therefore cannot be imported as expected gains here.
[Primary text](https://arxiv.org/html/2207.07221v3).

**Chen, Li and Tong, Multi-Interval Energy-Reserve Co-Optimization with
SoC-Dependent Bids from Battery Storage (2024 preprint; TPWRS 2025 issue).** The
paper treats uncertain ex-post regulation costs and robust co-optimization with
SOC-dependent bids. Its equal decremental-cost ratio condition supports a
convex reformulation under specific assumptions. We do not impose that condition
or claim its guarantees for arbitrary learned curves. Our filter holds a first
energy command fixed and assumes a synthetic activation law; it is a different,
smaller decision problem. [Primary text](https://arxiv.org/html/2401.15525v2).

**Qi, Zheng and Xu, Chance-Constrained Energy Storage Pricing for Social Welfare
Maximization (2024 preprint; published 2025).** Its chance-constrained pricing
framework relates storage opportunity costs to future energy/reserve prices in
a system-welfare setting. The verified abstract is useful context; no full proof
or empirical reproduction is claimed. Its economic objective and uncertainty
assumptions differ from our merchant simulator. We do not transfer its convexity
or pricing statements into this filter.
[Primary record](https://arxiv.org/abs/2407.07068).

## What is implemented

The comparison uses a common ridge energy/reserve/solar forecaster and energy-only
MPC, then chooses reserve with expected current cash and a predicted continuation
value change. Conditional on a fixed first energy action, a full call removes
r*dt/eta stored MWh. A Bernoulli engineering model gives the exact value-filter
term pi*[V(E_nominal-r*dt/eta)-V(E_nominal)]. Extra peak-headroom curtailment,
capacity cash, activation cash and wear are all included. The resulting scalar
piecewise-linear problem is solved by checking its breakpoints.

The fixed-mark control tests the known accounting correction without learned
shape/context. The mean curve tests inventory shape without a contextual
predictor. Contextual linear and contextual curve controls test whether price/
solar history improves value prediction, and whether the nonlinear SOC shape
adds anything beyond a contextual scalar. An unchanged joint nominal MPC is a
separate baseline because an energy-first filter has a different policy class.

The nine-method design is intentionally more informative than comparing a learned
curve only against a zero-activation joint controller. Every method and every
predeclared activation path is retained, including the no-call placebo condition.
No test winner is used to tune alpha, SOC grid, activation rate or teaching horizon.

## Mathematical details that matter

The original solver subtracts initial inventory valued at the terminal mark.
Learning its reported return directly would predict V(E)-vE rather than V(E).
We add vE back, then subtract the value at 10 MWh so only inventory differences
are fitted. A separate certificate identity checks each target as minus the
solver's primal objective plus a decision-independent solar constant.

The value teachers start at t+1 and use only future observations still inside
the first 14 local training days. At inference, all features are available before
the current decision. No hindsight prices or future activation requests enter
the filter. Perfect-information teachers are supervised labels; they are not
an online foresight oracle or the true activation-aware infinite-horizon value.

Forecast horizons stay at 72 leads through the last scoring interval. Forecasts
past the scoring boundary are generated from past features, not actual future
labels. Realized financial accounting uses the same fixed terminal mark for every
method; predicted learned values are never added to reported revenue. This mark
is still an approximation to end-of-window economic value, not a validated
liquidation/continuation price.

We do not impose monotonicity or concavity on the fitted curves. Those properties
depend on the physical model and assumptions; binary modes, solar curtailment and
negative prices preclude importing a generic shape guarantee without proof.
This initial ridge family also has only 51 coarse teacher origins per block;
that data limit must temper any conclusion about value learning generally.

There is a useful linear-model equivalence: fitting adjacent marginal-value
targets with the same multi-output ridge operator, features and alpha gives the
same predictions as differencing fitted value curves. A numerical test checks
this. Merely renaming the targets “marginal value” would not improve this learner;
an actual change would require different weights, constraints, features or class.

## What would count as scientific progress

Positive held-out contextual-curve minus mean-curve results would support useful
conditioning in this model; contextual curve minus contextual linear would
support the additional inventory shape. The two effects and interaction are
separated. Better value-target MSE alone does not establish better reserve
decisions. Comparison with fixed mark identifies whether learning helps beyond
a simple delivery-energy charge, rather than attributing all activation modeling
benefit to learning.

Negative results are equally diagnostic. They could reflect sparse teaching data,
the ridge class, low reserve exposure, energy-first restrictions or a mismatch
between energy-only continuation labels and future reserve opportunities. None
would by itself refute learned opportunity values or justify a larger network.
The raw results must distinguish these possibilities before another method is
chosen.

## Limits and future methods

The dates are unseen historical windows, selected without inspecting their signal
values. Local fitting precedes local tests, but global design was informed by
later-calendar studies. This is not a historically deployable prospective claim.
Two market weeks and three synthetic paths per week are not six independent
market regimes. Activation probability 1/96 is an engineering assumption, not
an empirical FCAS event estimate. Acceptance and ideal delivery remain assumed.

A stronger future baseline would jointly optimize activation-aware energy and
reserve actions with an explicitly justified information structure. A learned
joint continuation value would also need to account for future reserve income
and delivery, which these energy-only teachers do not. Those are possible next
studies, not implemented capabilities, original inventions or promised benefits.
Novelty would need to reside in a justified method or controlled empirical
finding with stronger independent coverage, not simply in using SOC-dependent
opportunity values.
