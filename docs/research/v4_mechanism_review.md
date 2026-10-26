# V4 research review: what information does the controller use?

## Material Passport

Prepared 25 October 2026 (America/Toronto). Targeted primary-source review for
the mechanism question in `docs/mechanism_protocol.md`; not a systematic review
or an exhaustive novelty search. Agent Reach's Jina Reader route was used for
the recent-paper metadata, with native web search and primary arXiv/author-hosted
texts for verification. No private project data were sent to external models.
Reading below means agent inspection, not a claim that the human author has read
or endorsed the references. Empirical claims belong to the local reports.

## References that change the experimental design

**Elmachtoub and Grigas, Smart “Predict, then Optimize”.** The framework assumes
a known feasible set with unknown linear objective coefficients; it derives a
surrogate loss and oracle subgradient. Our joint price training fixes solar for
each training instance, so the solver's feasible set is shared between its
teacher and reflected-cost oracle. This does not make the bound a guarantee for
execution under a different realized solar profile or for repeated feedback.
Their convergence discussion also distinguishes the stochastic optimization
algorithm from population consistency assumptions. Read: model setup, SPO+
properties and Appendix D. [Primary full text](https://arxiv.org/html/1710.08005v5).

**Mandi et al., Decision-Focused Learning: Foundations, State of the Art,
Benchmark and Future Opportunities (JAIR, 2024).** The survey covers diverse
optimization/learning interfaces and benchmarks, including different outcomes
across problem families. It supports comparing methods empirically, rather than
treating our negative SPO+ run as a contradiction of the field. Sections 3.1.4,
3.3.3 and 6 help separate cost learning, uncertain constraints and future
multistage learning. It does not identify our clipping mechanism or validate a
repair. [Primary full text](https://arxiv.org/html/2307.13565v4).

**Kumar et al., A Stochastic MPC Framework for Stationary Battery Systems
(2017).** Section III makes the immediate energy/reserve decisions common across
scenarios but permits scenario-indexed future battery power, reserve and SOC.
This is a substantive recourse distinction from our shared full-horizon plan.
Its PJM/building-load setting and regulation model differ from NSW solar/R6, so
its reported gains are not our baseline results. A future recourse comparison
must specify when information becomes available; independent future scenario
actions can otherwise grant optimistic information. [Primary PDF, Section III](https://optimization-online.org/wp-content/uploads/2017/05/6044.pdf).

**Rockafellar and Uryasev, Optimization of Conditional Value-at-Risk.** Their
auxiliary-threshold/excess-loss formulation motivates the linear CVaR variables
already used here. Adding them changes the planning objective; it does not ensure
improved realized daily risk on a short historical period. This motivates an
identical-scenario, CVaR-on/off contrast rather than attributing a complete
pipeline's return to uncertainty modeling. [Author-hosted primary PDF](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf).

**Zahraoui et al., A Stochastic Mean-CVaR Framework for BESS Multi-Market
Bidding Strategies (September 2026).** This recent paper couples day-ahead and
European mFRR markets with KDE price scenarios and mean–CVaR. Inspecting equations
(2), (8) and the variable indices matters: the displayed energy/reserve controls
are shared and the SOC equation uses expected activation rates. Calling a model
two-stage does not by itself establish scenario-dependent control recourse or
learned activation. It is useful related work, but neither an Australian-market
replication nor evidence that our activation assumptions are validated. Read
Section III and equations, not just the abstract. [Primary full text](https://arxiv.org/html/2609.18349v1).

**Kingma and Ba, Adam (ICLR, 2015).** Adaptive first/second-moment normalization
explains why multiplying all gradients by a small constant need not reduce the
parameter step proportionally. Our first-step calculation is a local diagnostic,
not a convergence result: epsilon, changing clipping factors, anchoring and
optimizer history can matter. To test conditioning, parameterization, output
scaling/chain rule and effective update sizes must be specified. [Primary paper](https://arxiv.org/abs/1412.6980).

## Method decision

**Muni et al., Reward Redistribution for CVaR MDPs using a Bellman Operator on
L-infinity (2026).** This recent work, including Pierre-Luc Bacon, distinguishes
static full-return CVaR from recursive risk and develops an augmented-state
approach. It reinforces an important boundary here: repeatedly optimizing
six-hour scenario CVaR is not the same objective as optimizing full-episode
static CVaR or nested conditional risk. No augmented-state algorithm from this
paper is implemented in our study. [Primary full text](https://arxiv.org/html/2602.03778v2).

The current planner is a common-open-loop MILP with scenario solar envelopes and
a scenario-return risk penalty. It does not learn a policy directly. Feedback
arises when it replans from observed battery state. This is a meaningful
learning-and-control method, but its information structure must be named.

At zero risk, price variance alone cannot change the decision when the means,
price–solar cross-moments and solar extrema are held fixed. A complex sequence
model could improve forecast scores without changing those planner inputs.
Conversely, a changed solar envelope could change actions even when price scores
are identical. The new matrix interventions expose these channels explicitly.
CVaR depends on full horizon returns and can restore dependence on scenario
temporal structure. The resulting question is narrower and more testable than
“does probabilistic MPC beat deterministic MPC?”

The mechanism analysis uses one bank per block; all four neutral cells receive
that same bank. M drops covariance and envelope information; C restores only the
curtailment cross-moment; E restores only the solar extrema; S restores both.
The preserved B adds CVaR to S. These are interventions on a mathematical
controller, not causal effects estimated for real market operators. A separate
constant-initialization alias handles the deterministic risk cell.

## SPO+ diagnosis and next controlled training experiment

The saved-checkpoint probe deliberately uses only eight training origins, three
fixed SOC contexts and the three previously trained seeds. It makes zero updates
and uses no validation/test labels. Its clipping rates need not match the earlier
validation-wide clipping rates. A lower-bound mask can suppress a nonzero
oracle subgradient at a negative raw reserve forecast. The anchor term can still
pull weights back; the coordinate is not proven permanently stuck.

The appropriate next training study is a fixed-budget factorial: physical-unit
versus training-standardized price outputs, crossed with hard clipping versus a
bounded differentiable reserve head, with a learning-rate grid fixed on training
and selection confined to the old validation period. Include initialization,
equal oracle calls, seed-median selection, optimizer-state/update logs and
extrapolation behavior. A smooth bounded head changes the parameterization and
may have its own vanishing-gradient regions, so it is an ablation, not a promised
repair. A result on the already observed December/March windows would remain
exploratory; further independent dates must be locked before confirmation.

## Paper contribution and limits

Proposed contribution: an auditable decomposition of information, feasible-set
and risk effects in a learned solar–battery controller, together with negative
learning results and exact account reconciliation. Mean–CVaR, scenario MPC,
SPO+ and linear expectation reduction are established tools. The reduction here
is a useful model-specific proposition, not a claimed novel algorithm or general
theory. Whether this becomes a publishable empirical/methodological contribution
requires a broader literature comparison and independent regions/seasons.

Do not claim that fewer forecast errors cause lower profit, reserve is inherently
unprofitable, CVaR guarantees actual reliability, hard clipping is the sole cause
of training failure, or scenario-return dispersion proves real contingency
probabilities. Course presentation artifacts remain frozen while these mechanisms
are investigated. Customer/product work is out of scope.
