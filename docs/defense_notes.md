# Scientific defense notes

Use these as prompts to work through the code and equations, not a script to
memorize. Each answer should be reproducible from the linked artifacts.

**What is the learning contribution if there is no SAC policy?** Ridge learns
conditional forecasts and the ECC model uses matured forecast errors inside MPC.
SPO+ additionally trains price predictions for an optimization surrogate, although
initialization wins the joint validation selector. The [official project brief](https://pierrelucbacon.com/rlbook/interactive/projects.html)
allows a learned model inside MPC. Do not describe this as a successful deep-RL
policy or a reproduction of the supplied DRL architectures.

**What is the state?** The measured plant state is battery energy. The controller
also uses clock and lagged market/solar information to form forecasts. We do not
prove those observed variables form a sufficient Markov state for the real NEM.
Nominal battery dynamics are deterministic given charge/discharge; realized
activation changes the next observed energy state.

**What action is actually modeled?** Charge, discharge, curtailment and conditional
enabled reserve capacity under a shared connection. There is no offer-stack,
NEMDE acceptance or actual bid submission. Market prices are exogenous. A 4 MW
reserve ceiling and ideal delivery are assumptions, not site registration evidence.

**How does reserve change SOC?** The nominal plan retains enough power and energy
for a full five-minute call. Execution removes activation energy divided by
discharge efficiency. That energy enters market export once and incurs wear.
Capacity cash is price × MW × hours, with no efficiency or activation multiplier.
The five-minute guard is conservative modeling, not a claimed R6 sustain rule.

**Why can allowing reserve lower value?** The optimal forecast-model objective
cannot decrease when reserve is optional and zero remains feasible. Realized
closed-loop value uses different prices, solar and activation. Changes in energy
scheduling, inventory and curtailment can outweigh capacity cash. Compare a
controller with its own disabled-reserve run; comparing two different controllers
does not identify the reserve contribution.

**Why not choose the controller with lower MSE?** The decision is constrained and
depends on which prices matter for actions, not average error alone. In December,
D lowers energy-price MSE versus A but earns less under the same point planner
and solar forecaster. In March, B improves both scores and value. These finite
examples reject an automatic ranking rule, not the usefulness of good forecasts.

**What does scenario MPC actually do here?** It chooses one shared future schedule,
with connection constraints covering scenario solar extrema. There is no
scenario-dependent future control recourse. It executes the first step, observes
the outcome and replans. At zero risk, the exact decision-relevant information
reduces to mean prices, price–solar cross-moments and solar extrema. See the
[derivation](paper/method_decomposition.md) and independent solver comparisons.

**What did the new ablation isolate?** All cells receive the same issued ECC bank.
The cross-moment cell changes one objective coefficient; the envelope cell changes
solar connection constraints; their joint cell matches the original zero-risk
problem. The preserved B adds CVaR. Interactions are reported, and the period-level
contrasts are exploratory because these dates were already evaluated.

**Why does deterministic CVaR not require another run?** For one deterministic
return R, CVaR(-R)=-R. Thus maximizing R-lambda CVaR(-R) is maximizing
(1+lambda)R. The optimizer set is identical. A different numerical tie does not
constitute an independent algorithmic result; we reuse the canonical mean policy.

**What risk is optimized?** Six-hour scenario incremental return relative to
passive solar, with a terminal inventory mark. Observed daily incremental CVaR is
a separate evaluation statistic. Neither is automatically a static episode-risk
objective or a nested conditional risk policy. CVaR does not by itself establish
physical safety, recursive feasibility or an actual contingency probability.

**What does SPO+ optimize?** Its teacher solves using realized price costs in a
fixed forecast-solar context; its adversary solves using reflected costs
2*prediction−truth. A cost-feature difference gives a subgradient, passed through
the output-clipping mask and a linear predictor. The training oracle is not the
full repeated-execution objective under realized solar, SOC and activation.

**Why did SPO+ fail?** We can explain what is observed, not identify a single
cause. Across the tested seeds/rates/budgets, init gives the best validation value.
The new training-only probe confirms many later reserve outputs are below zero
and some nonzero direct gradients are masked. Clipping, optimization scale and
surrogate/closed-loop mismatch are plausible mechanisms. Only an intervention
with controlled budgets can determine whether a particular repair helps.

**What makes the results trustworthy?** Exact archive and source hashes; causally
matured residuals; physical energy/headroom checks; independent cash and inventory
reconstruction; original primal/dual records; explicit aliases; and a clean prior
reproduction. These checks establish the stated numerical experiments, not real
market acceptance, externally replicated scientific conclusions or operational
hardware reliability.

**What would change the paper claim?** Independent regions/seasons locked before
evaluation, stronger recourse with a justified revelation schedule, an actual
training intervention that retains negative outcomes, and realistic activation
and clearing. A profitable short window or improved surrogate loss is insufficient.
Do not treat five-minute observations as independent experimental replications.

**What did the expert-opportunity diagnostic show?** The four experts often
propose distinct physical actions (68.32% of the July sample), but their
one-step marked values are usually close: the median best-minus-worst span was
AUD 0.0364. A request-revealing greedy hindsight selector still lost to joint
MPC on all three reused paths. Physical disagreement is therefore not the same
thing as economic opportunity, and a lower average local shortfall is not a
weekly-performance guarantee. These are conditional historical comparisons, not
an expert-class upper bound.

**Why did the continuation study change the story?** In July, only 18 of 1,503
occurrences (two origins) had a one-step winner set that lost more than AUD 1
under a common two-hour joint-MPC tail. July had no configured >AUD 1,000/MWh
intervals. Repeating the same diagnostic on the training grids added June 2025,
which contains a spike episode: 47 of 64 rare origins and 63 of 252 origins
overall have a material state, with a maximum local shortfall of AUD 3,732.59.
So the opportunity is regime-dependent, not universally absent.

**Does that justify training a new selector?** It justifies a *bounded,
predeclared* experiment, not a promotion. The training grid is a fixed nine-SOC
design, not the states a policy visits. The June count is clustered on June 26;
50 of the 63 material origins are in that one episode. Both frozen learners
choose a one-step winner at the largest June state in-sample, which is
consistent with V5's flat learned continuation, but it is not out-of-sample
validation. A next experiment should train on corrected continuation labels,
keep July as development evaluation, compare against every fixed expert and both
previous learners, report downside and seed/path variation, and leave August
untouched until a frozen gate passes. If that fails or overfits the June cluster,
the defensible paper is the diagnostic/measurement study, not a method claim.

**What can we not say?** We cannot say the training-grid material origins are
visited by the policy, that the local shortfall sums are recoverable weekly
profit, that the fixed joint tail is optimal Q, that the June 26 cluster is 50
independent events, or that a value-gap-weighted ranker will generalize. We also
cannot claim actual FCAS acceptance, NEMDE clearing, commercial profit, or a
superior RL algorithm.

**What did the first fresh calendar block show?** Block 1 of the locked
eight-week panel (October 22–28, 2026) completed after the October 28 archives
were retried successfully. On equal seed/path means, old FQI, advantage FQI and
the Q24 gap ranker trail fixed joint MPC by AUD 20.67, 29.67 and 68.86. The Q24
ranker had a small July development advantage (+AUD 3.05 marginal median) but
is the worst learned family here. This is the first development-to-replication
reversal of the selector ordering.

**Is that confirmation that joint MPC is better?** No. It is one market week,
three synthetic activation paths and one block of eight. The result is
descriptive and the block is not independent of the policy-development history.
We do not promote joint MPC, train another selector on it, or claim statistical
significance. The planned equal-block panel and preserved failures are the
evidence.

**What happened to the short-horizon proxies?** H=1 signed sums are around
−AUD 300 and H=12 around −AUD 100 for every family, while the full-week
differences are −AUD 20 to −69. H=24 is closer but still overstates old FQI by
AUD 22.64 and advantage FQI by AUD 17.21. The short proxies are directionally
negative but not reliable magnitudes; local gross contributions nearly cancel
and are not recoverable profit.

**Why was the failed acquisition preserved?** The October 28 price archive
returned HTTP 404 on the first attempt. The runner stopped before forecasting or
policy evaluation; the exact dates, raw hashes and failure were retained under
`attempts/`. The retry on October 29 used the same dates and archives once they
returned HTTP 200. No date substitution, monthly fallback or partial-week result
was used.

**Why did the joint controller earn less than passive solar in the fresh block?**
The V6 audit reconstructs the saved trajectory: passive solar AUD 55,205.62
versus joint marked value AUD 37,879.88, a AUD 17,325.74 gap. The waterfall is
battery trade −5,725.91, curtailment −11,280.60, reserve activation +126.11,
capacity +8.19, wear −957.27 and terminal +503.73. The controller curtailed
221.09 MWh, of which 132.93 MWh was required headroom and 88.16 MWh was
additional planned curtailment. The additional curtailment is worth AUD 4,948.70
at actual prices.

**Was that a curtailment-executor bug?** No evidence of one. Of the additional
curtailment, 84.95 MWh / AUD 4,716.67 occurs where the issued **price** forecast
is negative, while realized prices average AUD 61.80. The controller is
curtailing and charging because it expects negative prices; actual prices are
positive. Price-forecast MAE is 28.18 AUD/MWh, while solar-forecast MAE is only
0.82 MW. The executor's clipping behavior remains a latent hardening issue, but
the strict validator found no saved trajectory violation.

**Is October representative?** No. It is the only negative passive-gap
period/method mean in the 111-trajectory panel; July 2025 and the 2026 seasonal
weeks beat passive. That makes it an unusual forecast/scheduling week, not a
universal property of the controller library. The audit is post-hoc and one
week; passive solar is a benchmark, not a deployable strategy, and the extra-
curtailment value is not guaranteed recoverable profit.

**What does the V7 curtailment-timing counterfactual show?** Holding saved
battery actions and SOC fixed, replacing planned curtailment with minimum
realized connection headroom (B) recovers AUD 4,948.70 and removes 88.16 MWh on
block 1. That is 28.6% of the −AUD 17,325.74 passive-solar gap, leaving
−AUD 12,377.07. A forecast-sign rule (C) recovers only AUD 232.03 because it
still curtails at the forecast-negative/actual-positive intervals. A hindsight
actual-price rule (D) equals B on this all-positive week.

**Does that mean a simple feedback fix solves the problem?** No. B is a
different control-information contract, not a bug fix; the remaining gap is
battery trade, headroom-related curtailment, wear and inventory. In
negative-price weeks, minimum-headroom B can lose value; D is a hindsight
diagnostic, not deployable. The eight-block study is unchanged.

**Can AEMO UIGF replace the solar signal?** The `REGIONSUM` UIGF is a NSW1
regional aggregate, not NYNGAN1 unit-level availability. For block 1 the mean
region UIGF is 1,541.37 MW versus a 4.46 MW scaled plant proxy; correlation
0.850; the plant/UIGF ratio ranges 0–0.0136. A defensible plant-level
availability experiment needs unit-level data or an explicit nameplate/share
model. No UIGF-based controller was run.
