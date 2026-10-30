# Project narrative

## Central message

**Better predictions do not necessarily produce better energy-market decisions.**
Evaluate closed-loop solar–battery control with matched baselines, uncertainty
and explicit reserve obligations. The [locked December/March report](../reports/confirmatory/README.md)
is the current entry point; the V3 synthesis and older studies provide supporting evidence.

## Problem

A hypothetical solar-plus-battery plant must decide how much energy to buy/sell
and how much flexibility to reserve, before future Australian NEM prices and solar
production are known. Storage constraints make forecast errors economically
unequal: an error before a price spike can matter much more than an ordinary
error, and reserve delivery can consume energy needed later.

## Method

Use causal learned forecasts inside constrained receding-horizon control. Compare
point ridge forecasts, calibrated joint scenarios with CVaR, and actual
MILP-oracle SPO+ weight training. Separate the training objective from validation
selection. Keep quantile rules and value-selected ridge as serious baselines.
Every experiment has an explicit market contract, data hashes and an independently
coded accounting/physics audit.

## Strong baseline and established result

On V2's 28 March/June calendar days, value-selected ridge earned AUD 132,228.25,
point MPC AUD 123,592.65, and the value-selected SPO+ checkpoint AUD 107,704.33.
This is evidence of a negative result for that configured SPO+ pipeline, not proof
that decision-focused learning is generally inferior. Earlier calibration-selected
scenario MPC also lost badly on an externally documented December stress week.
Those counterexamples are preserved, not replaced by newer experiments.

The [earlier conditional FCAS experiment](../reports/fcas/README.md) extends the
comparison with joint energy/R6 learning and explicit delivery. Its 14-day October
calendar test is separate from seven November regression days. The selected joint
SPO+ checkpoint is its unchanged initialization; trained candidates did not improve
validation. Full values and their activation assumptions belong in the linked
report, not in an unqualified profitability claim.

## Latest matched inference and optimization checks

V3 reproduces the latest FCAS milestone from scratch in an isolated environment,
with identical physical/financial trajectories. On the known October synthetic
stress replay, scenario MPC's reserve-enabled value is AUD 161.91 below its own
energy-only value, while point MPC gains AUD 387.91. Scenario MPC's higher total
value is therefore not evidence that FCAS caused the cross-controller advantage.

Three training seeds and checkpoints through twelve epochs still select the ridge
initialization by median validation value. This is a finite optimization diagnostic,
not a universal claim about DFL. See the V3 synthesis for full evidence and limitations.

## Locked chronological transfer

The predeclared December 25–31 and March 15–28 periods are now evaluated without
reselection. Point MPC beats scenario MPC in December; scenario MPC beats point
MPC in March. Reserve access reduces all four frozen pipelines' marked value
relative to their own energy-only counterparts in these blocks, despite positive
capacity payments. These are conditional policy effects, not proof that reserve
markets have negative attainable value.

In December, D has lower price forecast MSE than A but lower operating value with
the same point planner; in March, B improves both scores and value. Neither locked
block has energy prices above AUD 1,000/MWh, so this adds ordinary-regime transfer
evidence, not new spike protection. C is the selected initialization fallback and
equals A for every verified seed; there is no new trained-SPO+ advantage.

The independent audit passes 24 executed cases / 72,576 intervals, with 54,432
original solver certificates and 18,144 mature-error access records. See the
latest report for all pairs, forecasts, data quality and qualifications.

## Mechanisms to test

Two executable examples clarify the scope. Positive capacity income need not
cover the marked energy cost of activation. Exact price forecasts and zero
fixed-solar-context price SPO+ loss also do not imply optimal control under an
incorrect solar feasible set. These are accounting/model-context demonstrations;
they do not identify the cause of every loss in the historical studies.

A further plausible mechanism is conservatism from one shared open-loop action
sequence across scenarios. That hypothesis still requires a controlled,
nonanticipative recourse comparison using the same forecasts and risk objective.

## Limits and paper direction

The latest reserve model is conditional on accepted/enabled capacity and idealized
response; synthetic stress requests do not establish historical FCAS delivery,
market clearing or registration compliance. The current price forecaster is small and the optimization diagnostic covers three training seeds on one validation week. The selected confirmatory C is a seed-invariant initialization, and its new controller test spans only two short blocks. No direct RL
policy, annual commercial profit or emissions reduction is established.

A credible paper would combine these transparent failures with broader seasons/regions, stronger baselines and mechanistic ablations. The course website and poster can now present the audited evidence without adding another algorithm. See the
[research agenda](paper/research_agenda.md) for hypotheses and the remaining
confirmation work. The working contribution is reproducible evidence about where
prediction and decision quality diverge, with market assumptions visible.

## Presentation artifacts

The [interactive website and A1 poster](../website/README.md) present the locked
December/March results, matched reserve effects and saved five-minute dispatch.
They retain the initialization alias and conditional activation/enablement scope.
No additional fitting or controller evaluation was performed to create them.

## V4: explanation by controlled mechanism interventions

The [new mechanism study](../reports/mechanism/README.md) uses identical issued
ECC paths and all 24 prescribed cells on the already observed December/March
periods. This is exploratory analysis; the original confirmatory results remain
unchanged. Under enabled/synthetic stress, ensemble-mean replacement explains
most of the A/B difference: −AUD 1,212.25 in December and +AUD 4,850.82 in March.
The remaining cross-moment, solar-envelope, interaction and CVaR terms telescope
exactly to the original total gaps.

CVaR gives up AUD 47.11 / 196.28 relative to the neutral scenario planner, while
improving observed worst daily incremental value by AUD 14.55 / 40.96 and reducing
empirical daily CVaR loss in the same two stress blocks. This is a finite
value/downside tradeoff, not a general risk-protection guarantee. Full none/off
conditions remain in the report.

The [methods note](paper/method_decomposition.md) proves that this shared-plan
zero-risk model uses only mean prices, within-lead price–solar cross-moments and
solar extrema (up to action-independent constants). It does not optimize a
scenario-dependent future policy. Forty-eight original-solver comparisons agree
within AUD 4.6e-13. The [SPO+ training-only diagnostic](../reports/spo_conditioning/README.md)
confirms lower-bound masking at saved later checkpoints, without identifying a
causal repair. These results motivate decision-relevant moment learning and a
controlled output-parameterization intervention before adding model complexity.

## Matched training intervention: conditioning helps only marginally

The [new SPO+ study](../reports/spo_intervention/README.md) holds the forward model,
physical units, initialization, data and oracle budget fixed while varying output
coordinates and the clipping derivative. Twenty-four fits and 50 canonical
validation runs are complete, with no test evaluation. A physical-coordinate
straight-through rule at .001 is selected: median AUD 21,693.72 versus init
AUD 21,656.04, a gain of AUD 37.68 / 0.174%. The smaller-step exact-gradient control
already reaches AUD 21,690.01. Paired STE effects at .001 range from −AUD 11.21 to
+AUD 8.41; the mask bypass is not a consistent or primary repair in this grid.
All training-scaled candidates underperform init at the tested rates.

Scaling changes Adam's physical output-wise step sizes; an algebraic identity
and multi-step test make that interpretation explicit. It does not change the
MILP's cash units or create a new surrogate. All 3,744 updates are independently
replayed, 72 oracle directions re-solved, and 100,800 validation intervals plus
104,700 solver records checked. Eighty-two tests pass. The original .1/1 grid
still legitimately selects init; the new smaller-rate grid does not rewrite it.

This is an optimization result on heavily reused validation, not independent
confirmation or a meaningful general revenue gain. The [research review](research/spo_intervention_review.md)
credits existing clipping, normalization and STE work and proposes separating
market-price beliefs from inventory-dependent reserve opportunity-cost corrections.
That further valuation method is not implemented or validated here.

## Held-out inventory-value study: prediction gains, limited decision gains

The [first reserve-value curve experiment](../reports/inventory_value/README.md)
uses previously unprocessed February/June 2025 historical windows. Global design
is retrospective, while all local fitting targets precede local tests. A common
price/solar forecaster and conditional energy MPC support nine fixed methods,
three synthetic activation paths and a no-call placebo. No test selection occurs.

Context improves the held-out value-curve target error in both weeks but changes
operating value versus the mean curve by +AUD 0.76 / −AUD 27.59. Additional inventory
shape beyond a contextual scalar contributes only +AUD 1.23 / 0.06. The tested
ridge filter does not demonstrate a consistent financial learning advantage.

A large June gain versus joint nominal MPC is mainly a policy-class change:
energy-only already outperforms that joint baseline. With no activation at all,
joint minus energy-only loses AUD 6,502.56, including AUD 7,208.85 of battery-
scheduling cash loss partly offset by reserve cash. The energy-export difference
is concentrated on the 62 high-price intervals. This rules out activation
consumption as the cause of that zero-call loss; it does not identify one unique
forecast/scheduling mechanism or a proven repair.

All 66 actual trajectories / 133,056 intervals, 112,896 exact reserve decisions,
12,518 original solver records and exact-state cache references pass the separate
audit. Ninety-six tests pass. The implemented learned value affects a reserve
filter; the energy MPC still has its fixed mark. Next, investigate reserve-induced
energy-scheduling tradeoffs before selecting a more elaborate learning method.


## Latest evidence: June forecast-channel diagnosis (2026-10-26)

The [post-outcome forensics](../reports/spike_forensics/README.md) show that
reserve-price inflation can flip specific joint actions, but correcting reserve
prices alone worsens the feedback replay. Correct energy prices remove the
negative joint-versus-energy comparison on the common horizon-safe prefix.
These conditional oracle interventions identify interacting energy timing,
reserve allocation and SOC feedback; they do not provide a deployable oracle
or a unique real-market causal attribution.

A simple causal reserve-price persistence control, with energy/solar forecasts
and planner fixed, improves full-week zero-call value in both reused weeks
(+84.96 / +7,249.12 versus original joint, +205.56 / +746.56 versus energy-only).
It is a stronger baseline, not a novel learning contribution or independent
confirmation. A recent 2026 Nordic workshop paper already examines cross-market
forecast errors and allocation thresholds; see the new primary-source research
note. The next question is whether the simple control survives independent dates
and activation, and whether a learner can then improve it. No final solution or
breakthrough is selected from this exploratory evidence.


## Disjoint-date evidence update (2026-10-26)

The [locked reserve validation](../reports/reserve_validation/README.md) now
checks the exploratory causal persistence correction on January, April and July
2025 with matched zero/IID requests. A fourth planned September 2024 block is
retained as unavailable after nine missing SCADA rows; a pre-outcome addendum
permits the other fixed blocks to proceed without substitution. Four-season
coverage was not achieved.

Persistence minus original joint averages +19.10 / +77.19 / −212.97 AUD across
the three weeks, or −38.89 per week overall under the primary IID comparison.
Its empirical daily CVaR loss score is worse in all three. The first-action
energy-first filter, energy-only and original joint respectively lead in January,
April and July, so no universal controller ranking emerges. The prior exploratory
June recovery is preserved but is not confirmation of a general solution.

The next candidate is a state-aware allocation/forecast-selection rule, a proposal
that must beat these simple controls after separate development and locked testing.
No adaptive selector, final winning method or novel algorithm was implemented in
this milestone. The useful contribution remains a transparent mechanism/validation
study with explicit market-fidelity and sample-size limits.


## State-aware fitted-Q development (2026-10-27)

A [model-based batch RL selector](../reports/expert_selector/README.md) is now
implemented over the four fixed energy/reserve controllers. Counterfactual
training has 6,957 SOC states and distinct call/no-call successor branches.
The 24-update learner, identical one-update myopic control and no-SOC ablation
use three forest seeds, with all labels preceding reused July development
validation. This is an executed RL contribution, not evidence of a new algorithm
or independent test superiority.

FQI's median IID value is 25,477.29 AUD, +193.42 over the training-selected
constant but −19.55 versus original joint. The median paired state contribution
is +27.93; the median continuation contribution is only +4.46 and seed-sensitive.
Observed daily downside improves versus original joint, but the return criterion
was not changed after outcomes: promotion fails, and the conditional August
holdout remains unacquired. The entire development result and all seeds are
retained.

A post-outcome score diagnostic motivates examining centered expert advantages,
with established dueling/advantage-function prior art explicitly acknowledged.
No such refinement was trained here. The next paper-method question is whether
that controlled refinement can stabilize useful action rankings, followed by
a new fixed evaluation if development supports it.


## Value/advantage refinement result (2026-10-27)

The [controlled refinement](../reports/advantage_selector/README.md) is complete
with unchanged data and 64 total trees per model: 32 common/32 advantage versus
two 32-tree absolute regressors, plus sequential and SOC ablations. It improves
common-state seed agreement and narrows the observed return seed range, but
median value 25,431.04 is below old FQI 25,477.29 and original joint 25,496.83.
The paired median versus old FQI is −41.94 AUD. The same-target first-update
action-gap fit error also worsens, and old FQI retains the better observed
downside score. Stability alone does not establish a better bidding policy.

The prespecified gate fails on both primary value conditions; no winning seed or
new utility objective was selected, and August remains unacquired. This is
repeated July development evidence, not independent validation. The next
scientific step is to measure the action library's distinct, valuable choices
and common forecast constraints. No new library, diagnostic oracle or additional
learner was executed here. Established value/advantage prior art is acknowledged.


## V5: useful actions versus useful continuation (2026-10-28)

The [expert opportunity diagnostic](../reports/expert_opportunity/README.md)
compares all four experts at identical July times and old-FQI inventories.
68.32% of 1,512 sampled occurrences have distinct dispatches, but the median
marked one-step library spread is just 0.0364 AUD. The advantage model has a
smaller average local shortfall (0.3527 versus old FQI 0.4580 AUD), despite its
worse prior full-trajectory performance. Local ranking quality alone is an
inadequate performance proxy.

Even request-revealing greedy hindsight switching loses to joint MPC on each
reused request path (mean −102.83 AUD). It is not an optimal sequential oracle
or an upper bound. Frozen old-FQI successor maxima are identical across all
candidate SOCs in the sample; a separately declared post-outcome SOC-grid probe
confirms broad, though not universal, flatness. The linear inventory potential
is still present: it is the learned residual correction that is locally flat.

Next: evaluate first expert actions with one common short fixed-policy
continuation to test whether inventory-sensitive values change their ranking.
No new learning objective is justified yet. This remains one observed market
week without threshold-level spikes; August stays unacquired.


## Independent continuation changes the diagnostic (2026-10-28)

The [fixed-policy tail study](../reports/policy_tail/README.md) follows each
expert first action with the same joint MPC for 23 intervals. Its historical
path-conditioned continuation distinguishes expert successor opportunities in
875/1,503 sampled occurrences; one-step and two-hour winner sets differ in
415. However, more-than-AUD1 ranking losses appear in only 18 occurrences at
two unique origins. Flat frozen continuation is therefore a concrete measured
limitation, not proof of pervasive economically important mistakes.

Changing the reference also reverses the old-FQI/advantage comparison: advantage
has smaller one-step shortfall, while old FQI has smaller one-hour and two-hour
shortfalls. This aligns with their old weekly ordering but is not independent
evidence. Candidate scores condition on saved future requests and share July
origins; neither is true Q or recoverable weekly profit. Before a new ranking
objective, repeat the label analysis on observed training blocks to measure
recurrence and build any future labels without using July as training data.


## Training-grid continuation: recurrence is real but clustered (2026-10-28)

The [training-tail diagnostic](../reports/training_tail/README.md) repeats the
same fixed joint-MPC continuation on **769 eligible origins × nine fixed SOC
values = 6,921 states** from the observed January, February, April and June 2025
training grids. The nine SOC values are a design grid, not states visited by a
policy.

**95 / 769 origins (12.35% raw, 7.36% inverse-probability weighted) contain a
material one-step-winner-set loss above AUD 1.** Material states occur in all
four blocks. The one-step and two-hour winner sets are disjoint at 349 / 6,921
state occurrences (5.04%), covering 221 / 769 origins. The weighted mean
shortfall is AUD 0.96; the maximum is AUD 3,732.59.

The opportunity is strongly regime-dependent. January, February and April have
7, 19 and 6 material origins, with maximum local gaps of AUD 9.65, 23.92 and
14.36. June 2025 has **63 / 252** material origins and **47 / 64** rare origins;
its largest gaps occur at the June 26 evening spike. However, **50 of June's 63
material origins are on June 26**; that block is one extreme episode at adjacent
five-minute origins, not 50 independent events.

At the largest June state, both frozen learners choose a one-step winner
in-sample and have a AUD 3,732.59 two-hour gap. This is consistent with V5's
flat learned continuation, but it is not out-of-sample validation. The result
justifies a **bounded** continuation-aware ranking experiment trained on the
existing counterfactual states with corrected labels, not a promotion decision.
July remains development evaluation and August remains unacquired.


## Revised rollout labels: improved training fit, mixed control (2026-10-29)

The [pairwise study](../reports/rollout_ranker/README.md) trains one gap-weighted
classifier on existing Q24 comparisons, with IPW-only, myopic-label and June26
origin-date controls. All twelve models and forty-eight replays are preserved.
The primary improves in-sample Q24 ranking fit markedly and beats both matched
controls, but its ordinary-July median only exceeds fixed joint MPC by 3.05 AUD.
Median seed-ID-paired difference versus old FQI is −8.13, so the fixed gate fails.
Its lower observed downside and narrower seed return range are descriptive, not
a replacement selection objective.

June26 supplies 76.25% of primary pair weight. On common old-FQI-visited July
states, the new models have larger conditional local gaps than old FQI despite
the primary's higher marginal weekly median. Training fit, local diagnostic
quality and trajectory value remain distinct quantities. Soft Borda also admits
cycles and is not a calibrated value or market probability. This is established
supervised cost-sensitive learning, not new sequential RL.

The preceding implementation review reconstructed the full training-tail traces
and resolved provenance/reporting caveats without changing numerical scores.
The next paper work should organize these controlled measurement findings and
predeclare independent confirmation; it should not silently add architectures
or open the reserved August 2025 test after a failed gate.


## First fresh calendar replication: selectors lose to joint MPC (2026-10-29)

The [locked calendar replication](../reports/mechanism_replication/README.md)
now has its first completed block: October 22–28, 2026, acquired after the
original October 28 archives returned HTTP 404 and then succeeded on retry. The
failed attempt is preserved; no date was replaced and no model was fitted during
the failed attempt.

On this fresh week, all three frozen selectors underperform the fixed joint-MPC
baseline. Equal seed/path mean differences versus joint are **−AUD 20.67** for
old FQI, **−AUD 29.67** for advantage FQI, and **−AUD 68.86** for the Q24 gap
ranker. Joint net value is **AUD 37,879.86**. The Q24 ranker had a small July
development advantage (+AUD 3.05 marginal median) but failed its paired gate;
on this fresh week it is the worst learned family. Its training weight was
concentrated on June 26 (76.25% of primary pair training weight), so the
ordinary-week failure is consistent with episode overfitting, though one block
cannot identify the cause. This is the first development-to-replication
reversal of the selector ordering.

The signed H=1 proxy is about −AUD 300 for all families, while the full-week
difference is only −AUD 20 to −69. H=24 is closer but still overstates the old
FQI and advantage gaps by AUD 22.64 and 17.21, and the Q24 gap by AUD 5.09.
Gross positive and negative contributions nearly cancel; local sums are not
recoverable profit. The first block is **1/8**, one market week with three
synthetic paths, not panel-level confirmation or a new promotion decision.
August 2025 remains untouched.

Post-hoc, the loss is concentrated on the final day, October 28: equal
seed/path daily differences are positive on days 1–6 for old and advantage FQI,
then −AUD 108.24 and −126.32 on the last day; the Q24 ranker is −AUD 120.78 on
that day. The week has no energy-price interval above AUD 1,000/MWh (maximum
202.37; R6 maximum below AUD 100), so this is an ordinary-price failure, not a
spike. This is a one-week post-hoc description, not a day-selection rule or
causal attribution.


## V6 economic consistency: the block-1 gap is a forecast/scheduling issue (2026-10-29)

The [economic-consistency audit](../reports/economic_consistency/README.md)
reconstructed a passive-solar benchmark and a component waterfall for 111
existing trajectories. On the fresh October block, joint MPC earned **AUD
37,879.88** versus **AUD 55,205.62** for passive solar, a gap of **−AUD
17,325.74**. Battery trade is −AUD 5,725.91; curtailment −AUD 11,280.60;
reserve activation +AUD 126.11; capacity +AUD 8.19; wear −AUD 957.27; terminal
+AUD 503.73.

The controller curtailed **221.09 MWh**: 132.93 MWh for realized connection
headroom and **88.16 MWh additional planned curtailment**, worth AUD 4,948.70 at
actual prices. Of that additional curtailment, **84.95 MWh / AUD 4,716.67**
occurred where the issued price forecast was negative, while realized prices
averaged **AUD 61.80**. The week has no energy price above AUD 1,000/MWh and all
actual prices are positive. Price-forecast MAE is 28.18 AUD/MWh (RMSE 35.87),
versus solar-forecast MAE 0.82 MW (RMSE 1.68).

October is the only period/method mean with a negative passive gap among the
fresh block, July 2025, reserve-validation January/April and 2026 seasonal
weeks. The block-1 trajectory cycles 23.93 equivalent full cycles/week; higher
wear widens the gap but does not cause it. The additional-curtailment value is a
counterfactual solar-revenue loss, not guaranteed profit. The result is
post-hoc, one week, and not a causal forecast intervention; a feedback-
curtailment experiment would be a new control-information study.


## V7 control timing: feedback recovers a minority, not the whole gap (2026-10-29)

The [V7 counterfactual](../reports/control_timing/README.md) holds saved battery
actions, reserve, SOC and terminal marks fixed and changes only curtailment.
Contract B uses minimum realized connection headroom; C curtails all solar when
the issued current price is negative; D uses the realized price sign as a
hindsight diagnostic.

On block 1, B recovers **AUD 4,948.70** and removes **88.16 MWh**, which is
**28.6%** of the joint controller's −AUD 17,325.74 passive gap, leaving
**−AUD 12,377.07**. C recovers only **AUD 232.03**; D equals B on the
all-positive-price week. The remaining gap is battery trade, headroom-related
curtailment, wear and inventory. Cross-period, B can lose value at negative
realized prices; D can avoid that, but it is a hindsight diagnostic.

The solar probe extracts NSW1 `SS_SOLAR_UIGF` from DispatchIS `REGIONSUM`:
mean **1,541.37 MW** versus a **4.46 MW** scaled plant proxy, correlation
**0.850**, plant/UIGF ratio 0–0.0136. It is a regional aggregate, not unit-level
NYNGAN1 availability. No UIGF-based controller is run; a defensible second
experiment needs unit-level availability or an explicit nameplate/share model.
