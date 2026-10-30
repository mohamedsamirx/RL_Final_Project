# A credible path from course project to paper

Status: research agenda, not a finished manuscript or a publication claim.
Updated 26 October 2026. The existing project supplies code, real market data,
multiple chronological studies and preserved negative results. Those are useful
assets; they do not remove the need for novelty and independent confirmation.

Current working title: **Separating Forecast, Constraint and Risk Effects in
Solar–Battery Model Predictive Control**. See the [paper outline](outline.md),
[methods note](method_decomposition.md) and [completed V4 mechanism study](../../reports/mechanism/README.md).

## Candidate contribution

The first [inventory-dependent reserve-filter study](../../reports/inventory_value/README.md)
is now complete on unprocessed historical holdouts. Better continuation-value
prediction does not yield a consistent advantage over its matched mean-curve
control. A large gain versus joint nominal MPC is mostly attributable to the
energy-first policy class. Its zero-activation June loss is concentrated in
energy scheduling during high-price intervals, so delivery depletion cannot be
the sole explanation. A reserve filter is implemented; a learned terminal value
inside full joint MPC is still a proposed, different method.

A defensible paper could establish a carefully delimited empirical fact about
when forecast-score and decision-loss improvements fail to transfer to closed-loop
merchant value. Its strength would be controlled mechanism ablations, transparent settlement
and delivery assumptions, and a reproducible benchmark rather than another
unverified revenue-gain claim.

The completed mechanism experiment further separates ensemble means, price–solar
cross-moments, solar-envelope constraints and CVaR on the same issued bank. It
explains previously observed outcomes; it is not a new confirmation sample.
The narrower reserve question also asks whether activation changes relative
controller value under the same conditional allocation contract. DFL for batteries,
DFL for reserves, and activation-aware joint-market RL all already exist. See the
[primary-source comparison](../research/fcas_review.md). We cannot claim those
ideas as new, and a paper on this specific combination still needs a wider novelty
check. Source code, model weights and commercial data rights are separate from
the right to read/cite a paper.

## Three linked, falsifiable hypotheses

| Hypothesis | Controlled comparison | What would count against it? |
|---|---|---|
| H1: selecting a better forecast does not reliably select a better merchant controller | Fixed forecasting family × fixed controller, selecting by proper forecast score versus validation operating value, same data/budget | Value rankings consistently track forecasting scores on locked future blocks, with no relevant adverse regimes. |
| H2: the closed-loop value gap is partly explained by recourse/energy-value modeling rather than forecast error alone | Same scenario paths and risk penalty, common open-loop plan versus a nonanticipative feedback/recourse approximation | Recourse changes neither the relative gap nor the SOC behavior around extreme events. |
| H3: activation and acceptance assumptions can materially change apparent joint-market advantage | Same controller/market/seed under zero activation, measured-frequency-derived requests, and predeclared stress; explicit acceptance sensitivity | Rank and effect sizes remain stable across plausible activation/acceptance assumptions. |

The new FCAS prototype tests only the conditional, synthetic-sensitivity part of
H3. It does not establish historical activation rates, NEMDE acceptance or the
recourse explanation in H2. Current evidence does not identify a single cause for
all earlier losses. All three hypotheses can be wrong or only hold in limited
regimes; that outcome must remain publishable in the project's records.

## Mechanistic result worth keeping

Under idle/discharging-only raise, let a be the interval-average activation
fraction, r enabled MW, dt interval hours, p energy price, w throughput wear and
v a linear terminal energy mark. Holding the initial state and base action fixed,
activation changes one-step marked value by

    delta V = (p - w - v/eta_discharge) * r * a * dt.

Capacity income q*r*dt is unchanged by activation. This exact accounting identity
explains why a positive capacity payment can still reduce marked value. It does
not prove how a replanning controller will behave over a whole trajectory, and
it is not presented as a novel theorem. The executable counterexample uses two
feasible actions and a 57-second-equivalent request; reserve can rank above idle
under the zero-activation objective and below idle when delivered. Tests and a
saved numeric example make the argument independently checkable.

## What a serious confirmatory experiment requires

1. **Lock the remaining evaluation set before analysis.** Inventory every date
   used for training, selection, diagnosis and controller testing. Use at least a
   full annual cycle across several regions or multiple independent years if data
   permits. Exclude known development stress episodes from confirmatory estimates.
   Register the exact manifest and selection script locally before computing
   outcomes. A Git hash is an audit trail, not public preregistration by itself.
2. **Strengthen the baseline and training budget.** Keep the quantile rule,
   value-selected ridge and properly tuned MPC. Add a capable nonlinear forecaster
   with matched model capacity and tune all methods on validation only. Compare
   zero initialization, forecast-selected and decision-selected checkpoints under
   matched compute. The completed three-seed/rate/budget probe still selects init;
   it does not establish stability across learning procedures, data regimes or
   parameterizations. The completed [matched coordinate/gradient intervention](../../reports/spo_intervention/README.md)
   finds only a 0.174% reused-validation gain; a smaller-step exact-gradient control
   achieves almost all of it. Mask bypass is not established as the primary repair.
   A smooth-head comparison remains a separate future parameterization study.
3. **Separate model error from planner conservatism.** Cross fixed forecasts with
   point, open-loop scenario and a feedback/recourse planner. Future actions must
   not see each scenario's entire future when only a first-stage decision is shared.
   A scenario tree or state-conditioned recourse must respect observation timing.
4. **Use delivery evidence before operational claims.** Curated regional frequency
   can support a disclosed response proxy after quality/revision checks, but fast
   FCAS compliance needs appropriate plant measurements and reference trajectories.
   Keep ideal acceptance, partial acceptance and an actual market-simulator study
   separate. Registration parameters cannot be inferred from nameplate alone.
5. **Quantify uncertainty at the right level.** Report paired differences by
   chronological week/month and region; use block bootstrap or another method
   justified by dependence. Five-minute dispatches are not independent samples.
   Predeclare the primary comparison and multiple-comparison handling. Report
   distributions, effect sizes and intervals, not only the best spike week.
6. **Retain failure and sensitivity evidence.** Include terminal marks/horizons,
   degradation, solar availability proxy, ensemble size, reserve energy envelope,
   activation timing and compute cost. No emissions-reduction claim follows from
   trading revenue alone; carbon impact needs an additional justified model.

## Promising method directions, not implemented claims

A small activation-aware planner may be more useful than a larger sequence model:
price reserve by both capacity income and the marginal value of consumed energy.
A next controlled experiment could train an activation/energy-value component on
past observations, then compare it with the current zero-activation nominal
planner. The accounting identity gives a testable target for such an adaptation.
It does not justify replacing future marginal value by a constant without an
ablation.

For a stronger RL contribution, learn a constrained terminal value function from
training-only transitions and use it inside MPC. A piecewise-linear concave value
in stored energy could retain a tractable optimization layer. Compare it against
the common fixed training-median terminal value and an explicit direct-RL baseline
under matched data and compute. Learning terminal value and MPC are established
ideas; novelty would need to be in a justified method or the empirical insight,
not the name of the combination. This direction is a proposed next study, not
code or results already present.

## Paper structure when the evidence is ready

Problem and market contract → known approaches and narrow gap → information and
physics model → frozen methodology → main confirmatory result → factorial failure
analysis → limitations and reproducibility. The course report can present the
current evidence sooner, and a draft can state the bounded chronological and
exploratory findings now. Broader claims require independent confirmation.
No venue or acceptance probability is promised. A supervisor should
review the eventual contribution, authorship and submission plan.

## Internal critical review

- **Novelty challenge:** the application is crowded. A model-fidelity audit and
  negative result alone may be insufficient without broader confirmation or an
  actionable mechanism. This remains unresolved.
- **Methodology challenge:** two short blocks, one seed, synthetic activation and
  a small linear model support a bounded prototype, not an industry-wide claim.
  This blocks a general superiority conclusion, not further implementation.
- **Alternative explanation:** the initial predictor may be stronger than a short
  SPO+ run; selection may correctly reject trained checkpoints. Report this
  outcome rather than relabeling the selected initialization as a DFL gain.
- **Integrity challenge:** every sentence must distinguish primary-source claims,
  executed evidence and proposed work. No full-text read, human reading, independent
  replication, market acceptance or missing historical artifact is fabricated.

Decision: continue the bounded FCAS implementation and report all outcomes;
consider a manuscript only after the listed evidence gaps are addressed. This is
an internal assessment, not an external peer-review verdict.

A complementary scope check makes the limitation concrete: with exact energy
prices but the wrong solar feasible set, fixed-context price SPO+ loss can be
zero while realized marked value is suboptimal. A one-interval test with a full
battery, a 15 MW connection and unexpectedly high solar forces a forecast-based
discharge to displace solar rather than increase export. The proper hindsight
context avoids that discharge. This does not contradict the surrogate bound,
which holds for a common feasible set; it shows why that bound alone does not
establish full-system optimality. Sensitivity to other uncertain inputs is also
not new to the literature (see the 2026 PV–battery DFL paper in the review).

## V3 evidence update

The latest milestone now has a successful isolated-environment replay from the
frozen source, including retraining and reselection, with identical physical and
financial trajectories. A matched FCAS intervention shows that the October
scenario controller's higher total value is not a positive reserve contribution:
its own enabled-minus-disabled value is negative under synthetic stress. A
three-seed, 1/3/12-epoch validation-only optimization probe still selects the ridge
initialization. These strengthen computational credibility and interpretation;
they do not fulfill the broader confirmatory, market-realism or novelty requirements
above. See [V3 synthesis](../../reports/v3_results.md). The next December/March
test periods are locked and remain unevaluated at this milestone.

## Locked December/March evidence update

The V3-locked periods have now been executed without reselection. Controller
rankings reverse: A exceeds B in December, B exceeds A in March. Matched reserve
effects are negative for all four frozen pipelines on both blocks, even without
activation. D improves December price MSE over A yet has lower value under the
same point planner; March's B improves scores and value together. This supports
bounded context dependence, not a universal ranking or a causal claim that better
forecasts cause losses.

Both blocks have zero energy-price intervals at or above AUD 1,000/MWh, so they
do not provide fresh extreme-spike evidence. C remains an initialization fallback
with verified seed equivalence, not a new trained-SPO+ win. The full-cycle/region,
market-fidelity and novelty gaps above remain. See the
[locked evaluation report](../../reports/confirmatory/README.md). The course
presentation can now use these complete audited results while broader paper work
remains a separate objective.


## Latest evidence: June forecast-channel diagnosis (2026-10-26)

The [post-outcome forensics](../../reports/spike_forensics/README.md) show that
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

The [locked reserve validation](../../reports/reserve_validation/README.md) now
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

A [model-based batch RL selector](../../reports/expert_selector/README.md) is now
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

The [controlled refinement](../../reports/advantage_selector/README.md) is complete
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


## V5 diagnostic result and method decision (2026-10-28)

[Evidence](../../reports/expert_opportunity/README.md) now separates physical
choice diversity, marked local score gaps, and one executed hindsight selector.
The library supplies distinct dispatches in 68.32% of sampled July occurrences,
but local shortfalls concentrate heavily and a lower average local shortfall
does not translate to better observed closed-loop value. Greedy hindsight loses
to original joint MPC on all three request paths. This comparator is not an
expert-class ceiling.

A planned extra-backup check finds that the old model's successor maximum adds
no candidate-dependent inventory correction at all 1,512 sampled states. A
post-outcome grid probe confirms many SOC-flat contexts, not universal SOC
independence. This motivates a fixed-policy tail-rollout diagnostic before
V5's proposed cost-sensitive ranker. We have not shown that this flatness
causes the weekly gap, that all experts miss the right action, or that a new
ranking objective will improve performance.

The actual July sample has no configured major-spike observations. Multiple
seeds/request paths remain one market block. Broader chronological evidence and
a contribution beyond established hybrid/cost-sensitive learning are still
required for a paper. [Targeted source checks](../research/v5_assessment.md)
qualify the notes' SPO+ and Chile comparisons; venue planning stays separate.


## Fixed-policy rollout reference (2026-10-28)

The [two-hour rollout diagnostic](../../reports/policy_tail/README.md) answers
the next narrow mechanism question. Applying a common joint-MPC continuation
changes one-step winner sets at 27.61% of sampled occurrences, but only 1.20%
have more than AUD1 shortfall, all at two market origins. One-hour and two-hour
winner sets differ in only 1.40%. Both horizons were fixed before outcomes;
no horizon or learner was selected.

The reference changes the relative local evaluation of frozen models: old FQI
now has smaller mean shortfall than advantage, consistent with their observed
weekly ordering. This illustrates reference-dependent diagnostic conclusions,
not a general theorem or ground-truth learned-Q error. The tail follows a
different policy and conditions on historical future inputs. There is still
no expert-class upper bound, independent-market success, or new algorithm.

Next: test whether material continuation-sensitive opportunities recur across
the previously observed training blocks, before constructing training-only
rollout targets or cost-sensitive ranking. Do not turn these July labels into
training data or relax the reserved August 2025 gate.


## Training-grid recurrence result and selector decision (2026-10-28)

The [training-tail diagnostic](../../reports/training_tail/README.md) repeats
the fixed joint-MPC continuation on 769 eligible origins × nine fixed SOC values
(6,921 states) from the four observed training weeks. It finds 95 material
origins (12.35% raw, 7.36% inverse-probability weighted), 146 material state
occurrences, and 349 state occurrences / 221 origins with disjoint one-step and
two-hour winner sets. The weighted mean shortfall is AUD 0.96; the maximum is
AUD 3,732.59.

The result is strongly regime-dependent. January, February and April have 7,
19 and 6 material origins, with maximum local gaps of AUD 9.65, 23.92 and
14.36. June 2025 has 63 / 252 material origins and 47 / 64 rare origins; 50 of
its 63 material origins are on June 26, so the June count is one clustered
episode at adjacent five-minute origins, not 50 independent events. At the
largest June state, both frozen learners choose a one-step winner in-sample and
have a AUD 3,732.59 two-hour gap.

This is the missing volatile-regime evidence that July could not supply. It
justifies a **bounded** continuation-aware ranking experiment, not a selector
promotion. The nine SOC values are a design grid, not policy-visited states.
Any experiment must train on corrected training labels, keep July as development
evaluation, compare against old FQI, the advantage refinement, the myopic rule
and every fixed expert, and leave August untouched until a frozen gate passes.
Do not train on July or treat the June 26 cluster as a broad independent sample.


## Bounded ranking experiment result (2026-10-29)

[Report](../../reports/rollout_ranker/README.md). A Q24-gap-weighted pairwise
classifier is evaluated against matched weighting/label controls, the prior
selectors and every fixed expert. Four families and all seeds are frozen before
fitting; July is reused development only. Six gate conditions pass, but median
seed-ID-paired difference versus old FQI is −8.13 AUD. Primary marginal median
is 25,499.89 versus fixed joint 25,496.83 and old FQI 25,477.29; those marginal
comparisons do not override the failed paired condition. August stays untouched.

The experiment adds evidence of proxy/trajectory separation: in-sample ranking
fit improves, common visited-state diagnostic gaps can worsen, and observed
weekly value/downside shift modestly. It does not establish a superior trading
algorithm. Record established pairwise cost-sensitive prior art and soft-Borda
limitations. The noJune26 control excludes origin dates, not all historical
information about the episode. Next, consolidate the empirical paper argument
and design independent multi-block confirmation before more model changes.


## Full-episode accounting after broad primary-source review (2026-10-29)

[Twenty-paper section review](../research/deep_review_2026_10_29/README.md)
connects the selector to established rollout/API, cost-sensitive classification,
NMPC terminal costs and adaptive evaluation. The method itself is established
prior art; the empirical research question is when locally improved decision
proxies fail to transfer to constrained weekly control.

[Completed diagnostic](../../reports/signed_advantage/README.md): on each
policy's own saved July occupancy, full remaining-week joint-MPC advantages
reconcile all 27 weekly differences. Averaged across every seed/path, H24 signed
sums versus actual weekly differences are +70.67 versus −2.61 AUD for old FQI,
+60.69 versus −15.70 for advantage FQI, and +10.82 versus +0.13 for the ranker.
These are descriptive means, not the earlier median promotion criterion.
Large signed contributions nearly cancel; local negative terms are not
recoverable oracle revenue. The new result strengthens continuation/objective
mismatch on reused data, without isolating a unique causal learning failure.

Next: eligible calendar-only multi-block mechanism replication, with chronological
training cutoffs and a complete exposure audit before acquisition. Most seasonal
ranges are already exposed; do not promise twelve fresh historical weeks.
The failed ranker gate and sealed August 2025 window remain unchanged.


## Independent panel readiness (2026-10-29)

An outcome-blind 733-record acquisition inventory supports only one currently
available fresh week after excluding prior raw acquisition and sealed August.
The [eight-week calendar panel](../../reports/mechanism_replication/README.md)
is locked. The first acquisition attempt failed on the October 28 daily price
archive (HTTP404), before forecast fitting or policy evaluation. This is a
data-availability record, not a new empirical result. Retry exactly the same
dates when the required archives are available; do not replace or shorten the
week, and do not claim multi-block confirmation from this readiness milestone.


## First fresh calendar replication block (2026-10-29)

The [locked eight-block panel](../../reports/mechanism_replication/README.md)
completed its first block, October 22–28, 2026, after the exact October 28
archives were retried successfully. The failed first attempt is preserved; no
date was substituted and no model was fitted before the retry.

All three frozen selectors underperform joint MPC on equal seed/path means: old
FQI −AUD 20.67, advantage FQI −AUD 29.67, Q24 gap ranker −AUD 68.86. Joint net
value is AUD 37,879.86. The Q24 ranker's small July development advantage
(+AUD 3.05 marginal median) did not transfer; it is the worst learned family
on this fresh week. H=1 and H=12 signed proxies are far more negative than the
full-week result, while H=24 remains closer but not a reliable magnitude.

This is 1/8 blocks and one market week, not panel-level confirmation. Complete
the remaining blocks as they close, report all seed/path results and dependence
caveats, do not promote a selector from this block, and keep August 2025 sealed.


## V6 economic-consistency audit (2026-10-29)

The [economic-consistency audit](../../reports/economic_consistency/README.md)
reconstructed a passive-solar benchmark across 111 saved trajectories. Block-1
joint MPC earned AUD 37,879.88 versus AUD 55,205.62 passive, a −AUD 17,325.74
gap. The waterfall is battery trade −AUD 5,725.91, curtailment −AUD 11,280.60,
reserve activation +AUD 126.11, capacity +AUD 8.19, wear −AUD 957.27 and terminal
+AUD 503.73. Of 221.09 MWh curtailed, 132.93 MWh is headroom and 88.16 MWh is
additional planned curtailment worth AUD 4,948.70. 84.95 MWh of that additional
curtailment occurs when the issued price forecast is negative but realized
prices average AUD 61.80; price-forecast MAE is 28.18 AUD/MWh versus solar
0.82 MW. October is the only negative passive-gap period; July and seasonal
weeks are positive.

This makes the block's largest economic issue a shared forecast/scheduling
problem, not a selector difference. It is post-hoc, one week, and not a causal
fix; passive solar is a benchmark and extra-curtailment value is not guaranteed
profit. A feedback-curtailment experiment would be a new control-information
study. The eight-block replication remains frozen at 1/8; complete it as data
close, then decide separately whether to test feedback or keep the diagnostic
paper framing.


## V7 control-timing counterfactual (2026-10-29)

The [V7 audit](../../reports/control_timing/README.md) holds saved actions and
SOC fixed and changes only curtailment. Contract B (minimum realized headroom)
recovers AUD 4,948.70 and removes 88.16 MWh on block 1, or 28.6% of the
−AUD 17,325.74 passive gap, leaving −AUD 12,377.07. Contract C (curtail all when
the issued price is negative) recovers only AUD 232.03; D (realized-price sign)
equals B on the all-positive week. The remaining gap is battery trade,
headroom-related curtailment, wear and inventory. B can lose in negative-price
weeks; D is a hindsight diagnostic.

The AEMO `REGIONSUM` solar probe finds NSW1 UIGF mean 1,541.37 MW versus a
4.46 MW scaled plant proxy, correlation 0.850, and a variable ratio (0–0.0136).
UIGF is regional, not unit-level availability. No UIGF-based controller is run;
a defensible availability experiment needs unit-level data or an explicit
nameplate/share model.

The result supports a bounded control-information paper claim, not a new
algorithm. A deployable feedback controller or reoptimization under alternative
wear would be a new study. The eight-block replication remains frozen at 1/8;
complete it as data close.
