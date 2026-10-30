# Paper working outline

## Material Passport

Phase: paper structure, research in progress. Working language: English.
Format: empirical methods/case-study paper, approximately 3,500–4,000 words before
references and appendices. No target venue, submission, peer review, authorship
list or publication readiness is asserted. This outline uses existing results
and the new exploratory mechanism study; it must not present the latter as a
new independent holdout. Mathematical detail is in `method_decomposition.md`.
A working manuscript is in [`draft.md`](draft.md); the calendar replication there
is explicitly 1/8 blocks.

Working title: **Separating Forecast, Constraint and Risk Effects in
Solar–Battery Model Predictive Control**.

Alternate diagnostic framing: **When Local Action Values Are Flat: Forecast,
Reserve and Expert-Selection Diagnostics for Solar–Battery Bidding**.

## Proposed structure and evidence

| Section | Approx. words | Purpose and evidence |
|---|---:|---|
| Abstract | 180 | State the decision problem, matched design and bounded findings; cite exact study scope rather than a universal winner. |
| 1. Introduction | 450 | Motivate the gap between forecast scores, reserve access and closed-loop value. Give three concrete questions and avoid claiming scenario MPC or SPO+ is new. |
| 2. Related work | 400 | Position Li's bidding/solar papers, Kumar's recourse MPC, SPO+, CVaR and the recent 2026 multi-market and static-CVaR work. Distinguish what each actually models. |
| 3. System and learning methods | 650 | Define observed state, hypothetical co-location, shared connection, accepted reserve assumption, synthetic activation, learned ridge/ECC, common-plan MILP and terminal mark. Explain where learning enters without calling it direct RL. |
| 4. Decision-relevant information and interventions | 650 | Give the model-specific sufficient-statistic proposition, deterministic-CVaR alias, two-factor coefficient/envelope design and separate CVaR contrast. Describe numerical ties and the difference between feedback and within-horizon recourse. |
| 5. Experiments and results | 800 | Separate prior locked evaluation from new exploratory mechanisms; show all cells and paired ledger differences. Include the negative SPO+ result and training-only clipping diagnosis. Use source CSVs, not screenshots as evidence. |
| 6. Discussion and limitations | 500 | Explain which mechanisms were isolated, which were not, and why results do not establish actual reserve acceptance, extreme-event protection, episode-CVaR optimality or a general method ranking. |
| 7. Conclusion | 150 | One bounded empirical answer and the next independent test; no invented commercial or environmental impact. |

## Planned figures and tables

1. Exact model/information structure: first action committed, common future plan,
   realized execution and feedback; label forecast uncertainty and synthetic calls.
2. Locked December/March results, with period lengths explicit and A/B comparison.
3. V4 mechanism contrasts with all signed components and interaction.
4. Training-only reserve clipping and masked-gradient norms, with diagnostic
   sampling scope and initialization alias disclosed.
5. Expert opportunity and continuation: action diversity, local marked
   shortfall, and the training-grid regime contrast (ordinary weeks vs the
   clustered June 26 episode). Label the nine-SOC grid as non-policy-visited.

Tables: system/assumptions; full method and forecast-information matrix; complete
results by block/condition; source/verification and claim-scope map in appendix.

## Claim map

- **Forecast score and value can disagree in this experiment:** December A/D
  same-planner comparison; not a causal assertion about all forecast improvements.
- **Higher total value does not identify a reserve benefit:** matched enabled/off
  interventions; not a theorem that market access is economically harmful.
- **Common-plan zero-risk scenarios admit a moment/envelope reduction:** algebra
  plus independent solver comparisons; not a novel general stochastic-control result.
- **Mechanism contributions depend on period and objective:** use V4 contrasts,
  conditional on observed windows; no independent five-minute significance test.
- **SPO+ remains negative and clipping suppresses some gradients:** prior
  validation selection plus the new training-only probe; no causal repair claim.
- **Local expert rankings are continuation-dependent:** fixed-tail winner sets
  differ from one-step sets, and material losses are sparse in ordinary July but
  recur and become large in June's rare-price training episode. The nine SOC
  values are a design grid, not a policy visitation distribution; the June count
  is clustered on June 26 and is not 50 independent events.
- **A fresh calendar block reverses the development ordering:** on October
  22–28, 2026, old FQI, advantage FQI and the Q24 ranker all trail joint MPC by
  −AUD 20.67, −29.67 and −68.86; the ranker with a small July advantage is worst.
  This is 1/8 blocks and one week, not panel-level confirmation.
- **The block's largest gap is versus passive solar:** −AUD 17,325.74 for joint
  MPC, dominated by curtailment; 88.16 MWh of additional planned curtailment is
  worth AUD 4,948.70 at actual prices and clusters where the issued price
  forecast is negative but realized prices are positive. Post-hoc and not a
  recoverable-profit claim; July and seasonal weeks beat passive.

## What remains before a submission-ready paper

The mechanism, matched coordinate/gradient, inventory-filter, expert-opportunity,
fixed-continuation, signed-advantage and economic-consistency audits are
complete. The continuation study adds previously unprocessed February/June 2025
historical holdouts and shows that continuation-sensitive labels recur in the
training blocks but are concentrated in June's rare-price episode. A predeclared
Q24 gap-weighted ranking experiment passed six of seven gate conditions but
failed the paired old-FQI comparison, so it was not promoted. The first fresh
calendar replica (1/8 blocks) is complete: all three selectors underperform
joint MPC, with the Q24 ranker worst. The V6 audit shows the block's largest gap
is versus passive solar and is dominated by additional curtailment when price
forecasts are negative but realized prices are positive.

Next, complete the eight-block panel as data close, without early acquisition or
outcome-dependent replacement; keep August sealed. V7 shows a realized-headroom
feedback contract recovers 28.6% of the block-1 passive gap but leaves most of
it; a deployable feedback controller or reoptimization under alternative wear
would be a new control-information/optimization study, not a silent addition to
the frozen controller comparison. Strengthen the planning baselines, narrow the
manuscript to one central diagnostic claim, and assess novelty against a broader
literature set. The present work supports a research draft; it does not yet
establish a publication claim or justify inventing a new algorithm.

## Training intervention evidence now available

The [completed matched intervention](../../reports/spo_intervention/README.md)
adds a tightly controlled optimization result to Section 5. Twenty-four fits share
the same forward predictor/initialization and oracle budget. The selected
physical-coordinate straight-through candidate at .001 gains AUD 37.68 (0.174%)
over init on reused validation, while physical/exact clip at .001 gains AUD 33.96.
Paired mask effects change sign across seeds; all training-scaled candidates
underperform init in this grid. These facts do not establish a substantive new
controller or independent generalization.

The paper can now explain the clipping diagnosis without equating it to a proven
failure cause. It should credit established STE/scaling ideas and identify the
coordinate intervention as output-wise Adam preconditioning. Further method work
can separate price forecasting from inventory-dependent reserve opportunity-cost
valuation, as proposed in the [new primary-source review](../research/spo_intervention_review.md).

## First inventory-value hypothesis evaluated

The [inventory-value study](../../reports/inventory_value/README.md) completes
66 actual trajectories on two previously unprocessed historical weeks, with
matched context x curve-shape controls and three engineering activation paths.
Context improves held-out curve MSE but changes value versus the mean curve by
only +AUD 0.76 in February and −AUD 27.59 in June. Nonlinear shape adds little
beyond a contextual scalar in this family. This is not a successful general
inventory-value controller claim.

The large June contextual-curve versus nominal-joint gap is mostly a planner-class
change: energy-only already captures most of it. A zero-call ledger isolates a
−AUD 6,502.56 joint-versus-energy-only loss, dominated by battery schedule cash
on spike intervals. Activation consumption cannot cause that zero-call loss.
These are stronger controlled diagnostic findings for Section 5; they shift the
next question toward energy-scheduling/forecast coupling rather than assuming a
better reserve-value predictor alone solves the problem.

The implemented learner affects a first-action reserve filter, while the energy
MPC retains its fixed terminal mark. Learned continuation inside a joint planner,
real market clearing and a stronger activation-aware baseline remain distinct
unimplemented studies. The [primary-source review](../research/inventory_value_review.md)
credits existing opportunity-value learning and SOC-bid methods.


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


## V5 evidence to include (2026-10-28)

Add a diagnostic section distinguishing same-state action diversity, local
marked opportunity, and feasible hindsight-greedy trajectory value. Include
[the V5 tables and figures](../../reports/expert_opportunity/README.md), especially
the counterexample that a smaller local shortfall can accompany worse weekly
control, and the frozen successor-value flatness check. Label the SOC-grid
probe post-outcome exploratory. Do not label greedy switching an oracle ceiling
or local gap sums recoverable profit. Do not infer spike behavior from empty
July extreme-price strata. The fixed-policy-continuation experiment is reported
in the next section; it remains a diagnostic, not a new algorithm.


## Fixed-policy continuation evidence (2026-10-28)

Use [the continuation report](../../reports/policy_tail/README.md) to show that
local model comparisons depend on the continuation reference. Keep the primary
24-interval result and prespecified 12-interval prefix together; report winner
sets with numerical ties and the economically material AUD1 threshold. The
18 material occurrences represent two origins, not 18 market events. The
post-outcome representative examples reconstruct saved traces and add no new
simulations. This remains a diagnostic contribution without a new policy,
causal attribution of weekly loss, or independent generalization evidence.


## Training-grid continuation evidence (2026-10-28)

The [training-tail study](../../reports/training_tail/README.md) repeats the
fixed joint-MPC continuation on 769 eligible origins × nine fixed SOC values
(6,921 states) from January, February, April and June 2025. It finds 95 material
origins (12.35% raw, 7.36% inverse-probability weighted), 146 material state
occurrences, and 349 state occurrences / 221 origins with disjoint one-step and
two-hour winner sets. The weighted mean shortfall is AUD 0.96; the maximum is
AUD 3,732.59.

Use the regime contrast, not only the pooled mean:

- January, February and April have 7, 19 and 6 material origins, with maximum
  local gaps of AUD 9.65, 23.92 and 14.36.
- June 2025 has 63 / 252 material origins and 47 / 64 rare origins. The largest
  gaps are at the June 26 evening spike.
- 50 of June's 63 material origins are on June 26, so the June count is one
  clustered episode at adjacent five-minute origins, not 50 independent events.
- At the largest June state, both frozen learners choose a one-step winner
  in-sample and have a AUD 3,732.59 two-hour gap. This is consistent with V5's
  flat learned continuation, but it is not a validation result.

The nine SOC values are a fixed design grid, not policy-visited states. The
study supports a bounded continuation-aware ranking experiment; it does not
promote a selector, establish a recoverable weekly improvement, or open August.


## Rollout-label learner evidence (2026-10-29)

Use [the paired-ranking study](../../reports/rollout_ranker/README.md) as the
final bounded learner intervention in the current narrative. Include same-class
IPW and myopic controls, June-origin-date sensitivity, all model seeds, weekly
value and descriptive downside. State six-of-seven gate result, the distinction
between marginal medians and paired seed-ID differences, and the lack of an
independent market test. Show the training-weight concentration and common
visited-state local diagnostics together with actual closed-loop values.

The [implementation re-audit](../../reports/training_tail_reaudit_2026_10_29/README.md)
resolves a provenance omission and misleading range/stratum terminology. It
strengthens reproducibility, not algorithmic novelty. Retain empirical diagnostic
framing; the new classifier is supervised rollout-policy improvement.


## First calendar replication evidence (2026-10-29)

The [locked eight-block replication](../../reports/mechanism_replication/README.md)
has completed **1/8** blocks: October 22–28, 2026, a fresh market week acquired
after an initial archive failure was retried without date substitution. All
three frozen selectors underperform joint MPC by equal seed/path mean:

| Family | Mean difference vs joint (AUD) | Seed-mean range |
|---|---:|---:|
| Old FQI | −20.67 | [−20.88, −20.42] |
| Advantage FQI | −29.67 | [−29.67, −29.66] |
| Q24 gap ranker | −68.86 | [−95.21, −30.77] |

Joint net value is AUD 37,879.86. The Q24 ranker's small July development
advantage (+AUD 3.05 marginal median) did not transfer; it is the worst family
on this fresh week. Its training weight was concentrated on June 26 (76.25% of
primary pair training weight), so this is consistent with episode overfitting,
though one block cannot identify the cause. The H=1 signed proxy is about
−AUD 300, H=12 about −AUD 100, and H=24 −AUD 43 to −74, while the full-week
differences are −AUD 20 to −69. Post-hoc, the block loss is concentrated on the
final day, October 28; the week has no energy-price interval above
AUD 1,000/MWh, so this is an ordinary-price failure, not a spike. This is one
block, not panel confirmation; do not promote a selector, select a day, or
infer a stable ranking. The failed first acquisition is preserved and the block
count is 1/8; August remains sealed.


## V6 economic-consistency audit (2026-10-29)

The [audit](../../reports/economic_consistency/README.md) reconstructs a passive
solar benchmark and a waterfall for 111 saved trajectories across the fresh
block, July 2025, reserve-validation weeks and 2026 seasonal weeks. Block 1's
joint controller earned AUD 37,879.88 versus AUD 55,205.62 passive, a gap of
−AUD 17,325.74. Battery trade is −AUD 5,725.91; curtailment −AUD 11,280.60;
reserve activation +AUD 126.11; capacity +AUD 8.19; wear −AUD 957.27; terminal
+AUD 503.73.

Of 221.09 MWh curtailed, 132.93 MWh is connection headroom and 88.16 MWh is
additional planned curtailment; the latter is worth AUD 4,948.70 at actual
prices. 84.95 MWh / AUD 4,716.67 occurs where the issued price forecast is
negative but actual prices average AUD 61.80. Price-forecast MAE is 28.18
AUD/MWh versus solar-forecast MAE 0.82 MW. October is the only period/method
mean with a negative passive gap; July and seasonal weeks are positive. Cycling
is 23.93 equivalent full cycles/week; higher wear widens the gap but does not
cause it.

Use this as a post-hoc diagnostic, not a policy result: passive solar is a
benchmark, extra-curtailment value is not guaranteed profit, and the forecast
association is not causal. It explains why the selector differences (AUD 20–69)
are not the largest economic issue in that week.


## V7 control-timing and solar-signal evidence (2026-10-29)

The [V7 counterfactual](../../reports/control_timing/README.md) holds saved
battery actions, reserve, SOC and terminal marks fixed and changes only the
curtailment decision. A is production; B is minimum realized connection
headroom; C curtails all solar when the issued current price is negative; D uses
the realized price sign as a hindsight diagnostic.

On block 1, B recovers AUD 4,948.70 and removes 88.16 MWh, which is 28.6% of the
joint controller's −AUD 17,325.74 passive gap, leaving −AUD 12,377.07. C recovers
only AUD 232.03; D equals B on the all-positive-price week. The remaining gap is
battery trade, headroom-related curtailment, wear and inventory. Cross-period,
B can lose value when realized prices are negative; D avoids that by using the
realized sign. B is a different control-information contract, not a bug fix; C/D
are not deployable policies.

The solar probe extracts NSW1 `SS_SOLAR_UIGF`, `SS_SOLAR_AVAILABILITY` and
`SS_SOLAR_CLEAREDMW` from DispatchIS `REGIONSUM`. Mean UIGF is 1,541.37 MW
versus a 4.46 MW scaled plant proxy; correlation 0.850; the plant/UIGF ratio
ranges 0–0.0136. This is a regional aggregate, not unit-level NYNGAN1
availability. No UIGF-based controller is run; a defensible second experiment
needs unit-level availability or an explicit nameplate/share model.
