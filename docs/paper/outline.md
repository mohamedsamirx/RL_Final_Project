# Paper working outline

## Material Passport

Phase: paper structure, research in progress. Working language: English.
Format: empirical methods/case-study paper, approximately 3,500–4,000 words before
references and appendices. No target venue, submission, peer review, authorship
list or publication readiness is asserted. This outline uses existing results
and the new exploratory mechanism study; it must not present the latter as a
new independent holdout. Mathematical detail is in `method_decomposition.md`.

Working title: **Separating Forecast, Constraint and Risk Effects in
Solar–Battery Model Predictive Control**.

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

## What remains before a submission-ready paper

The mechanism, matched coordinate/gradient and first inventory-filter audits are
complete. The latter adds previously unprocessed February/June 2025 historical
holdouts, with explicit retrospective/global-design limitations. Next, investigate
reserve-induced energy scheduling on spike intervals, compare stronger planning
baselines with a justified information structure, and lock further independent
regions/dates before any new method confirmation. Assess novelty against a broader literature
set. The present work supports a research draft;
it does not yet establish a publication claim or justify inventing a new algorithm.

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
July extreme-price strata. The next fixed-policy-continuation experiment is
proposed, not a result or a new algorithm.


## Fixed-policy continuation evidence (2026-10-28)

Use [the continuation report](../../reports/policy_tail/README.md) to show that
local model comparisons depend on the continuation reference. Keep the primary
24-interval result and prespecified 12-interval prefix together; report winner
sets with numerical ties and the economically material AUD1 threshold. The
18 material occurrences represent two origins, not 18 market events. The
post-outcome representative examples reconstruct saved traces and add no new
simulations. This remains a diagnostic contribution without a new policy,
causal attribution of weekly loss, or independent generalization evidence.
