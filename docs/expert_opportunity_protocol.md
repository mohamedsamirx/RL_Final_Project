# Expert opportunity diagnostic protocol

## Material Passport

- Freeze date: 2026-10-28.
- Role: post-outcome diagnostic on already-observed July development trajectories.
- No learner is fitted or selected; August remains unacquired and untouched.
- Scores are simulator diagnostics, not market estimates or deployment claims.

## Question and scope

This post-outcome diagnostic asks whether the existing four-controller library
offers materially different decisions on states visited by the saved July 2025
FQI policies, and whether the saved FQI or value/advantage scores rank those
choices consistently with narrowly defined marked-return diagnostics. It uses
only the already-observed July development week and frozen selector models. It
does not train, tune, select, or promote a policy, and it does not access the
reserved August window.

The four candidates are `energy_only`, `joint_nominal`, `q_persistence`, and
`fixed_mark`, each re-evaluated at the same decision index and exact SOC. Each
candidate contributes its feasible first action. Controller feasibility
continues to come from the existing MILP or fixed-mark reserve filter and the
shared simulator.

## Fixed state sample

For each saved old-FQI rollout (`fqi_{42,43,44}_iid_{1701,1702,1703}`), sample
all offsets divisible by 12 from 0 through 2014, plus every offset in 0 through
2014 for which the realized current energy price satisfies `abs(RRP) >= 1000`
AUD/MWh or the realized current raise-six price satisfies `RAISE6SECRRP >= 100`
AUD/MWh. The thresholds match the locked selector configuration. Offset 2015
is omitted from continuation diagnostics because its next causal context is
outside the saved week. The same source state may appear on multiple saved
paths; retain each path occurrence with a distinct `sample_id`. Exact planner
queries may be reused by the full cache key `(decision_index, SOC float.hex(),
reserve limit float.hex(), forecast variant)`.

The sample deliberately enriches rare realized-price intervals. Every output
row therefore carries `sample_weight=1.0`; summaries are unweighted descriptions
of this diagnostic sample and must not be presented as estimates of the full
week or as statistically independent replications. The three activation seeds
are reused paths, not independent market weeks.

## Per-state candidate scores

For every sampled state, query all four expert actions from one common state.
Apply every action to the same current observed price, reserve price, solar, and
the activation fraction from that saved FQI path. The realized-request score is
a companion hindsight diagnostic, full marked one-step value:

`current reward_aud + training_terminal_aud_per_mwh * (next_SOC - current_SOC)`.

The training terminal mark is the July controller's existing median of the
first 4032 RRP values. This score uses current realized prices and request
information unavailable at the decision time; it is an ex-post ranking measure,
not a causal policy value or a recoverable-profit estimate.

The primary scientific ranking score is expected-activation one-step marked
value:

`(1-pi) * marked_value(no call) + pi * marked_value(full call)`, with `pi=1/96`.

Both branches use the same current realized market prices and the existing exact
simulator. This score depends on the assumed Bernoulli activation model. It is
still a one-step score with a fixed linear terminal mark, not full-horizon value.

For additional sensitivity, apply the saved same-seed FQI and value/advantage
models at both successor SOC branches with the next causal context. For each
branch, take the model's maximum over the four next expert values and add it to
the current shaped branch reward. Report both the realized-request continuation
and the Bernoulli-weighted continuation. The fitted model already uses 24
Bellman updates; this extra backup is a roughly 25-step model sensitivity, not
the frozen model's original Q estimate, ground truth, or an unbiased value
estimate. Because the saved FQI and value/advantage models predict shaped reward
divided by 100, form each branch target as `shaped_branch_reward_AUD / 100 +
max_next_Q_scaled`, then multiply the composite score by 100 for AUD-equivalent
summaries. Persist full-cash marked values and passive-solar-adjusted shaped
values separately. Persist branch rewards, next SOC, next context, model seed,
current selector score vectors and selected choice, and raw next-action scores
for independent reconstruction.

## Opportunity, ranking, and disagreement quantities

At each state report the best-minus-old-FQI-selected score, best-minus-the
same-seed advantage-selected score, best-minus-`joint_nominal` score, and the
best-minus-worst library span for the realized one-step and expected-activation
scores. Report analogous best-minus-chosen quantities for the frozen-Q
continuation sensitivities. All are local same-state scores; none is sequential
regret or value recoverable by switching for a week.

Report proposal-control disagreement separately from executed physical
disagreement. Proposal controls are grouped by `(charge, discharge, curtail
fraction, reserve)` at absolute tolerance `1e-7`. Executed controls are grouped
by `(charge, discharge, actual curtailed MW, reserve, base export, next SOC
under no call, next SOC under full call)` at the same tolerance. Use first-seen
representative grouping and persist all six pairwise comparisons per state; this
is not transitive clustering. A different curtailment fraction at zero solar is
not by itself a physical dispatch difference.

For the expected-activation local gap and best-minus-joint gap, summarize the
sample's top 1%, 5%, and 10% of states by share of summed local gap. These are
concentration summaries within the rare-enriched diagnostic sample. They do not
show how much weekly value could be recovered.

Predeclared descriptive strata are: `SOC <= 1 MWh`, `SOC >= 19 MWh`,
`abs(current RRP) >= 1000 AUD/MWh`, `current RAISE6SECRRP >= 100 AUD/MWh`, and
the old FQI-selected action has reserve above `1e-7 MW`. Report counts and
realized/expected local-gap summaries for each overlapping stratum.

## Closed-loop hindsight greedy replay

For each of the three saved IID activation paths, start from 10 MWh. At every
interval, query all four experts at the current replay SOC, select the candidate
with the highest realized one-step marked score, execute that action with the
path's current activation request, and advance SOC. Compare its final marked
cash against the four saved fixed-expert trajectories on that same path.
Persist every candidate score and selected action.

This replay uses realized current energy/reserve prices and the current request
when choosing, so it is a request-revealing hindsight greedy benchmark. It does
not use future interval prices, but is not deployable and is not an upper bound
on optimal sequential switching over the expert library. It must be named
`hindsight_greedy`, never an optimal or oracle weekly policy.

## Frozen inputs and outputs

Before computing candidate scores, write `reports/expert_opportunity/spec.json`
with hashes of this protocol; runner/core and existing planner/controller/physics
sources; both selector configs; July market, forecast model, activation paths;
old FQI and advantage models; the nine old FQI trajectories and choice files;
the saved July planning-solver bank; and the four fixed-expert IID trajectories.
Hash `spec.json` in `execution_lock.json`. Preserve all old artifacts.

The diagnostic outputs are `sampling.csv`, `proposals.csv`, `state_gaps.csv`,
`action_equivalence.csv`, `gap_concentration.csv`, `strata_summary.csv`,
`path_summary.csv`, `offset_summary.csv`, three `hindsight_greedy_*` trajectory
and choice files, `replay_summary.csv`, `planning_solver.csv`, `summary.json`,
and a separate verifier's `verification.json`. All identifiers and source/cache
references must allow an auditor to reproduce the summaries without refitting
or evaluating any August data.
