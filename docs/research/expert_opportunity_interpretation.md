# Interpreting expert opportunity without an oracle claim

## Material Passport

Study date: 2026-10-28. Scope: V5 descriptive analysis on observed July development
states and frozen learners. This document defines interpretation before new
numerical results. It does not establish a new learning algorithm.

## Controlled comparison

At fixed time t and inventory e, every expert supplies a first action. Execute
each under the same actual current price and solar output, separately with no
activation and full activation. Let cash be C, next inventory e', and let m be
the already-frozen training inventory mark. The primary diagnostic score is

    J_mark(t,e,a) = E_alpha[C(t,e,a,alpha) + m*(e'(t,e,a,alpha)-e)],

where alpha is Bernoulli with the original pi=1/96. Current actual prices/solar
are hindsight evaluation inputs, not learner observations. All alternatives use
the same t/e and branch weights. The realized-request companion score replaces
that expectation with the reference trajectory's observed synthetic request.

Three gaps answer different local questions:

- max J_mark minus min J_mark: how widely the available experts differ.
- max J_mark minus J_mark(original joint): local opportunity over joint MPC.
- max J_mark minus J_mark(learner choice): local ranking shortfall.

A zero spread means no opportunity *under this score at this state*. It does
not prove that the action library is adequate or inadequate over a week. All
experts may share an important error that a fifth feasible action could avoid.
Without a comparator outside the library, that missing opportunity is unmeasured.

## Continuation sensitivity

A companion score adds the frozen learner's next-state maximum Q to shaped
one-step reward, using each candidate's next inventory and the same next causal
context. It is another approximate Bellman backup beyond the existing 24-update
learner, not an independent estimate of true action value. Agreement with its
own rankings cannot validate that learner; disagreement between marks and this
score warns that the bottleneck attribution depends on inventory valuation.

Both scores preserve the original training inventory potential. A mark is a
controlled assumption, not a true future marginal value. A better local score
can cause a worse future state distribution.

## Sequential interpretation

A greedy hindsight selector can be executed at its own successive inventories,
with all expert proposals recomputed each interval. That establishes the
feasibility and accounting of one comparator. It does not optimize subsequent
choices and may perform worse than fixed MPC despite knowing current realized
prices and activation. It is not an upper bound on the expert policy class.

Local shortfalls on a learner trajectory cannot be added and called recoverable
weekly profit: replacing one action changes later inventories, proposals and
payoffs. Even a large hindsight shortfall may require unavailable information.
This study does not identify a unique causal split between function approximation,
state distribution shift, and inadequate expert actions.

## Sampling and uncertainty

Systematic hourly origins plus all intervals satisfying pre-existing spike
thresholds deliberately enrich informative situations. They are not a probability
sample, so no inverse-propensity correction or unbiased July totals are claimed.
Report counts, per-trajectory summaries, and spike/nonspike or SOC strata. Seed
and activation-path repetitions are repeated views of one market week, not nine
independent market periods. No confidence interval from those repetitions is
an independent-market uncertainty interval.

August remains unacquired. Any subsequent learner needs its own frozen training
objective and promotion/evaluation contract; these diagnostics do not relax the
previous failed gates.
