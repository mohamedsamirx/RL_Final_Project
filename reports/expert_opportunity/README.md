# V5 — Expert opportunity and inventory-continuation diagnosis

## Material Passport

Completed study date: 2026-10-28. Protocol: [V5 diagnostic protocol](../../docs/expert_opportunity_protocol.md).
Scope: already-observed July 2025 development week, frozen FQI and advantage
models, hypothetical plant, exogenous prices, accepted R6 capacity and synthetic
activation. No new learner, fresh chronological test, or operational profit claim.
Independent verification is recorded separately in `verification.json`.

## Answer

**The four experts do offer different actions, but improving their one-step
ranking is not yet a justified route to better weekly control. Inventory
continuation is the next issue to resolve.**

At 1,512 same-state occurrences (168 hourly origins × three forest seeds × three
request paths), 1,033 (**68.32%**) have distinct physical expert proposals. Yet the
median best-minus-worst one-step marked-value span is only **AUD 0.0364**; its
mean is 1.0549 and maximum 30.6558. Physical differences alone overstate how often
selecting an expert is financially consequential under this diagnostic score.

| Choice, evaluated on the same old-FQI states | Mean expected marked local shortfall (AUD) | Positive-shortfall occurrences |
|---|---:|---:|
| Old FQI | 0.4580 | 540 / 1,512 |
| Frozen advantage selector | **0.3527** | 357 / 1,512 |
| Original joint expert | 0.7354 | 423 / 1,512 |

The advantage selector has the smaller local shortfall here, despite its worse
previous closed-loop July result. These comparisons use old-FQI states, not the
advantage policy's own state distribution. They do not prove which learner has
better long-horizon rankings. Local shortfalls are not recoverable weekly profit.

The greedy hindsight selector recomputes all expert proposals at its own SOC
every five minutes and knows current realized prices **and the current request**.
Even with this information, it loses to original joint MPC on **all three paths**:

| Full-week controller | Mean marked value across reused request paths (AUD) |
|---|---:|
| Original joint MPC | **25,496.83** |
| Hindsight greedy expert selector | 25,394.00 |
| Persistence expert | 25,283.86 |
| Fixed-mark reserve filter | 25,080.78 |
| Energy-only MPC | 25,011.50 |

Its paired differences from original joint are −144.07, −130.58 and −33.85 AUD;
mean **−102.83**. This is one feasible hindsight comparator, **not an optimal
sequential selector or a weekly upper bound**. It demonstrates that maximizing
these local marked scores need not beat the strongest fixed controller. It does
not establish that every selector over this library must fail.

![Hindsight replay comparison](hindsight_replay_values.png)

## The important continuation finding

In the planned sensitivity analysis, **old FQI's maximum successor Q is exactly
constant across the four expert-induced successor SOCs at all 1,512 sampled
states**, separately in both activation branches. Its extra-backup ranking is
therefore identical to the one-step linear-mark ranking, up to roundoff. This
sensitivity cannot independently resolve inventory opportunity cost in these
comparisons. The advantage continuation differs across candidates at only five
sampled occurrences under the expected branch weighting.

This motivated a separately locked **post-outcome, read-only SOC-grid probe**.
At every sampled successor context, evaluate each frozen seed's four outputs on
the original nine inventory grid values from 0 to 20 MWh. Across 504 seed/context
combinations (168 contexts × three seeds):

| Frozen predictor | Entire nine-point SOC curve exactly flat, all four heads | Largest maximum-Q range across the grid (AUD) |
|---|---:|---:|
| Old FQI | **386 / 504** | 3.6051 |
| Advantage predictor | **405 / 504** | 2.2061 |

Thus flatness is not universal, and it is not evidence the models omit SOC
entirely. The narrower result is that the frozen residual continuation supplies
no candidate-dependent correction for old FQI on these sampled successors.
The original linear inventory potential still contributes to reward and value;
**flat learned residual continuation does not mean inventory is worthless**.
Piecewise-constant tree predictions are a plausible contributor, but no causal
architecture intervention was performed here.

The probe is exploratory and is recorded separately in
`continuation_probe_spec.json`; it was not a prespecified success criterion.

## Where the local shortfalls concentrate

The largest 76 state occurrences (top 5%) account for **95.47%** of the summed
sampled old-FQI local shortfall. They cover only **12 unique time origins**, with
repeated seed/path views, rather than 76 independent events. Low-SOC states
(≤1 MWh) have mean shortfall **2.3395 AUD** versus 0.4580 overall. These are
descriptive associations, not evidence that correcting those decisions recovers
the corresponding summed cash.

July has **no intervals** satisfying the configured extreme-price thresholds:
energy prices range −20.90 to 300.99 AUD/MWh and R6 prices range 0 to 55.50.
Consequently the actual sample is stride-only, despite the protocol's rule to
include all threshold events if present. Empty spike strata provide no evidence
about major-spike behavior. Generic frozen output labels mentioning a
"rare-enriched sample" describe the sampling rule; they do not describe the
realized July sample.

![Opportunity and shortfall distributions](opportunity_distribution.png)

## Design and boundaries

The primary local score is expected current cash plus the existing linear
inventory mark times SOC change, averaging the no-call/full-call branches with
pi=1/96. Every candidate is evaluated at exactly the same current time, SOC,
realized energy/reserve price and solar output. The selected action remains
feasible under the existing robust delivery constraints. Current realized
market inputs make the score a hindsight diagnostic, not a policy feature.

The realized-request companion uses the same synthetic request as the reference
trajectory. The learned-continuation sensitivity adds the frozen same-seed
24-update model's successor maximum to shaped reward, an additional approximate
Bellman backup. Units and the passive-solar subtraction are matched. Neither
continuation assumption is true long-term value.

Actions are compared both as proposals (charge, discharge, curtail fraction,
reserve) and as executed dispatches (including actual curtailment, export and
both branch SOCs), at absolute tolerance 1e−7. First-representative groups and
all six pairwise comparisons are saved separately; tolerance grouping is not
claimed transitive. Different labels alone are not different dispatches.

Sampling is deterministic: every twelfth interval plus all predeclared extreme
price intervals, omitting only the final interval for next-context evaluation.
The outputs retain every seed/path occurrence. No inverse-propensity weights,
confidence intervals, or unbiased weekly gap estimates are claimed. All three
request paths and all model seeds share one market week.

No comparator outside the library was optimized. We therefore cannot measure
opportunity all four experts collectively miss, prove library sufficiency, or
uniquely attribute failure to ranking, state distribution shift or approximation.
See the [interpretation contract](../../docs/research/expert_opportunity_interpretation.md)
and [locked numerical protocol](../../docs/expert_opportunity_protocol.md).

## Verification

Both `verification.json` and `accounting_verification.json` pass. Checks cover
all 6,048 proposal rows and activation-branch physics/cash/model scores; all
18,144 pairwise records and local-gap/strata/concentration identities; all
24,192 greedy candidate actions and 6,048 selected replay transitions; and all
15 fixed/hindsight replay summary rows. The post-hoc probe's 9,072 frozen-model
predictions are recomputed separately. All 84 original input hashes remain
unchanged. Solver certificates have maximum relative gap 9.97607e−7, within 1e−6.
The full test suite passes **127 tests**, including nine new mathematical tests.

## Reproduction and provenance

```bash
PYTHONPATH=src:scripts python scripts/run_expert_opportunity.py
PYTHONPATH=src:scripts python scripts/diagnose_expert_opportunity.py
PYTHONPATH=src:scripts python scripts/verify_expert_opportunity_accounting.py
PYTHONPATH=src:scripts python scripts/verify_expert_opportunity.py
PYTHONPATH=src:scripts python scripts/report_expert_opportunity.py
PYTHONPATH=src:scripts python scripts/verify_expert_opportunity_report.py
PYTHONPATH=src pytest -q
```

The producer and exploratory probe refuse overwrite; reproduce in an isolated
copy with their output directories cleared appropriately. Existing market,
forecast, model and trajectory artifacts are required. Do not rerun previous
report writers in place: they are source-locked inputs. No download is needed.

`spec.json` and `execution_lock.json` precede numerical evaluation and hash 84
inputs. The run saves 6,048 expert proposals, 18,144 pairwise-equivalence records,
three full hindsight trajectories / 6,048 intervals, and 9,088 planning records:
5,515 imported frozen records and 3,573 newly solved records. Imported records
are preserved in the bank, not all necessarily queried by this diagnostic.

The producer's `summary.json` retains its original not-yet-verified creation
status; the separate verifier is the authoritative subsequent audit record.
Audit checks use separate mathematical reconstruction within this project; they
are not external replication or a clean-environment reproduction. Actual early
verifier implementation tracebacks are retained separately from producer results.
The frozen runner retains three harmless Ruff unused import/local warnings;
its exact executed source is preserved rather than silently cleaned after lock.
The accounting verifier also retains six style/unused-local lint findings in
`audit_source_lint.log`; its audited source is preserved. The new tests and
report/probe sources pass their separate lint checks.

## Next experiment

**Does an independent, fixed-policy continuation rollout change the ranking of
the financially important same-state alternatives?**

Evaluate each first expert action followed by the same fixed joint-MPC policy
over a declared short tail, with common historical inputs and matched requests.
Freeze the states, horizon and comparisons before computing those labels. This
would supply an inventory-sensitive continuation comparator independent of the
learner's own predictions. It would still be a historical diagnostic, not a true
weekly oracle. First test whether rankings and continuation effects differ;
only then consider a value-gap-weighted ranking objective.

Do not promote a learner, replace the library, or open the reserved August 2025 test from this result.
The evidence identifies a concrete continuation limitation worth testing, not
a research breakthrough or submission-ready general result.
