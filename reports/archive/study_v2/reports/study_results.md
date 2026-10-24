# Study results: spike diagnosis and expanded control evaluation

Completed 2026-10-24. Read this alongside the exact model assumptions; these are
simulated economic values, not realized trading profits.

## Main finding

Across **80 non-overlapping held-out days in five chronological blocks**, selected
six-hour ridge MPC has total inventory-adjusted value **AUD 446,292.35**,
versus **AUD 390,931.14** for the rule (difference **AUD +55,361.21**,
**+14.2%**). The tie-controlled persistence comparator has
**AUD 386,870.45**; ridge differs from it by **AUD +59,421.90**.

Selected ridge beats the rule in **5 of 5** blocks. The highest-total fixed
classical comparator in this sample is **Rule**. This is a
retrospective comparison, not a policy chosen using test outcomes.

These totals sum five independently initialized replays; storage carries through
each block with no daily reset. Report all blocks rather than retaining only
favorable weeks. Differences in block duration mean that one month can dominate
the aggregate; paired block results are shown below.

## 1. Why the October pilot failed

The learned battery was empty before 10 of 12 spike intervals. It also charged
at expensive realized prices that were unavailable at decision time. The simple
rule entered the event with ample inventory and discharged at every spike.
Persistence had energy but deferred discharge under flat forecasts. A controlled
check confirms an immediate-discharge plan with exactly the same primary forecast
value as the postponed plan. The new lexicographic comparator prefers earlier
export among equal-value plans. It is included as an additional baseline, while
the original results remain preserved.

This tie rule alone does not cure the original October joint replay. Its net
value is AUD 16,338.87 versus AUD 16,211.28 originally. The main learned-policy
failure in that event therefore cannot be explained away as just a solver tie.
[Detailed diagnosis and issued forecasts](diagnostics/README.md).

## 2. What horizon and terminal treatment changed

The original October validation sweep does not support 'longer is always better'.
For the new evaluation, January validation alone selected a **six-hour horizon**
and **terminal multiplier 1.0**, from a 3x3 grid. The winner's margin over the
runner-up was only about AUD 5.15, so the choice is fragile. These settings were
frozen before all new test runs. Internal planning terminal values and the common
inventory valuation used for scoring are kept separate.

[Initial frozen protocol](../docs/expanded_protocol.md),
[January grid](expanded/selection_grid.csv),
[October validation sensitivity](diagnostics/validation_sensitivity.csv).

## 3. Results on untouched historical test periods

The initial three seasonal weeks contain no >AUD 1,000/MWh prices. Rather than
claiming spike robustness from them, a separately frozen calendar extension added
all of February and all of August. The extension was chosen after observing that
coverage gap, before reading the new months' test prices or profits. It did not
retune the horizon, terminal multiplier, trading thresholds or model design using
those test outcomes. Local forecast alpha still uses only pretest validation.

| Phase | Test blocks | Days | Status |
|---|---|---:|---|
| Initial seasonal study | January 22–28, April 22–28, July 22–28 | 21 | Predeclared in expanded.json |
| Coverage extension | Full February and August | 59 | Separately frozen in full_months.json |

All intervals use fixed AEST ending timestamps, including the final midnight
label. Each block has 14 preceding training days and 7 validation days. Pretest
history can overlap earlier studies' test observations, as in causal walk-forward
fitting; test dates themselves do not overlap. This is historical replay after an
explored October pilot, not a prospective or multi-year evaluation.

### Inventory-adjusted net value, AUD

| Controller | january | february | april | july | august | Total 80 days |
| --- | --- | --- | --- | --- | --- | --- |
| Rule | 24,096.56 | 198,796.60 | 20,783.63 | 32,031.27 | 115,223.09 | 390,931.14 |
| Persistence | 20,952.37 | 187,271.97 | 18,037.40 | 31,461.21 | 103,072.62 | 360,795.57 |
| Persistence + tie rule | 22,119.95 | 207,699.78 | 18,683.61 | 31,885.04 | 106,482.09 | 386,870.45 |
| Previous day | 17,823.72 | 194,145.38 | 20,856.31 | 33,428.16 | 108,068.69 | 374,322.25 |
| Ridge 2 h | 24,690.21 | 234,760.73 | 23,203.27 | 34,084.35 | 123,712.02 | 440,450.59 |
| Ridge 6 h (selected) | 25,236.89 | 236,697.98 | 23,878.52 | 34,427.95 | 126,051.02 | 446,292.35 |
| Hindsight | 34,094.37 | 327,625.17 | 27,588.62 | 43,392.55 | 164,320.37 | 597,021.08 |

Full records include cash, endpoint inventory adjustment, throughput, projections,
solver times, incremental value over passive solar and hindsight regret. Per-step
times exclude batched forecast preparation and the oracle's initial full-window
solve; they are not end-to-end latency claims. All
controllers use the same battery, connection limit, solar replay and scoring
valuation within each block. No reserve earnings enter these five blocks.

### Price coverage

| Window | Days | Negative intervals | Spike intervals >1000 | Min AUD/MWh | Max AUD/MWh |
| --- | --- | --- | --- | --- | --- |
| january | 7 | 203 | 0 | -38.16 | 237.84 |
| february | 28 | 305 | 11 | -82.96 | 20,300.00 |
| april | 7 | 64 | 0 | -3.64 | 124.54 |
| july | 7 | 37 | 0 | -8.77 | 311.91 |
| august | 31 | 207 | 0 | -18.51 | 311.91 |

Negative and spike periods are reported after acquisition, without removing days.
The comparison does not establish performance on all possible spike types.
The rule uses fixed 25th/75th pretest price quantiles; those quantile levels were
not validation-optimized. Its result is a predefined baseline, not the best
possible threshold policy. Validation-tuned rule thresholds are a useful next
baseline check before making stronger superiority claims.

### Where the rule-versus-ridge gap comes from

| Window | Ridge minus rule net AUD | Spike cash difference AUD | Other cash difference AUD | Inventory difference AUD | Ridge minus persistence tie AUD |
| --- | --- | --- | --- | --- | --- |
| january | 1,140.33 | 0.00 | 1,140.33 | 0.00 | 3,116.94 |
| february | 37,901.38 | 18,052.79 | 19,798.53 | 50.05 | 28,998.20 |
| april | 3,094.88 | 0.00 | 3,094.88 | 0.00 | 5,194.91 |
| july | 2,396.68 | 0.00 | 1,757.20 | 639.47 | 2,542.91 |
| august | 10,827.94 | 0.00 | 10,770.07 | 57.87 | 19,568.94 |

Spike and other-interval cash differences plus final inventory difference equal
the net-value difference exactly. This is accounting attribution by realized price,
not proof of a causal effect of the price regime or a guarantee about future spikes.

## Verification

**35 controller/block replays**, **23,040 unique held-out market intervals**,
**161,280 executed controller intervals**,
and **298 unique raw archive hashes** were checked independently.
Every trajectory satisfies battery dynamics, operating modes, connection limits,
no hypothetical reserve earnings, cash accounting and continuous inventory. Daily
inventory-adjusted values telescope to their block totals. Hindsight upper bounds
and frozen source/selection fingerprints pass. The August offline hindsight solve
needed a separately recorded 120-second deadline after the original ten-second
limit was reached; its solver gap and supplemental source fingerprint are audited.
Online-controller settings were unchanged. Data validation rejects missing,
nonfinite and duplicate intervals; no price interpolation was used.

## Interpretation and next experiment

A learned mean forecast can help routine arbitrage and still fail badly around
rare events. A short study containing a favorable or unfavorable event is not
sufficient evidence for universal learning superiority. The strongest next
experiment is joint uncertainty/scenario forecasting with non-anticipative MPC,
compared with the rule, both persistence variants and both ridge variants. That
experiment must use new evaluation blocks and preserve the current benchmark.
A direct SAC policy can then use exactly the same simulator if required by the
course scope; changing physical and market assumptions simultaneously would
obscure the learning comparison.

Solar is scaled dispatched telemetry, not available unconstrained generation.
Reserve delivery/registration remains unvalidated and is excluded here. Degradation
is a simple throughput charge; costs such as capex and market fees are absent.
No emissions reduction, annual return, tail-risk guarantee or statistical-significance
claim is supported. Five test blocks from one year are still a limited sample.

## Review and reproduce

- [Full-month figures](full_months/figures/comparison.png)
- [Full-month cumulative cash](full_months/figures/cumulative_cash.png)
- [Paired block differences](figures/study_differences.png)
- [Initial three-week report](expanded/README.md)
- [Combined metrics](study_metrics.csv), [regimes](study_regimes.csv), [gap attribution](study_attribution.csv)
- [Initial independent audit](expanded/verification.json), [full-month audit](full_months/verification.json)
- [Project instructions](../README.md), [model contract](../docs/formulation.md)

Original pilot outputs and source are preserved under archive/pilot_v1.
