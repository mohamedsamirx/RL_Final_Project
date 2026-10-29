# Fixed-policy continuation on the observed training weeks

## Material Passport

Study date: 2026-10-28. Scope: reused January, February, April and June 2025
training grids, nine fixed SOC values per included origin, four saved expert
first actions and one common joint-MPC continuation. No model was fitted or
promoted, no new market data were acquired, and August 2025 remains untouched.
The nine SOC values are a design grid, not states visited by a policy.
Independent verification is recorded in `verification.json`.

## Answer

**95 of 769 eligible training origins (12.35% raw, 7.36% inverse-probability weighted) contain at least one SOC state whose one-step winner set loses more than AUD 1 under the two-hour fixed-policy continuation.**

Material origins occur in 4 of 4 blocks (January 2025, February 2025, April 2025, June 2025); the largest count is in June 2025. These are conditional historical scores, not true action values,
weekly recoverable profit, or an upper bound on expert switching. The fixed
joint-MPC tail is a different target from the learned FQI continuation.

- One-step-best and two-hour-best expert sets are disjoint at
  **349 / 6921 state occurrences**
  (5.04%), covering
  **221 / 769 origins**
  (28.74% raw, 25.21% weighted).
- The one-step-best set loses more than AUD 1 at
  **146 / 6921 occurrences**;
  these occur at **95 distinct origins**.
- The mean shortfall is **AUD 9.3425** raw and
  **AUD 0.9569** weighted; the maximum is
  **AUD 3732.5892**.
- The across-expert **range** of the continuation correction `Q24 - M1` has mean
  **AUD 44.0120** raw and
  **AUD 4.8265** weighted. Thus the
  selected action's successor opportunity is not uniformly identical across
  experts; material winner-set losses remain a minority of origins but can be
  very large in rare-price weeks.
- June 2025 contains the volatile regime that July lacked:
  **47 / 64** rare origins and
  **63 / 252** origins overall have a material
  state; its largest local shortfall is **AUD 3732.5892**.
  This is a training-grid diagnostic, not a policy-visited frequency.
- Rare-price origins have weighted material-origin fraction
  **68.12%**, versus
  **6.86%** for other origins.
  The energy-spike subset is **68.66%**.
  These are descriptive strata, not causal effects.

## Per-block counts

| Block | Eligible origins | Rare origins | Energy-spike origins | Material origins | Disjoint origins | Raw mean shortfall | Weighted mean shortfall | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| January 2025 | 169 | 5 | 5 | 7 | 41 | 0.0258 | 0.0265 | 9.6470 |
| February 2025 | 189 | 0 | 0 | 19 | 58 | 0.1000 | 0.1000 | 23.9171 |
| April 2025 | 159 | 0 | 0 | 6 | 32 | 0.0332 | 0.0332 | 14.3572 |
| June 2025 | 252 | 64 | 62 | 63 | 90 | 28.3962 | 3.3456 | 3732.5892 |

Raw pooled means overweight June because it contains more included origins.
The weighted columns use the original inverse inclusion probability: rare
origins weight 1, other origins weight 12. Counts of material origins mean any
SOC at that origin and must not be read as independent market events. June's
material count is highly clustered: **50 of its
63** material origins lie on June 26, so that block is one
extreme episode observed at adjacent five-minute origins, not a large
independent sample.

![Materiality by block](material_by_week.png)

## Distributions and stress strata

![Shortfall and correction distributions](shortfall_distributions.png)

| Stratum | Origins | State occurrences | Weighted material state fraction | Weighted mean shortfall |
|---|---:|---:|---:|---:|
| all_origins | 769 | 6921 | 0.0109 | 0.9569 |
| rare_price_origin | 69 | 621 | 0.1353 | 102.9094 |
| nonrare_price_origin | 700 | 6300 | 0.0098 | 0.1195 |
| energy_spike_origin | 67 | 603 | 0.1376 | 105.9707 |
| low_soc_le_1_mwh | 769 | 2307 | 0.0176 | 2.4991 |
| high_soc_ge_19_mwh | 769 | 2307 | 0.0067 | 0.2805 |
| distinct_first_controls | 546 | 1218 | 0.0653 | 5.7522 |

Low-SOC states have weighted mean shortfall
**AUD 2.4991**, versus
**AUD 0.2805** at high SOC. States with
distinct first controls have weighted mean shortfall
**AUD 5.7522**. These associations are
descriptive; they are not evidence that acting on them improves a weekly policy.

![Price context and materiality](price_and_shortfall.png)

## Learner gaps are in-sample

The training states are exactly the states used to fit the frozen FQI and
advantage models. The gaps below are therefore **in-sample** at those states,
not validation or independent evidence. They are reported only to describe the
labels available to a future selector.

| Model | Seed | Raw mean gap | Weighted mean gap | Max gap | Gaps > AUD 1 | Origins with any gap > AUD 1 |
|---|---:|---:|---:|---:|---:|---:|
| fqi | 42 | 9.0648 | 0.9650 | 3732.5892 | 150 | 104 |
| fqi | 43 | 9.3402 | 0.9931 | 3732.5892 | 152 | 103 |
| fqi | 44 | 8.7402 | 0.9378 | 3732.5892 | 157 | 108 |
| adv | 42 | 8.1194 | 0.9168 | 3732.5892 | 160 | 112 |
| adv | 43 | 8.5305 | 0.9153 | 3732.5892 | 156 | 108 |
| adv | 44 | 9.5075 | 1.0291 | 3732.5892 | 170 | 115 |

Both families are evaluated in-sample at the same fixed training states. The
largest old-FQI seed gap is **AUD 3732.5892**;
the largest advantage-family gap is
**AUD 3732.5892**. The global maximum
for both families is the same June 26 16:45 state, where the frozen argmax
chooses a one-step winner. This is consistent with the previously measured flat
learned continuation, but it is an in-sample diagnostic, not a validation error
or a weekly loss.

![Learner gaps](learner_gaps.png)

## Largest material origins

The table lists the 12 largest of 95 material origins by their largest SOC shortfall. It is descriptive and was not used to select a policy or a horizon.

| Block | Origin timestamp (NSW) | RRP AUD/MWh | R6 AUD/MW | Largest shortfall | Material SOC states | Energy spike | Rare origin |
|---|---|---:|---:|---:|---:|---|---|
| June 2025 | 2025-06-26 16:45:00+10:00 | 1063.66 | 0.39 | 3732.5892 | 9 | yes | yes |
| June 2025 | 2025-06-26 16:55:00+10:00 | 3783.81 | 0.39 | 2788.7567 | 2 | yes | yes |
| June 2025 | 2025-06-26 17:35:00+10:00 | 3829.86 | 4.85 | 2768.0345 | 2 | yes | yes |
| June 2025 | 2025-06-26 17:15:00+10:00 | 3931.72 | 0.39 | 2737.3595 | 2 | yes | yes |
| June 2025 | 2025-06-26 17:05:00+10:00 | 3938.18 | 0.86 | 2736.5467 | 2 | yes | yes |
| June 2025 | 2025-06-26 17:20:00+10:00 | 4099.30 | 4.85 | 2681.9694 | 2 | yes | yes |
| June 2025 | 2025-06-26 18:35:00+10:00 | 4030.82 | 49.52 | 2229.1259 | 2 | yes | yes |
| June 2025 | 2025-06-26 20:05:00+10:00 | 11092.22 | 4.89 | 1462.2434 | 3 | yes | yes |
| June 2025 | 2025-06-26 17:55:00+10:00 | 9955.15 | 97.99 | 1078.4752 | 2 | yes | yes |
| June 2025 | 2025-06-26 07:20:00+10:00 | 1048.35 | 7.32 | 946.4597 | 3 | yes | yes |
| June 2025 | 2025-06-26 17:45:00+10:00 | 9452.19 | 97.99 | 905.4210 | 2 | yes | yes |
| June 2025 | 2025-06-26 20:40:00+10:00 | 14488.96 | 10.00 | 900.5884 | 1 | yes | yes |

## Design and boundaries

The eligible population is **769 origins x 9 SOC values =
6921 states**, drawn from four already-observed training weeks.
Each expert first action is executed under zero and full current activation,
weighted **95/96** and **1/96**. The next 23 intervals use the frozen
`joint_nominal` MPC with original issued forecasts, reserve limit 4 MW, realized
market inputs and the saved IID request path **1701**. The 12-interval score is
the first 12 intervals of the same trace, with its own endpoint mark. The total
score is simulator cash plus the existing training-window median inventory mark
times endpoint-minus-initial SOC.

Tie tolerance is AUD 1e-6. Winner sets contain every expert within tolerance of
the maximum. The one-step winner set is given its best two-hour member before
the shortfall is measured; a shortfall above AUD 1 is the predeclared material
threshold. These choices favor the one-step ranking, so the material count is
not inflated by arbitrary argmax labels.

The future request path is a conditioned historical draw, not an expectation
over future activation or market uncertainty. The tail policy does not know
future realized inputs. The analysis includes all eligible origins, not only
states visited by the learner, and does not compare raw rates with July's
trajectory-sampled diagnostic.

## Verification and provenance

The independent audit reconstructs every included origin and all nine SOC
values, every candidate, all 55,368 current-branch outcomes,
every memoized suffix node, exact planner-cache first uses, and all ranking
gaps. It also checks the original solver-bank prefix and every new solver
certificate. The audit records **134,201** unique suffix
nodes, **135,737** solver rows
(**110,443** new), and a maximum relative solver gap
of **9.999169e-07**, within the 1e-6 limit. Source hashes are frozen
before outcomes in `spec.json` and `execution_lock.json`. The producer refuses
overwrite. See `verification.json` for full counts and checks. The complete
suite passes **142 tests**, including six new training-tail weighting and
origin-aggregation tests. An initial verifier implementation traceback is
retained in `audit_failure_01.log`; it was an audit-side argument-ordering bug,
not a producer result, and no numerical output changed.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/run_training_tail.py
PYTHONPATH=src:scripts python scripts/verify_training_tail.py
PYTHONPATH=src:scripts python scripts/analyze_training_tail.py
PYTHONPATH=src:scripts python scripts/report_training_tail.py
PYTHONPATH=src:scripts python scripts/verify_training_tail_report.py
PYTHONPATH=src:scripts pytest -q
```

Use an isolated copy with an empty `reports/training_tail` directory. The
producer, analysis and report writers refuse overwrite. Existing market,
forecast, model and training artifacts are source-locked inputs; no download is
required.

## Scientific decision

The training data contain material continuation-sensitive labels in every
block, but the opportunity is strongly regime-dependent: ordinary weeks have
6–19 material origins with maximum local gaps of AUD 9.6–23.9, while June's
rare-price week has 63 material origins and a maximum of AUD 3,732.6. This is a
stronger basis for a bounded selector experiment than July alone, but it is
not evidence that a selector would improve a weekly policy.

A next experiment would be justified only with a new predeclared design:

- train on the existing counterfactual training states with the fixed-joint
  continuation scores as labels, not the old flat FQI targets;
- compare a value-gap-weighted ranking objective with old FQI, the advantage
  refinement, the one-step myopic rule and every fixed expert;
- keep July as development evaluation only; do not train on it or treat it as an
  independent test;
- evaluate on policy-visited development states as well as the fixed SOC grid,
  because the grid is not a visitation distribution;
- report seed/path variation and downside, not only the mean;
- keep the August 2025 test unacquired until a frozen promotion gate passes.

This study does not promote a learner, select a horizon, or establish a
recoverable weekly improvement.


## Additional implementation review — 2026-10-29

The [implementation audit](../../docs/research/training_tail_implementation_audit_2026_10_29.md)
checks code and provenance beyond headline results. A missing dynamic model-code
dependency in the original lock is retrospectively anchored to its prior lock
and Git commit; no actual drift was found. The range-versus-mean wording above
is corrected in this README and its generator, with numerical tables unchanged.
The historical report verification is retained in the dated re-audit folder.

The generic origin-materiality field for a state-specific stratum describes
materiality anywhere on the origin's full SOC grid. It must not be interpreted
as materiality within a low/high-SOC subset. Separate explicit within-stratum
fractions are provided in the dated re-audit CSV; original rare/nonrare headline
fractions are unaffected. These corrections do not retroactively extend the
original pre-execution lock.
