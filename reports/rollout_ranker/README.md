# Continuation-label pairwise selector: six conditions pass, promotion fails

## Material Passport

Completed: 2026-10-29. One bounded supervised rollout-policy-improvement study
using existing January/February/April/June 2025 labels and reused July development
data. No price/forecast refit or new market acquisition. All model seeds and
controls are retained. August 2025 remains unacquired. The plant is hypothetical;
prices are exogenous, R6 capacity is assumed accepted, and activation is synthetic.

## Answer

**The new selector slightly exceeds the strongest fixed controller's marginal
median, but does not pass its full predeclared promotion gate. Do not promote it.**

For each learned model, first average the three matched IID request paths; then
report the median across forest seeds 42/43/44. Fixed controllers have one mean
across those paths, with no forest-seed replication:

| Method | July marked value (AUD) | Empirical daily CVaR loss .75 (AUD; lower better) |
|---|---:|---:|
| **Q24 gap-weighted pairwise selector** | **25,499.89** | **6.36** |
| Original joint MPC | 25,496.83 | 19.85 |
| Q24 gap, exclude June26 origins | 25,493.65 | 23.41 |
| Previous FQI | 25,477.29 | 11.43 |
| Q24 IPW-only pairwise control | 25,435.54 | 9.08 |
| Previous advantage FQI | 25,431.04 | 27.08 |
| M1 gap-weighted pairwise control | 25,329.17 | 20.86 |
| Training-selected persistence constant | 25,283.86 | 27.51 |

Primary value is **AUD 3.05 above original joint** and 22.60 above the old-FQI
marginal median. However, the predeclared median of seed-ID-paired differences
against old FQI is **−8.13 AUD**, so the required comparison fails:

| Seed ID | Primary IID mean | Old FQI IID mean | Primary minus old FQI |
|---|---:|---:|---:|
| 42 | 25,521.86 | 25,377.76 | +144.09 |
| 43 | 25,469.16 | 25,477.29 | −8.13 |
| 44 | 25,499.89 | 25,627.61 | −127.73 |

A difference of marginal medians is not a median of paired differences. The
old/new model classes also do not share identical random trees merely because
their numeric seed IDs match: this is the frozen reporting convention, not a
statistical significance claim. No pairing rule, seed or objective was changed
after outcomes. The table exposes the seed dependence rather than selecting
the attractive aggregate.

![All model values](policy_values.png)

## Matched controls and the frozen gate

Six of seven conditions pass:

| Condition | Result |
|---|---|
| Median value above every fixed expert | Pass; +3.05 versus strongest fixed |
| Positive median paired difference versus old FQI | **Fail; −8.13** |
| Positive median paired difference versus advantage FQI | Pass; +38.12 |
| Positive median paired difference versus Q24 IPW-only control | Pass; +64.66 |
| Positive median paired difference versus M1 gap control | Pass; +165.76 |
| At least two seeds exceed training-selected constant | Pass; all three |
| Median daily CVaR loss no worse than training-selected constant | Pass |

The primary's observed return range across seeds is 52.70 AUD, versus old FQI
249.85 and advantage FQI 158.98. Its observed downside is also lower. These are
three seeds on one reused market week and seven daily outcomes per path, not
reliable variance/tail-risk estimates. They do not replace the failed gate.

The origin-date ablation is a diagnostic, not another candidate eligible for
promotion. Primary minus ablation has paired median +4.84 AUD; marginal medians
differ by +6.23. Removing that origin date retains historical lag information
and some cross-midnight tail exposure, so it is not an event-free holdout.

![Predeclared paired comparisons](paired_contrasts.png)

## What was learned, and on which states

The label dataset has **6,921 designed training states at 769 market origins**.
Only **1,211 states** contain Q24 differences large enough to supply pair rows;
other states contribute no non-tied pair example. The primary uses 3,868 pair
rows, the same-label IPW control 3,868, M1 control 3,892, and origin-date-exclusion
control 3,281. Different SOC grid cells and pair rows are not independent events.

June26 contributes **76.25% of primary pair training weight**, despite only
4.46% under IPW-only weights. M1 gap weighting assigns it 79.93%. Gap weighting
therefore emphasizes the large training episode, as intended; that concentration
is a limitation when interpreting generalization to ordinary periods.

The median seed's inverse-inclusion-weighted Q24 shortfall on the training grid
is about **0.1520 AUD**, versus roughly 0.9650 for old FQI. This shows the new
learner fits the revised training comparisons much better. It is in-sample,
not evidence of improved deployable control.

A separate read-only diagnostic evaluates the frozen models on the same
**1,503 old-FQI-visited July reference states**, using saved two-hour fixed-joint
tail labels. No new optimizer queries or July training labels are generated.
Primary seed shortfalls average **0.2647, 0.2741 and 0.2653 AUD**, versus old
FQI's mean over seeds on this same reference dataset of 0.1495. The
reference policies and state distributions differ from the new policies' own
closed-loop trajectories. This is a common-state diagnostic, not true weekly
regret; better training fit does not make every local development metric better.

Soft pairwise preferences have strict three-way cycles at **6.59–8.98%** of
these common July reference occurrences for the primary models. A cycle is
allowed by the aggregation; its presence does not prove it caused a cash loss.
The scoring rule has no global preference-consistency guarantee.

![Training concentration and common reference states](training_support_and_reference_gaps.png)

Actual new-policy visitation is evaluated separately by all 48 full closed-loop
replays. Each chosen expert replans at the policy's actual SOC, with original
constraints/accounting. We do not claim counterfactual Q24 accuracy at every
new-policy-visited state: the local labeled reference above consists of the
older policies' saved states.

## Method

For each training state and unordered expert pair i,j, use the sign of
`Q24_i-Q24_j` as the binary label. Omit gaps at or below AUD 1e−6. Inputs are
the original 33 causal features plus six one-hot pair identifiers. The primary
sample weight is original inverse-inclusion weight times the absolute value
gap, normalized to mean one over retained pairs. IPW addresses the original
rare-origin sampling; it does not correct SOC occupancy or event clustering.

Each family has one 64-tree ExtraTreesClassifier, depth 8, minimum leaf size 16,
max_features=1.0 and one worker. All classifier defaults are recorded. At
inference, score all six pairs and sum each expert's three soft pair scores.
Scores are dimensionless, in [0,3], and sum to six; fixed greedy tie handling
selects the first expert within 1e−9 of the maximum. The legacy q_0…q_3 rollout
columns store these Borda scores, not AUD Q estimates. Cost-weighted classifier
predict_proba values are not calibrated market win probabilities.

The four families isolate Q24 gap weighting, Q24 IPW-only weighting, M1 gap
labels, and Q24 gap weighting without June26 origin-date rows. All use the same
classifier architecture and no tuning. Tree-count matching with prior FQI does
not equate capacity: classification, 39 inputs, pair rows and regression's four
outputs are different tasks. This is an established cost-sensitive pairwise
method family with a simple soft aggregation, not exact Weighted All-Pairs or
a new RL/Bellman algorithm. [Method review](../../docs/research/rollout_ranker_review.md)
acknowledges prior art and the lack of an inherited theorem.

Q24 labels condition on one historical future request path. Only current no-call
and full-call branches are averaged with pi=1/96. Historical future price/solar
are supervision, not policy features. They are not true expected optimal Q.
July contributes no training observations or labels; it remains reused
**development** evidence. The [protocol](../../docs/rollout_ranker_protocol.md)
was frozen before fitting.

## Implementation and numerical audit

The requested preceding-study review found a missing dynamic-code dependency in
its old lock, a range-versus-mean label error, and a generic stratum-interpretation
hazard. Their [resolution and evidence](../training_tail_reaudit_2026_10_29/README.md)
include the full 134,201-node training-tail replay recheck. No underlying
training scores, rankings or model files required correction.

For this experiment, the independent audit passes on its first attempt:

- All **210 final source hashes**, state/label joins and causal feature checks.
- Every pair label, weight, tie filter and excluded origin-date row.
- **12 deterministic forest refits**, with full node/value and parameter equality.
- **48 replays / 96,768 actual-SOC choices and physical accounting intervals**.
- 9,675 planning records, exact seeded-bank reuse and first-use ordering;
  maximum relative gap 9.93468e−7, within 1e−6.
- All seven promotion conditions, including the failure, independently recomputed.
- **150 tests pass**, including the ranker integration/gate tests and the added
  stratum-semantics regression test. New code passes Ruff.

The retrospective audit's temporary passive-manifest write was restored exactly;
see its incident record. Numerical inputs, training arrays, models and executed
code did not change; final lock and exact refit checks pass. These checks are
within-project reconstruction, not external replication or a clean-environment
reproduction. Post-fit ranking diagnostics and figures have separate source
records and do not change selection decisions.

![Value and downside](value_and_downside.png)

## Files and reproduction

Start with `decision.json`, `verification.json`, `family_summary.csv`,
`paired_seed_contrasts.csv`, `pair_support_summary.csv` and
`rank_diagnostic_summary.csv`. Raw training states/pairs, model hashes and full
forest settings, every trajectory/choice/query, and original solver records are
retained. The report and diagnostic scripts read frozen results and fit nothing.

```bash
PYTHONPATH=src:scripts python scripts/run_rollout_ranker.py
PYTHONPATH=src:scripts python scripts/verify_rollout_ranker.py
PYTHONPATH=src:scripts python scripts/analyze_rollout_ranker.py
PYTHONPATH=src:scripts python scripts/report_rollout_ranker.py
PYTHONPATH=src:scripts pytest -q
```

Reproduction needs the saved design_lock and all prior source-locked artifacts,
including historical raw/forecast inputs. Use an isolated copy with a fresh
output directory; preserve the design lock when clearing generated results.
The runner and rank diagnostic refuse overwrite. Do not rerun historical report
writers in place; their outputs are frozen inputs. August acquisition is disabled
for this study, even if a development gate had passed.

## Scientific decision

The revised labels and weighting improve training-target fit and the matched
July controls; the marginal primary median nearly matches fixed joint MPC and
observed downside improves. Seed dependence and the failed old-FQI comparison
prevent promotion. This is another controlled measurement result, not a
submission-ready superiority claim.

Retain the empirical-diagnostics paper framing. The next work should consolidate
which diagnostic quantities track closed-loop behavior and predeclare broader
independent market-block evidence before another architecture is tried. The
reserved August 2025 test remains untouched.
