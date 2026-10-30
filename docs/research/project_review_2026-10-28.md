# Project review — V1 through V5 and the continuation diagnostic

## Material Passport

Review date: 2026-10-28. Reviewed repository state: `09f71de`, with the
training-tail milestone completed as `1fad479`. This is an internal scientific
and engineering review, not external peer review. No numerical result was
changed and no August 2025 data were accessed.

Verdict: **the project is technically credible and unusually well audited, but
its current contribution is a set of bounded negative and diagnostic results,
not a demonstrated superior algorithm.** That is a defensible course project and
a possible empirical paper. It is not yet a method paper.

## Milestone ledger

| Milestone | Question | Main executed result | What it supports |
|---|---|---|---|
| V1 pilot | Can a forecast-plus-MILP controller operate a solar–battery plant on real NEM data? | A simple price-threshold rule beat the first forecast MPC controllers on four October days; ridge beat the classical forecast baselines. | The simulator, accounting, and data pipeline work; spike timing dominates value. |
| V2 expanded | Does the pilot result survive seasonal holdouts and a stronger controller? | Validation-selected ridge totalled AUD 83,543 versus AUD 76,911 for the rule over three seven-day 2026 test weeks. No test week contained a >AUD 1,000/MWh interval. | Ordinary-regime value can improve without establishing spike robustness. |
| V2 uncertainty | Does calibrated scenario/CVaR MPC improve on point MPC? | On 28 new days, scenario risk MPC totalled AUD 92,215 versus AUD 90,235 for point MPC; the CVaR penalty added only AUD 444 and the worst single day worsened. | Most of the gain came from scenario means, not risk aversion; interval coverage was weak and later corrected. |
| V3 reproduction and FCAS | Are the FCAS results reproducible, and does reserve access add value? | A clean isolated replay matched 24 runs / 72,576 intervals. Under matched stress, point MPC gained AUD 388 from reserve access, while scenario MPC lost AUD 162. Three SPO+ seeds still selected the unchanged initialization. | The original results are reproducible; a higher cross-controller total is not evidence of a positive reserve contribution. |
| V3 confirmatory | Do the frozen December/March rankings transfer? | Point MPC beat scenario MPC in December; scenario beat point in March. All four pipelines lost marked value when reserve was enabled, even with no activation. | Regime dependence; no universal controller ranking; the locked blocks contain no >AUD 1,000 intervals. |
| V4 mechanism | Which forecast/constraint/risk terms explain the point-versus-scenario gap? | On identical issued paths, ensemble-mean replacement explains most of the gap (−AUD 1,212 December, +AUD 4,851 March); cross-moment, solar-envelope, interaction and CVaR terms telescope exactly. CVaR bought a small observed downside improvement at a small mean-value cost. | A controlled, falsifiable mechanism decomposition, but on already-observed periods. |
| V4 SPO+ intervention | Can a coordinate/clipping intervention repair the negative DFL result? | The selected physical-coordinate straight-through candidate gained AUD 37.68 (0.174%) over initialization on reused validation; a smaller-step exact-gradient control gained almost all of it. | No substantive repair; masks are not established as the primary failure cause. |
| V4 inventory value | Does a learned inventory-dependent reserve value improve control? | Context improved held-out value-target error in both weeks but changed operating value by only +AUD 0.76 (February) and −AUD 27.59 (June) versus the mean curve. A zero-call June loss isolated energy scheduling on spike intervals. | Better value prediction did not translate into better decisions; activation depletion was not the sole cause. |
| V4 spike forensics / persistence | Why did joint reserve co-optimization lose in June, and does a simple correction survive? | Reserve-price inflation flipped specific actions; correcting reserve prices alone worsened the replay. A causal persistence control improved the two reused weeks but failed disjoint-date validation (mean −AUD 38.89/week; worse daily CVaR in all three). | Local repair does not imply feedback improvement; the simple correction is not confirmed. |
| V5 expert opportunity | Is the bottleneck the learner or the four-expert action library? | Experts proposed distinct physical actions at 68.32% of 1,512 July occurrences, but the median one-step marked-value span was only AUD 0.0364. A request-revealing greedy hindsight selector lost to joint MPC on all three paths (mean −AUD 102.83). Old FQI's successor maximum was exactly flat across candidate successor SOCs at all 1,512 states. | Physical disagreement is not economic opportunity; local ranking quality is not a weekly-performance proxy. |
| V5 continuation | Does an independent fixed-policy continuation change the ranking? | One-step and two-hour winner sets were disjoint at 27.61% of 1,503 July occurrences, but only 18 occurrences at two unique origins lost more than AUD 1. The continuation correction differed across experts at 58.22% of occurrences (mean span AUD 0.7521). | The frozen learner's local flatness is partly a continuation artifact, but material ranking losses were sparse in July. |
| Training continuation (this milestone) | Do continuation-sensitive opportunities recur in the four observed training weeks, including volatile periods? | 95 / 769 eligible origins (12.35% raw, 7.36% weighted) contain a material state; all four blocks contribute. June 2025 has 63 / 252 material origins and 47 / 64 rare origins, with a maximum local shortfall of AUD 3,732.59. One-step and two-hour winner sets are disjoint at 349 / 6,921 states (5.04%), covering 221 / 769 origins. | The opportunity recurs but is strongly regime-dependent and clustered: 50 of June's 63 material origins are on June 26. The June spike states are the missing volatile regime in July. |

## The training-tail result in detail

The new diagnostic fixes an important ambiguity in the July policy-tail study.
July contained no intervals at the predeclared extreme-price thresholds, so the
absence of material continuation losses there could not distinguish a general
flatness from a July-specific absence of spikes. Repeating the same fixed
joint-MPC continuation on the four observed training grids produced:

- **95 / 769** material origins (12.35% raw, 7.36% inverse-probability
  weighted), with material states in **all four** blocks.
- **349 / 6,921** state occurrences with disjoint one-step and two-hour winner
  sets (5.04%), covering **221 / 769** origins (28.74% raw, 25.21% weighted).
- A raw mean shortfall of **AUD 9.34** and a weighted mean of **AUD 0.96**;
  the maximum is **AUD 3,732.59**.
- **June 2025** contributes **63 / 252** material origins, including
  **47 / 64** rare origins, with **105** material states. The largest gaps are
  at the June 26 evening spike.
- **50 of June's 63** material origins are on June 26, so the count is one
  clustered episode at adjacent five-minute origins, not 50 independent events.
- In-sample, both frozen learners choose a one-step winner at the June 26 16:45
  state and have a **AUD 3,732.59** two-hour gap there. This is consistent with
  the flat learned continuation measured in V5, but it is not a validation
  result.

The ordinary weeks are not empty either: January, February and April have
7, 19 and 6 material origins respectively, with maximum gaps of AUD 9.65,
23.92 and 14.36. The opportunity is therefore not solely a spike phenomenon,
but the spike week supplies the large magnitudes.

The crucial caveat is that the training grid is a fixed nine-SOC design, not
the state distribution visited by any policy. A selector trained on these
labels could learn useful rare-state corrections, but the study cannot show
that the policy would visit those states, that the labels transfer, or that a
new selector improves weekly value.

## What is genuinely strong

1. **Reproducibility is treated as part of the result.** Each major study has
   frozen source/config/protocol hashes, preserved command lines, saved solver
   certificates, independent cash/physics reconstruction, and separate audit and
   report-verification records. All reported `verification.json` files currently
   pass, and the test suite passes 142 tests, including the new training-tail tests.
2. **Negative results are preserved rather than rewritten.** SPO+ initialization,
   the failed FQI gate, the advantage refinement, the persistence control, and the
   sparse July continuation result all remain visible.
3. **The claims are unusually well scoped.** The reports distinguish conditional
   historical value from deployable profit, synthetic activation from measured
   FCAS delivery, local shortfall from weekly recoverable value, and reused weeks
   from independent holdouts.
4. **The mechanism work is not just narrative.** V4 proves a sufficient-statistic
   reduction for the zero-risk shared-plan model and checks it against original
   solvers; V5 checks physical action equivalence and continuation sensitivity;
   the policy-tail study independently reconstructs every suffix state.

## What is not established

1. **No independent test after the V5 line.** July is reused development data.
   The reserved August 2025 test remains unacquired. The training-tail study is
   also reused training data. No result in V5 or later is a fresh chronological
   confirmation.
2. **No demonstrated method superiority.** The strongest fixed controller still
   beats the FQI selector on the July development week. The advantage refinement
   improves seed agreement, not value. The SPO+ intervention is a 0.174% reused-
   validation effect. There is no new algorithm to claim.
3. **The action library may be the bottleneck, but the evidence is now more
   specific.** V5 showed that the four experts often disagree physically but
   rarely differ materially in one-step or fixed-tail value on July. The
   training grid shows that material continuation gaps *do* recur, concentrated
   in June's rare-price episode, and that both frozen learners choose the
   one-step winner at the largest June state in-sample. What remains untested is
   whether a selector trained on corrected continuation labels can exploit those
   states without harming ordinary weeks or overfitting one episode.
4. **Market fidelity is limited.** Reserve capacity is assumed accepted/enabled;
   activation is synthetic; response is ideal; there is no NEMDE clearing, offer
   stack, FCAS trapezium, metering verification, or actual plant control. The
   solar signal is realized SCADA, not unconstrained availability.
5. **Statistical support is thin.** The studies use a handful of market weeks,
   overlapping five-minute decisions, and a few request/forest seeds. The reports
   correctly avoid confidence intervals and significance claims, but that also
   limits what a paper can assert.
6. **The paper outline now includes V5 and the continuation evidence**, but it
   still does not have a single contribution that survives all the negative
   results; the diagnostic framing is the fallback.

## Paper assessment

The most defensible paper is **an empirical diagnostics paper**, not a “new RL
algorithm” paper. A working title could be:

> **When Local Action Values Are Flat: Forecast, Reserve and Expert-Selection
> Diagnostics for Solar–Battery Bidding**

The contribution would be:

- a reproducible NEM-style solar–battery benchmark with explicit energy/reserve
  accounting and a transparent synthetic-activation contract;
- controlled evidence that better forecast scores and higher cross-controller
  totals do not imply better closed-loop decisions;
- a mechanism decomposition showing when reserve access and CVaR help or hurt;
- a state-aware FQI selector that fails a predeclared promotion gate, plus an
  advantage refinement that improves stability but not value;
- an expert-opportunity/continuation diagnostic showing that physical action
  diversity and local value differences are not the same thing, that material
  continuation-sensitive losses can be sparse in an ordinary week, and that they
  recur and become large in rare-price training blocks.

That is a coherent “cautionary/measurement” contribution. It is publishable only
if the venue values negative/reproducible evidence and if the related-work
positioning is honest. It is not an ICML/NeurIPS method paper in its current form.

To become a method paper, the project would need at least one of:

1. a training-only label/objective that materially improves expert ranking and
   survives a new chronological test;
2. a stronger action library or a constrained policy class that creates material
   opportunity where the current four experts do not;
3. a broader multi-region/multi-season confirmation with realistic activation
   and clearing.

The training-tail result partially resolves the choice. Ordinary weeks have
sparse material opportunity, but June's rare-price episode produces large
continuation-sensitive gaps. That is enough to justify a **bounded** selector
experiment, not a claim that one will work. The experiment should train only on
the existing counterfactual training states with corrected fixed-joint
continuation labels, keep July as development evaluation, and leave August
untouched until a frozen gate passes. The diagnostic-paper route remains the
fallback if that experiment fails or overfits the June 26 episode.

## Course-delivery status

The course brief requires a repository with tests, a one-page website with an
interactive figure, a poster, and an oral defense (December 3, 2026). The
repository has the tests, website and poster sources, but the [course
requirements check](../course_requirements_check.md) still flags the poster
system diagram/QR code and private website access. Those are delivery tasks, not
scientific defects. The final narrative should use the audited negative results,
not promise a winning trading strategy.

## Recommended next actions

1. Use the audited training-tail result to predeclare, or reject, a value-gap-
   weighted ranking experiment. Report raw and inverse-probability-weighted
   results with origin counts, not state counts.
2. The training-tail evidence is **not** uniform: ordinary weeks are sparse,
   while June's spike episode supplies the large gaps. Avoid training a selector
   that merely memorizes the June 26 cluster.
3. If a selector is attempted, train on the existing counterfactual training
   states with corrected fixed-joint continuation labels; keep July as
   development evaluation; do not train on July; and leave August untouched
   until the gate passes.
4. Keep the website/poster claims synchronized with the paper; do not describe
   conditional historical value as commercial profit or actual FCAS delivery.
5. Resolve the course-delivery checklist (poster diagram/QR, reviewer access)
   before the December defense.


## Post-review update — first fresh calendar block (2026-10-29)

The locked eight-block replication completed block 1 (October 22–28, 2026)
after retrying the exact October 28 archives. On equal seed/path means, all
three frozen selectors underperform fixed joint MPC: old FQI −AUD 20.67,
advantage FQI −AUD 29.67, Q24 gap ranker −AUD 68.86; joint net value is
AUD 37,879.86. The Q24 ranker's small July development advantage did not
transfer.

This is 1/8 blocks and one market week, not panel-level confirmation. It does,
however, strengthen the recommendation to treat the project as a diagnostics
paper unless the remaining blocks show a stable selector advantage. The failed
first acquisition is preserved; no date was substituted and August remains
sealed. The full suite at this update passes **166 tests** after the V6 and V7 tests.


## V6 economic-consistency update (2026-10-29)

The [economic-consistency audit](../reports/economic_consistency/README.md)
reconstructs a passive-solar benchmark for 111 existing trajectories. Block 1's
joint controller earned AUD 37,879.88 versus AUD 55,205.62 passive, a
−AUD 17,325.74 gap. The waterfall is dominated by curtailment (−11,280.60),
with battery trade −5,725.91, reserve +134.30, wear −957.27 and terminal
+503.73. Of 221.09 MWh curtailed, 88.16 MWh is additional planned curtailment
worth AUD 4,948.70; 84.95 MWh occurs when the issued price forecast is negative
but actual prices average AUD 61.80. Price-forecast MAE is 28.18 AUD/MWh versus
solar 0.82 MW. October is the only negative passive-gap period; July and seasonal
weeks are positive.

This qualifies the paper's emphasis: the largest block-1 economic gap is a
shared forecast/scheduling problem, not a selector difference. It is post-hoc,
one week, and not a causal fix. The eight-block replication remains frozen at
1/8; a feedback-curtailment model would be a new control-information experiment.


## V7 control-timing and solar-availability update (2026-10-29)

The [V7 counterfactual](../reports/control_timing/README.md) holds saved actions
and SOC fixed and changes only curtailment. Minimum realized headroom (B)
recovers AUD 4,948.70 and removes 88.16 MWh on block 1, or 28.6% of the
−AUD 17,325.74 passive gap; forecast-sign C recovers only AUD 232.03; hindsight
actual-sign D equals B on the all-positive week. The remaining −AUD 12,377.07 is
battery trade, headroom-related curtailment, wear and inventory. B can lose in
negative-price weeks; C/D are not deployable.

The AEMO `REGIONSUM` probe shows NSW1 UIGF mean 1,541.37 MW versus a 4.46 MW
scaled plant proxy, correlation 0.850, and a variable ratio (0–0.0136). UIGF is
regional, not unit-level NYNGAN1 availability; no UIGF controller was run. A
unit-level feed or explicit nameplate/share model is needed for a defensible
availability experiment.

This strengthens the diagnostic-paper direction and adds a bounded control-
information result, but it is still one block and not a new algorithm. The
eight-block replication remains at 1/8; August remains sealed.

A later internal re-audit found that the first V6 panel used 14-day medians for
the expanded 2026 seasonal weeks, while those studies report 21-day
train+validation medians. The expanded marks and component rows were corrected;
block 1, July 2025 and the reserve-validation weeks were unchanged. The
pre-mark-fix outputs remain in git history at `9dbf854`, and the correction is
recorded in `seasonal_mark_correction.json`.
