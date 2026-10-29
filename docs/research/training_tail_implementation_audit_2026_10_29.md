# Additional implementation audit of the training-tail diagnostic

Review date: 2026-10-29. Reviewed committed producer milestone `1fad479` and its
existing artifacts, not only its reported results. This is a retrospective
review, not another pre-execution design lock. Original numerical inputs,
outputs, source locks and historical verification records were preserved.
The parent review separately reruns the complete trace verifier in a shadow
output directory. This review's executable evidence is
`scripts/verify_training_tail_dependencies.py` and
`reports/training_tail_reaudit_2026_10_29/dependencies.json`.

## Confirmed findings

1. **Provenance coverage gap, moderate importance, no observed numerical
   error.** `run_training_tail.py:36–57` freezes the advantage model files but
   omits `advantage_selector_core.py`, whose `TwoStreamQ.predict` implementation
   is loaded dynamically by those joblibs. It also omits the advantage run
   specification and audit record; `verify_training_tail.py:120–122` merely
   checks that the latter reports success. A model-file hash does not freeze
   Python method code. The new retrospective audit proves the current omitted
   source exactly matches both the prior advantage run specification's hash and
   the source committed at `1fad479`; it anchors that prior specification to the
   same Git commit. Consequently this review found no dependency drift. This
   does not retroactively make the missing dependency part of the original
   pre-execution lock. Future experiments must include dynamic model code and
   relevant prerequisite specifications explicitly.

2. **Report label error, small importance, numerical tables correct.** The
   original README lines 31–33 and `report_training_tail.py:369–371` describe
   AUD 44.0120 raw / 4.8265 weighted as the mean continuation correction
   `Q24-M1`. They are the mean **across-expert range**
   `max_a(Q24_a-M1_a)-min_a(Q24_a-M1_a)` over states. Independently averaging
   `Q24-M1` over all candidate rows gives AUD 5626.1170, a different quantity.
   The range is the appropriate statistic for action sensitivity; its name
   should be corrected in the prose. No scores, rankings or gate depend on
   this wording. The parent review performs the documentation correction.

3. **Restricted interpretation of a generic stratum column.**
   `training_tail_core.py:163–169` computes
   `weighted_material_origin_fraction` from origins' materiality over all nine
   SOC states after restricting to origins represented in a stratum. This is
   correct for origin-constant price strata, including every highlighted
   rare/nonrare/energy-spike fraction. For SOC or distinct-control strata it
   means an origin has materiality somewhere on its full grid, conditional on
   at least one grid cell entering the stratum. It does not mean materiality
   within that stratum. Current headline SOC comparisons use the correctly
   restricted state metrics. Future reuse should document this meaning or
   introduce a separately named within-stratum-origin statistic.

## Independent checks and code inspection

- All **62** original source hashes match. The explicit advantage prediction
  formula exactly reproduces all twelve week-by-seed prediction arrays, each
  shaped `(n,4)`. All four saved feature matrices have 33 finite columns. The
  SOC grid is exactly `[0,.5,1,5,10,15,19,19.5,20]` MWh.
- Independent origin grouping uses `(week,decision_index)`, avoiding collisions
  across blocks with identical local indices. There are 6,921 eligible states
  and 769 origins. Weighted origin denominator is **8469**, material-origin
  weighted numerator is **623**, yielding **7.356240406%**. Weight 12 applies to
  ordinary origins and 1 to rare origins. These are normalized inverse inclusion
  weights (a ratio estimate), not a claim of exact unbiased population totals.
  The SOC grid is a fixed design distribution, not a visitation distribution.
- The producer reuses saved first controls and `dataset.X`, and cuts origins at
  offset 1992 so all 24 executed intervals fit inside the existing week.
  Sampling reconstruction uses the original stratum probabilities, seed/window
  sequence, draws, order and repeated nine-state blocks. The full verifier
  checks exact eligible rows, state IDs and features rather than just totals.
- `load_block` derives the inventory mark from the first 4032 rows before the
  decision week starts at row 6048. `causal_context` uses issued forecasts,
  known clocks and strictly lagged realized observations; this diagnostic does
  not introduce contemporaneous/future realized prices into policy features.
  The planner reads `points[t-START]`, not realized future market rows. Existing
  forecast construction remains an inherited, source-locked assumption, not a
  newly independently re-estimated forecast model in this review.
- Current zero/full-call branches use probabilities 95/96 and 1/96. Both then
  follow the same saved future IID path 1701 for 23 intervals. This is a
  path-conditioned reference, not expected Q integrated over future requests.
  The 12-interval score includes one first action and the same suffix's first
  11 executed intervals, with its own terminal inventory mark.
- Suffix keys include decision index, exact `float.hex()` SOC, activation path,
  endpoint, fixed continuation policy and forecast variant. Planner keys include
  decision index, exact SOC, reserve limit and variant. Each week has a separate
  planner and suffix cache, so local indices do not cross week boundaries.
  The recursive child has a smaller saved ID and the next decision index;
  endpoint/path equality and cycle checks are present. The bank prefix, solve
  references, cache-first-use replay and solver certificates are covered by the
  full verifier, including maximum relative gap <=1e-6. This review does not
  mislabel certificates as a full independent re-optimization of every MILP.
- An additional vectorized scan checks **all 134,201 suffix nodes**, independent
  of saved endpoint clipping. Minimum un-clipped full-call inventory is at least
  `-2.50e-15` MWh; maximum nominal inventory is at most `20+7.11e-15` MWh.
  Minimum connection headroom is at least `-1.084e-13` MW and minimum
  discharge-plus-reserve power headroom at least `-7.29e-14` MW. Violations are
  floating-point roundoff, not physical delivery failures hidden by clipping.
- The independent branch auditor reconstructs cash components directly rather
  than calling `execute_joint`; it then checks links, suffix sums, prefix cash,
  endpoint marks, current-branch expectations, ties and selected learner gaps.
  First controls are inherited from the original audited teacher dataset and
  its locked planning bank. New continuation controls have solver feasibility
  checks. The six new unit tests meaningfully exercise weighting and origin
  aggregation; end-to-end evidence comes from trace verification rather than
  merely test count.

## Scientific assessment and remaining limits

No additional numerical defect was reproduced. The evidence supports the
narrow conclusion that these existing synthetic training grids contain
continuation-sensitive labels under a fixed joint-MPC tail. The material
origins are clustered, especially June 26; nine SOC cells and adjacent origins
are not independent market events. The learner comparisons are in-sample.
July was previously observed development data; no July row is used here as a
training label. No August acquisition or model fit is present in this producer.
Filesystem absence/source inspection and locked path lists support this scope;
a Boolean `August_accessed=False` alone would not prove it.

A bounded, predeclared ranking experiment is reasonable after the report wording
and retrospective dependency record are supplied. Its labels must preserve
week/origin identity and exact SOC, avoid training on July, and retain all four
expert baselines and prior learners. This diagnostic does not establish that
learning these conditional labels improves a weekly policy, nor does it license
opening August before a frozen promotion gate passes. No new architecture,
horizon selection or algorithmic novelty is established by this review.

## Retrospective stratum semantics addendum

The pure `stratum_origin_semantics` helper in the additional dependency verifier
now writes `stratum_origin_semantics.csv` beside its JSON record. It independently
groups saved state-score rows by `(week,decision_index)` and reports both the
legacy full-grid-any-SOC fraction and the restricted-within-stratum fraction,
using each origin's original inclusion weight once. Original analysis tables
remain unchanged. The legacy helper's docstring now explicitly defines its
meaning; no formula changed. A regression fixture with nonmaterial low SOC but
material middle SOC, and equal local indices in different weeks, verifies the
difference and the denominator. All/rare strata agree under both definitions;
SOC/control strata may differ. These are retrospective descriptive additions,
not new labels or evidence from a new market period.
