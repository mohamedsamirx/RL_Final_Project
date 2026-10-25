# Locked confirmatory execution

This executes `configs/confirmatory_lock.json`, frozen during V3 and committed
before new controller evaluation. Gate evidence: clean replay, matched-ablation
and optimization-probe audits all passed. Execution parameters are in
`configs/confirmatory_execution.json`. All previous reports and model sources
remain unchanged.

## Fixed choices and information timing

Evaluate December 25–31, 2025 and March 15–28, 2026, with the preceding 14/7/7-day
training/error-calibration/validation structure. The new validation periods are
chronological context, not a new hyperparameter search. A/B/D settings stay at the
original September selection: ridge alpha 100 for A, ECC and CVaR weight 0.25 for
B, value-selected ridge alpha 10000 for D. Rule quantiles remain 0.4/0.6.

C follows the predeclared three-seed median validation selector, which chose init.
Fit each new local ridge model on its first 14 days, verify all three seed
initializations equal A exactly, and reuse those cells explicitly. There are zero
new SPO+ gradient updates because the selected checkpoint is initialization. This
is not a new demonstration that trained SPO+ improves on A. No best seed is chosen.

All decisions retain existing causal lagged-price/solar inputs, horizon, asset,
training-median terminal mark, conditional enablement and synthetic none/stress
activation assumptions. B may update its residual bank with fully matured past
errors as already specified; no forecast-model weights or selector is retuned on
test data. Raw consolidated archives can contain previously downloaded bytes;
these are controller/processed-window untouched dates, not independent data
acquisition or public preregistration.

## Matched factorial and equivalence

For rule/A/B/D, execute off/none, on/none and on/synthetic-stress independently on
each block. The only reserve intervention is upper bound 0 versus 4 MW. Keep each
method's price/solar forecast, risk penalty and training fixed across the pair.
Off/stress reuses off/none because r=0 makes activation irrelevant. The three C
seed cells reuse A only after local weight equality is proved.

Expected counts: 24 actually executed block/case/controller runs and 72,576 actual
intervals; 56 logical cells and 28 method/seed/activation pairs include explicitly
identified equivalences. Equivalent cells are not independent policies or runs.

## Original solver evidence

A context manager observes the installed SciPy `milp` result and returns the same
object without changing objective, constraints, options or control. Save original
primal objective, dual bound, absolute and relative gap for every solve. Restore
the original solver callable even on failure. Rule cases have no solver calls.
This removes the earlier need to infer absolute bounds from later diagnostic
replays. An unexplained optimizer failure or physical commitment failure stops
the study; do not replace dates, silently reduce reserve, or hide the case.

## Acquisition and validation

Use exact consolidated monthly DispatchPrice and NYNGAN1 SCADA observations, with
archive SHA256/size/URL manifests. Choose archive months by interval start, then
require exact five-minute interval-end coverage and one-to-one joins. No price or
solar interpolation. Scaled SCADA is observed production, not unconstrained solar
availability. Contemporary publication vintages are not reconstructed.

The independent audit must reconstruct physical/energy/capacity/activation cash,
continuous inventory, daily CVaR and paired effects; check original solver bounds,
causal residual access, fixed selections, lock dates and equivalence mappings.
The point/scenario factor bundles centering, scenario uncertainty and CVaR and
cannot isolate probabilistic information alone.

## Reporting rule

Report each locked block separately and preserve every outcome. Primary outputs
are matched reserve-enabled-minus-disabled values and same-condition controller
comparisons. Do not tune candidates after seeing these outcomes. No annualized
commercial profit, significance from independent five-minute samples, real
activation-rate, emissions, market-clearing or registration claim follows. The
website and poster should use these audited outputs after this stage completes.

## Frozen-snapshot metadata clarification

The execution config inherits `selection_contract`, `claim_scope` and `scope_note`
text from the earlier FCAS config. Those non-operative descriptions refer to
October/November and do not describe this execution. Dates and models are defined
by the structured `windows`, `fixed_selection` and locked-selector inputs above.
The immutable snapshot is preserved, with explicit descriptive overrides in
`reports/confirmatory/metadata_notes.json`; no numerical parameter, date or model
was changed to resolve this documentation issue.
