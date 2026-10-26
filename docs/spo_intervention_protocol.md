# SPO+ coordinate and clipping-gradient intervention

## Material Passport

Stage: execute a controlled training/validation experiment. Prepared 25 October
2026, America/Toronto. This is an exploratory intervention using the previously
observed September validation week in `october_fcas_fresh`. No December/March or
other controller test outcomes are used for training or selection. All previous
studies and presentation results stay frozen.

## Research-based choice

Prior work already investigates prediction inflation and clipping in SPO-based
portfolios. Straight-through gradient estimation is also established, not a new
algorithm. We ask whether changing the clipping derivative and output-coordinate
scale alters the optimization failure observed in our battery model. See the
primary-source review added for this study.

The previously suggested smooth bounded head would change the predictor mapping
and generally its initial forecasts. Instead, first hold the entire forward
predictor fixed and intervene on its derivative. Exact clip uses the existing
strict interior mask; straight-through copies the cost subgradient through the
clip. The latter is a biased heuristic, not an exact subgradient of the composed
clipped loss, and does not inherit a convergence or consistency guarantee.
A smooth-head study remains a different future parameterization experiment.

## Two factors, identical forward models

Cross physical versus training-scaled coordinates with exact-clip versus
straight-through derivatives. In all cells, physical weights W issue exactly
`clip(x @ W, lower, upper)`. The shared ridge initialization W0, solar forecasts,
MILP, reflected-cost oracle, battery states and all bounds stay fixed.

For each output channel let s be either 1 or its training-only standard deviation.
Optimize delta with W=W0+s*delta, initialized at zero. If g_W is the physical
weight direction, g_delta=s*g_W. The anchor objective is the same physical
`lambda/2 * ||W-W0||^2` in every cell, with its chain rule applied. Clip the
physical gradient including the anchor to norm 10 **before** changing coordinates,
so this control remains fixed. Adam then operates in the selected coordinates.
This deliberately changes channel-relative physical step sizes. It is not a
rescaling of energy versus reserve cash, a normalization of objective costs,
or a change to the SPO oracle's optimization problem.

Both cells receive the same scalar learning-rate grid .001/.01 and exactly three
epochs. These rates are fixed before new outcomes and smaller than the previous
.1/1 grid. Rate and coordinate effects can interact; scaling is a preconditioner,
not a coordinate-invariant optimizer or a promise to repair saturation.

## Equal budgets and no test labels

There are 52 training origins, stride 72, with complete six-hour targets ending
before row 4032. The fixed 2/10/18 MWh curriculum gives each origin all three
contexts over three epochs. Precompute the same 156 true-cost teacher decisions
once. Every fitted candidate makes 156 adversary calls under the identical
seed-specific order. Fit four cells × two rates × three seeds = 24 models.
Save final and intermediate physical weights, Adam moments and parameter deltas,
and per-update clipping, gradient and physical-update diagnostics.

Truncate the training input to 14 days before passing it to fitting. Truncate
the execution input to the end of the existing 7-day validation period before
fitting its common feature scaler or simulating validation. Neither sees test
rows. Run both none and synthetic-stress validation for every final checkpoint,
plus two canonical initialization trajectories: 50 actual trajectories and
100,800 intervals. Common initialization is a seed-invariant alias, not three
independent trained models.

Select by median seed value, where each seed value averages the same two
activation cases. Keep initialization as a candidate and prefer it on ties.
No best-seed selection, early stopping based on validation, intermediate-epoch
validation search or post-outcome rate changes. Report the complete grid and
within-rate/seed contrasts. New success on this heavily reused validation week
would be an optimization result, not independent confirmation.

## Verification

Before execution: finite-difference checks of exact clipping and the physical
anchor; chain-rule and multi-step legacy-Adam equivalence tests; invalid-scale
checks; frozen source/data/config hashes. During training: target-range checks,
matched schedules, equal adversary counts, finite states, no teacher clipping of
reflected costs, exact shared initial physical coefficients. Afterward: independently
replay all optimizer updates from saved oracle directions, audit every validation
trajectory's physics/cash/terminal mark, reconstruct every selector and paired
factor contrast, and rerun preserved prior audits. Keep an execution timeout and
progress monitor. No models are promoted to the site or test-period results.

## Interpretive limits and follow-on ideas

Changing a gradient estimator can alter optimization without making the surrogate
closer to closed-loop value. Scaling may only relocate a useful learning-rate
range. A clipped output can still saturate under STE; a removed zero derivative
does not create informative oracle directions if teacher and adversary agree.
The anchor and repeated replanning can matter independently. A future method
should be tested against the new empirical explanation, not selected because it
has a fashionable architecture. Candidate directions are a correctly initialized
smooth-head comparison, decision-relevant moment learning, and a stronger
nonanticipative recourse/terminal-value baseline. These are proposals, not results.
