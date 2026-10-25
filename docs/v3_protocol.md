# V3: reproduction and matched inference before new algorithms

Review: `GPT_Notes/v3.md`, baseline commit `15ae127`. All original numerical
sources and saved FCAS outputs are hash-frozen in `reports/archive/v3_freeze`.
New outputs live in separate directories. This is a post-review diagnostic on
known blocks; it does not turn those blocks into fresh generalization evidence.

## P0 — clean computational reproduction

`reproduce_fcas_clean.py` extracts the committed source/config/test tree into a
separate directory and uses an isolated Python environment with pinned direct
dependencies. It copies historical processed observations and reads cached raw
archives for checksum verification. It copies no model weights, selected settings,
training logs or controller outcomes. Training, validation selection, all 24
controller runs and the original audit rerun from scratch.

Acceptance: identical selected settings, model weights within 1e-8 absolute/1e-9
relative tolerance, physical/cash/inventory trajectories within 2e-5 absolute/
1e-9 relative tolerance. Timings and relative MIP gaps are excluded from direct
trajectory equality; solver flags remain subject to the original diagnostic.
Report any failure rather than silently relax tolerances. This is neither a new
data acquisition nor independent scientific replication. Package resolution,
execution logs and actual comparisons are saved.

## P1 — matched reserve intervention

Keep each original controller's trained weights, forecast family, risk penalty,
horizon, terminal mark, initial state, solar, prices and activation protocol fixed.
Set only `reserve_limit_mw=0` in the existing simulation for the disabled condition.
Do not rename the scenario controller `energy_only`, which would also remove its
CVaR penalty in the legacy runner. Do not retrain or reselect models.

Compare rule, A point, B scenarios, original selected C, and D value-selected ridge
separately on October and November. Report enabled minus disabled value for each
method/activation case. Capacity income alone is not incremental FCAS value because
energy scheduling and curtailment also change.

Reserve-disabled dynamics are exactly invariant to activation when r=0. One
reserve-off simulation supplies both activation cells, with reuse explicitly
recorded. The original A energy-only run already supplies its disabled condition.
Original C selected its initialization and equals A, so its disabled cell reuses
that equivalent controller. The other three methods require six new block runs,
18,144 executed intervals; reused cells do not count as new solves.

The core point/scenario × off/on × none/stress factorial is accompanied by rule,
C and D comparisons. Report scenario-versus-point differences in the incremental
reserve effect under each activation case, plus the change in that difference
under stress. The point/scenario factor bundles forecast distribution/centering and CVaR settings; it compares configured pipelines rather than isolating probabilistic information alone. These are deterministic paired effects on two known blocks, not
significance tests or an estimate of actual contingency probabilities.

## P1 — optimization diagnostic, confined to validation

`configs/spo_optimization_probe.json` fixes seeds 42/43/44, learning rates 0.1/1,
and checkpoints at initialization and epochs 1/3/12. Training data, linear model,
solar context, nominal zero-activation surrogate and physical oracle stay fixed.
Test rows are removed from the dataframe before fitting/scoring. Report all
validation outcomes, not just a favorable run.

Select a learning-rate/epoch pair by median validation value across all three seeds,
including initialization. Never select the best seed. A later confirmatory run
must evaluate the fixed seeds separately. This probes training-order/budget
sensitivity; it does not distinguish insufficient data, limited capacity or a
wrong surrogate from one another. It does not update the original matched study's
C model or any old test outcome.

## Locked next evaluation

`configs/confirmatory_lock.json` fixes December 25–31, 2025 and March 15–28, 2026
controller test dates, with the preceding 14/7/7-day training/calibration/validation
structure. The processed-data exposure inventory found no overlap with those test
intervals. Raw monthly archives can already contain some observations; do not call
this a guarantee that no raw bytes were previously downloaded. This is a local
audit trail, not public preregistration.

Execution is a separate next stage after these audits/diagnostics finish. Use the
predeclared median-seed checkpoint rule and original September-selected baseline
settings. No new algorithm, SAC policy, market-clearing mechanism, activation
reconstruction, website or poster is part of this bounded phase.
