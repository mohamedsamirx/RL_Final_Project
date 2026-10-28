# Fixed joint-MPC continuation diagnostic

## Material Passport

- Freeze date: 2026-10-28.
- Scope: post-outcome sensitivity on the already-observed July expert-opportunity sample.
- No model is trained, no policy is tuned, and no August data are accessed.
- The saved fixed joint-MPC controller is the only continuation policy.

## Question

Does applying a fixed 23-step joint energy/reserve MPC continuation after the
candidate first action change the same-state expert ranking relative to the
one-step marked score and the frozen FQI/advantage score sensitivities? This
diagnostic addresses the limited question of whether action ranking changes
when a longer but fixed continuation is included. It is not a new learned policy
or a full-week expert-switching benchmark.

## Frozen input states

Reuse the exact V5 sample records and first-action proposals. Retain only
offsets `<= 1992`, which allow the first interval plus 23 following intervals
to fit within the saved 2016-interval July week. This gives 1503 state
occurrences across the existing three FQI seeds and three IID request paths.
Keep every record and its `sample_id`, even when market time or SOC repeats.
Sample weights remain one; all aggregates are descriptive of this reused,
systematically sampled development week.
The sampling stride is 12 intervals, while the primary horizon is 24 intervals,
so neighboring tail windows overlap by 12 intervals. These state occurrences
are not independent replications.

For every sampled state, each of the four saved first-expert proposals is
evaluated under two current activation branches, `0` and `1`. The initial branch
probabilities are `95/96` and `1/96`. For either branch, after executing the
saved first proposal at the current realized RRP, R6 price, and solar, replan
the existing `joint_nominal` MPC at each subsequent actual SOC for 23 intervals.
Use the saved original issued forecasts at each time, reserve limit 4 MW, and
the existing battery and training terminal mark. Execute those 23 continuation
actions with the actual RRP, R6 price, solar, and the same saved IID activation
path's actual request at each future interval. The current offset's observed
request is replaced by the explicit zero/full branch; it is not used in branch
selection.

The 24-interval branch score is total realized simulator cash across the first
action and 23 fixed joint-MPC actions, plus
`training_terminal * (endpoint_SOC - starting_SOC)`. The expected score weights
only the two current-interval branches by `95/96` and `1/96`. Future requests
are conditioned on the realized saved path rather than averaged over their
distribution. This is not the true Q-function under future activation
uncertainty, and it is not a deployable value estimate.

The 12-interval sensitivity is the first 12 intervals of that same 24-interval
branch trace: the candidate first action plus its first 11 fixed joint-MPC
continuation actions, with the mark applied at that 12-step endpoint. It uses
no additional solver queries and cannot select a preferred horizon.

## Reuse and accounting

Reuse exact saved solver plans by `(decision_index, SOC float.hex(), reserve
limit float.hex(), forecast variant)`. The V5 bank contains 9088 records
(5515 inherited validation plans and 3573 V5 solves); read this count from the
input bank rather than hard-coding it.
Memoize tail values by `(decision_index, SOC float.hex(), activation seed,
horizon endpoint, joint_nominal policy, original forecast variant)`. Preserve
every sample/proposal/branch occurrence in outcome tables while referencing the
shared memoized suffix ID. Each solver plan retains its source ID, primal/dual
certificate, controls, and input state. No SOC rounding is permitted.

For each candidate report `expected_tail_correction_aud = expected_Q24 -
expected_M1`, and the analogous 12-step prefix correction. This is the
candidate's independent fixed-policy continuation contribution in the realized
path, not a ground-truth prediction error. Also report the span of these
corrections across the four candidates; common passive-solar cash is identical
across candidates at a given origin and cancels in this span. The fixed
joint-MPC tail's target differs from the old FQI's learned continuation target.
Compare expected 24-step and expected 12-step scores with the V5 one-step
expected-mark ranking and frozen FQI/advantage max-Q sensitivities.

Use winner sets containing all experts within AUD `1e-6` of a score maximum.
Report whether one-step mark-best and tail-best sets are disjoint. Also report
whether the 12-step and 24-step tail winner sets are disjoint as a prespecified
horizon-agreement sensitivity; this comparison cannot select the preferred
horizon. Report the 24-step tail-best score minus the best tail score among the
one-step mark-best set. A shortfall above AUD 1 is a predeclared materially
costly ranking difference for this local diagnostic. Report local score gaps to
the old-FQI choice, same-seed advantage choice, and original joint expert. These
are not sequential regret or recoverable weekly profit.

All top-five-percent gap concentration, SOC/event strata, path summaries, and
seed summaries remain descriptive for the reused sample. No significance or
full-week inference is claimed. Do not choose a new horizon, controller, or
learner based on these outcomes.

## Frozen run and outputs

Write `reports/policy_tail/spec.json` and `execution_lock.json` before any tail
solve. Hash this protocol and the runner/core; the V5 spec, sample, proposals,
state gaps, solver bank, completion and verification records; July market,
forecast and activation inputs; relevant selector configs, models and physics
sources. Refuse to overwrite existing results. Do not access August.

Outputs: `branch_outcomes.csv` (one row per sampled state, first expert, current
branch), `tail_steps.csv` (unique memoized suffix-state executions and links),
`candidate_comparison.csv` (one row per state and expert with M1/Q24/Q12,
expected continuation corrections, and score changes), `state_tail_scores.csv`
(one row per state with score vectors, rank sets and local gaps),
`rank_reversals.csv`, `gap_concentration.csv`, `strata_summary.csv`,
`path_summary.csv`, `solver.csv`, `summary.json`, `COMPLETE.json`, and a
separate independent `verification.json`. Preserve source IDs and parent links
so the full tail is auditable. Names must state that the future path is
historical, fixed-policy, and activation-conditioned.
