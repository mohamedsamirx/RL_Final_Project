# Control and evaluation contract

## Scope

A hypothetical price-taking 10 MW / 20 MWh battery, 20 MW scaled solar profile,
and 15 MW symmetric point-of-connection limit. These are our experimental choices,
not the reference papers' parameters or an actual plant configuration.

Three matched ablations: energy-only battery; solar plus battery; solar plus
battery plus one hypothetical enabled Raise-6-second capacity service.
No actual offers, market accounts, or live operations.

## Information timing

Interval t is labelled by its ending AEST timestamp (fixed UTC+10, no daylight
saving). Choose action before observing t's realized prices or solar. Features
use t-1, t-2, t-3, t-12 and t-288, plus the known clock for t. No current realized
price enters MPC. Historical telemetry is assumed available by the next interval;
publication latency is not reconstructed. A live deployment must audit latency.

In the original pilot, the first 8 days train, next 2 tune, last 4 test. Validation selects ridge alpha
using standardized forecast MSE; refit on the first 10 days, freeze for test.
Within the test, earlier realized observations may enter later lagged features;
this is causal online observation, not refitting or leakage. No random-row split.

## Dynamics and feasibility

With dt=1/12 hour, charge c, discharge d (MW), energy E (MWh):

    E_next = E + eta_c*c*dt - d*dt/eta_d
    0 <= E_next <= capacity
    0 <= c <= P*z; 0 <= d <= P*(1-z); z binary
    export = solar - curtail + d - c
    0 <= curtail <= solar
    -connection <= export; export + reserve <= connection
    d + reserve <= P
    reserve * sustain_hours / eta_d <= E_next

The assumed sustain duration is five minutes; this conservative experiment setting
is not a statement of the regulatory sustain requirement for Raise 6-second.
Reserve is an incremental discharge capability; we do not credit stopping charge
as a source of reserve. Post-action energy supports that reserve. Activation is
zero in this pilot, so no reserve energy is withdrawn. This is a capacity-value
experiment, not an operational delivery simulation.

Solar is nonnegative measured NYNGAN1 SCADA rescaled by 20/102. Instantaneous
telemetry is treated as a five-minute constant injection proxy. It is neither
unconstrained available solar nor settlement interval-average output. Curtailment
in this simulator is foregone *replayed* output, not measured historical curtailment.

At execution a safety projection enforces energy/power/headroom constraints against
realized solar. Curtailment can respond to realized output. Report intervention
magnitudes; feasibility after projection does not prove an unconstrained policy
was feasible. The optimizer and simulator have separate implementations.

## Objective and terminal inventory

    cash_t = price_t * export_t * dt
           + reserve_price_t * enabled_capacity_t * dt
           - degradation * (c_t + d_t) * dt

All methods report cash and net inventory-adjusted value separately:

    net value = sum(cash) + v_terminal * (E_final - E_initial)

Terminal value is the median energy price from train+validation, fixed before test.
MPC uses the same value at each moving horizon endpoint. Hindsight solves the full
test window with the same constraints and final valuation; it is an upper bound
only for this model. Do not interpret cash-only revenue as inventory-neutral value.
There is no daily battery reset. Degradation is AUD 1 per MWh of grid-side charge
plus discharge throughput, not a calibrated aging model. No capex, loss factors,
network fees, taxes or emissions are modeled.

## Baselines and learning

- Rule: lagged price below/above pretest quartiles triggers charge/discharge;
  safe projection; no reserve. This is a simple baseline, not an observed operator policy.
- Persistence MPC: repeat last observed energy/reserve/solar values.
- Seasonal MPC: use the previous day's corresponding intervals.
- Ridge MPC: direct 24-step forecasts (two hours); scaled lag/clock features,
  three-target joint output, alpha selected on validation only. Reserve and solar
  forecasts clipped nonnegative; energy remains signed.
- Perfect foresight MILP: realized full test trajectory; unavailable-information
  benchmark, not a deployable policy.

Every optimized method uses identical physics, solver tolerance, terminal value,
and (except hindsight) planning horizon. Solver failures are errors, not silently
replaced with fictitious revenue. No SDP or direct RL baseline is implemented yet.

## What the pilot can establish

Pipeline reproducibility, accounting consistency, causal forecasts and initial
behavioral comparisons. Metrics include net value, component revenue, throughput,
curtailment proxy, solver latency, projection, violations, and oracle regret.
Four test days do not justify CVaR, annualized revenue, statistically meaningful
confidence intervals, or market-shift robustness. Next experiments need seasonally
diverse months, paired weekly blocks, price-spike stress tests, terminal-value and
horizon sensitivity, no-battery solar counterfactual, and reserve activation tests.

## Expanded study additions

The model equations and solar limitations above remain fixed. The expanded
experiments use different declared chronological splits and no reserve earnings;
see [protocol](expanded_protocol.md) and [latest results](../reports/study_results.md).
The original 8/2/4-day split describes the pilot only. New cases use 14 train and
7 validation days followed by a week or a full month of testing.

Forecast features and target construction are vectorized with tests confirming
equality to the original scalar features and independence from future realizations.
Fixed MILP matrices are cached while initial-state and solar bounds remain fresh.
These are computational changes, not new information available to the controller.

An extra persistence comparator uses a two-stage economic/early-export tie rule.
First solve the original economic objective. Then maximize earlier net export
subject to primary objective degradation at most AUD 1e-6 for that plan. It does
not alter the reporting objective or provide future prices. Keep its economic
results distinct from the original solver-dependent persistence policy.

Planning terminal multiplier is varied inside optimization; **all** candidates in
a validation or test block use one common inventory value for comparison. This
prevents a controller from appearing better simply because it marks its final
inventory at a more favorable price.

The saved projection_mw and projected_intervals fields measure corrections to
charge, discharge and reserve commands. Solar curtailment recourse is reported
separately as realized curtailed_mw; those fields should not be interpreted as
counts of every solar-curtailment adjustment.
