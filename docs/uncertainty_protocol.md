# Frozen uncertainty-study protocol

Machine-readable settings and freeze time: configs/uncertainty.json. Research
rationale: [uncertainty review](research/uncertainty_review.md). All model choices
below were set before reading new test profits. Prior 80-day results remain
unchanged; this is a separate experiment with an explicitly different actuator
interpretation and a stricter forecast/calibration split.

## Dates and splits

| Stage | May window | September window |
|---|---|---|
| Forecast training, 14 days | April 3–16 | August 4–17 |
| Error calibration, 7 days | April 17–23 | August 18–24 |
| Controller validation, 7 days | April 24–30 | August 25–31 |
| New test, 14 days | May 1–14 | September 1–14 |

These test dates do not overlap the earlier 80 held-out days. Earlier data can
become pretest history in later walk-forward experiments. Calendar dates were
selected before acquisition of new test prices; no event-based date selection or
coverage-driven extension is allowed in this phase. Fixed AEST interval-ending
labels include each block's final midnight. Energy carries continuously through
all 14 test days; each separate block begins with 10 MWh.

## Forecast and calibration

Use the existing six-hour direct ridge architecture, alpha fixed at 100. Forecast
fit ends after the 14 training days. On the next seven days, collect complete
72-interval out-of-sample error paths at one-hour origin spacing. Preserve the
whole path and the paired price/solar errors. Neither fitting nor calibration
includes controller-validation or test targets; forecasts are not refit afterward.

At each decision, add eight sampled error paths to the causal point forecast.
Select calibration origins within a circular two-hour clock distance, with a
nearest-clock fallback if fewer than eight are available. Fixed seed 42 plus
origin index makes sampling reproducible. No replacement within one scenario set.
Solar is clipped to [0,20] MW. Price scenarios are statistical forecasts, without
manufactured spike injections. The calibration period may contain no extreme
spikes, so its scenarios cannot be assumed to describe unseen tails.

## Shared open-loop controls and physical execution

For lead k, every scenario uses the same c_k, d_k and solar-curtailment fraction
f_k. No scenario-indexed battery actions or energy trajectories exist. For each
supplied solar path w:

    export_w,k = solar_w,k * (1 - f_k) + d_k - c_k
    E_next = E + 0.95*c_k/12 - d_k/(12*0.95)

Battery constraints and binary exclusive operating mode are unchanged. All paths
must obey the connection limit; this can be enforced by solar minima and maxima
because 0<=f<=1. This robust open-loop restriction is conservative. In particular,
a common fraction can curtail too much low-path solar while reserving high-path
headroom. It is not the same as a scenario tree with future feedback recourse.

At execution, apply the common fraction to realized solar and retain the existing
physical safety projection and automatic connection-limit curtailment. The
fraction was selected before observing the interval price. Realized solar is used
only by the physical actuator to apply that already-chosen fraction and clipping.
Every MPC comparator in this study uses this same interface; old absolute-MW
curtailment results are not pooled into its financial totals.

## Scenario objective

Let R_w be planned incremental value above passive solar, including terminal
inventory change valued at v. Passive export is min(solar_w, connection).

    maximize mean_w(R_w) - lambda * CVaR_0.75(-R_w)
    CVaR = min_zeta [zeta + mean_w(max(-R_w-zeta,0))/(1-0.75)]

The MILP uses an unrestricted zeta and one nonnegative shortfall variable per
scenario. Eight equally weighted paths give two effective tail paths. This is an
empirical optimization objective, not a reliable estimate of population tail risk.
The online solver has a ten-second deadline and fails explicitly on non-success;
no silent fallback profit is inserted. Offline hindsight has a 120-second deadline.

## Validation and fairness

Select lambda from [0,0.25,1] on May validation only. Select the sign-aware rule's
low/high price quantiles from [0.1,0.25,0.4] x [0.6,0.75,0.9] on the same block.
Both families use mean daily incremental value minus 0.25 times empirical
CVaR_0.75 of daily incremental loss. Daily value includes inventory change at one
common value, so endpoint cash cannot win by emptying the battery for free.
Freeze lambda and quantile levels before either test block. Numeric price thresholds
may use local pretest history. A zero selected lambda is an admissible result.

Rule-original uses fixed 25th/75th levels and no elective solar curtailment.
Rule-sign adds curtailment when the last observed price is negative. Rule-tuned
uses that same sign rule with validated quantile levels. These ablations separate
threshold tuning from the solar-control change. Point/scenario-mean/scenario-neutral/
scenario-risk all share the forecast model and horizon. Hindsight uses future
realizations and is clearly unavailable to deployable policies.

## Reporting

Save every interval, daily cash, inventory-adjusted incremental value, throughput,
projections, solver gaps and time, selected parameters, residual library and all
source/data fingerprints. Report mean return and empirical daily downside together.
Evaluate nominal central-75% forecast coverage, width and point MAE at hourly
origins; overlapping forecast horizons prevent treating these as independent trials.
Report new test price regimes even if they contain no spikes. No significance,
coverage guarantee, annual-return, emissions or operational-market claim is allowed.

## Information-flow diagram

```mermaid
flowchart LR
  A[14 training days] --> B[Frozen ridge forecast]
  B --> C[Forecast the next 7 calibration days]
  D[Calibration realizations only] --> E[Joint residual-path library]
  C --> E
  B --> F[May validation controllers]
  E --> F
  F --> G[Freeze risk penalty and rule quantile levels]
  G --> H[May and September held-out replays]
  B --> H
  E --> H
  H --> I[Revenue, empirical downside and coverage report]
```

The September forecast and residual library are fitted on its own earlier
training/calibration block. The controller parameter selection remains frozen
from May validation. Test realizations have no arrow back to fitting or selection.
