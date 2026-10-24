# Causal calibration and a fresh price-spike stress test

Completed 2026-10-24. This study separates a measurement correction from actual
forecast changes and from economic performance. Prior trading results are retained.

## Main result

Validation selected **rolling** by joint forecast empirical CRPS, without using
test revenue. On the externally documented December spike week, this selected
controller has inventory-adjusted value **AUD 48,020.28**,
compared with **AUD 94,417.23** for point MPC:
**AUD 46,396.95 less**. On the separate 21 calendar test days, the selected
controller has AUD 93,030.52, versus point MPC AUD 102,570.25
(AUD 9,539.73 less).

**Calibration or forecast-score improvement is not evidence of better bidding.**
Both forecast quality and trading results are shown below. A negative incremental
battery value means the modeled controller reduced value relative to exporting
solar without a battery, even if its total solar-plus-battery cash remains positive.

## Correction to the preceding coverage interpretation

The prior 54–59% figures are numerically reproducible using default linear
quantiles of eight paths. However, a perfectly calibrated eight-member uniform
example has only 58.33% expected coverage with that endpoint convention. On the
SAME old forecasts, Weibull endpoints yield 76.09%/69.91% price coverage in
May/September. The earlier claim of severe undercoverage from those numbers alone
was overstated. [Full measurement audit](coverage_correction.md).

This is a change in interpretation and diagnostics, **not** an improvement to old
forecasts or trading decisions. The old report is annotated and the original is
preserved. Weibull here is a sample-quantile method, not a fitted distribution.
No distribution-free or time-series coverage theorem is claimed.

## Research and frozen protocol

[Research review](../../docs/research/calibration_review.md),
[protocol](../../docs/calibration_protocol.md), [configuration](../../configs/calibration.json).
ECC-Q is adapted from the primary ensemble-copula-coupling literature: marginal
quantiles i/(8+1) are reordered using sampled historical joint price/solar path
ranks. The rolling bank retains the latest 14 days of **completely matured** error
paths. At decision t, origin+72<=t is required. Future cached entries are filtered
out even during an earlier replay. Forecast weights remain frozen after 14 training
days; the initial error bank uses the next seven days.

Selection uses December 11–17 validation empirical CRPS, averaged over price and
solar after training-only standard-deviation normalization. This score concerns
the actual issued empirical distribution; no iid fair correction is used for
stratified ECC members. Risk weight remains 0.25 for all three scenario policies.
Rule quantiles selected on December validation are 0.4/
0.6. All choices are frozen for all three tests.

| variant | normalized_empirical_crps |
| --- | --- |
| fixed | 0.18 |
| rolling | 0.17 |
| ecc | 0.17 |

The generic simulation call records its requested risk_weight argument in raw
per-case metadata; that argument is ignored by point/rule/oracle branches.
The aggregate metrics table adds effective_risk_weight explicitly: zero for those
three and 0.25 for fixed/rolling/ECC. No controller action changed in this clarification.

## Sampling and price regimes

| Window | Role | Days | Negative intervals | Spikes >1000 | Min price | Max price |
| --- | --- | --- | --- | --- | --- | --- |
| december_stress | event stress | 7 | 206 | 12 | -999.99 | 14,001.01 |
| june_calibration | calendar | 14 | 29 | 0 | -5.01 | 199.67 |
| october_recent | calendar | 7 | 16 | 0 | -10.50 | 230.59 |

December 18–24 was selected from AEMO Q4 2025 Table 2 and corroborating AER reporting,
not from controller profits. It is an event-targeted retrospective stress week,
not a representative sample. June 1–14 and October 15–21 are fixed calendar tests.
New test dates are disjoint from the earlier 80-day and 28-day studies. No event
warning flag enters observations. This is a historical hindcast using a method
designed after prior research, not actual historical deployment.

## Economic outcomes: inventory-adjusted net value, AUD

| Controller | december_stress | june_calibration | october_recent |
| --- | --- | --- | --- |
| Validated rule | 64,898.92 | 53,327.46 | 42,668.35 |
| Point MPC | 94,417.23 | 56,972.45 | 45,597.79 |
| Fixed-bank risk MPC | 61,518.36 | 52,653.01 | 45,740.15 |
| Rolling-bank risk MPC | 48,020.28 | 52,072.80 | 40,957.72 |
| ECC-Q risk MPC | 51,394.39 | 56,412.68 | 45,388.50 |
| Hindsight | 183,831.99 | 73,061.36 | 55,822.67 |

### Increment above passive solar, AUD

| Controller | december_stress | june_calibration | october_recent |
| --- | --- | --- | --- |
| Validated rule | 9,205.69 | 4,653.91 | 952.63 |
| Point MPC | 38,724.00 | 8,298.90 | 3,882.07 |
| Fixed-bank risk MPC | 5,825.12 | 3,979.46 | 4,024.44 |
| Rolling-bank risk MPC | -7,672.95 | 3,399.25 | -758.00 |
| ECC-Q risk MPC | -4,298.84 | 7,739.13 | 3,672.79 |
| Hindsight | 128,138.75 | 24,387.81 | 14,106.95 |

Each separate block starts with 10 MWh and carries energy continuously through
all its days. Daily marks use one pretest inventory value and telescope to the
block total. Do not pool the deliberately selected stress week with calendar
periods to estimate annual profitability or success frequencies.

### Daily empirical downside and throughput

| window | kind | daily_cvar_loss_75_aud | worst_daily_incremental_aud | throughput_mwh |
| --- | --- | --- | --- | --- |
| december_stress | Validated rule | -386.24 | -71.11 | 382.86 |
| december_stress | Point MPC | 109.64 | -580.59 | 797.42 |
| december_stress | Fixed-bank risk MPC | 655.42 | -779.51 | 843.13 |
| december_stress | Rolling-bank risk MPC | 6,205.94 | -9,364.79 | 909.20 |
| december_stress | ECC-Q risk MPC | 5,242.06 | -8,653.48 | 770.72 |
| december_stress | Hindsight | -3,992.15 | 3,797.93 | 1,002.77 |
| june_calibration | Validated rule | -4.51 | -4.34 | 456.64 |
| june_calibration | Point MPC | -62.57 | -68.04 | 692.80 |
| june_calibration | Fixed-bank risk MPC | 72.40 | -111.24 | 784.83 |
| june_calibration | Rolling-bank risk MPC | 160.59 | -238.60 | 1,031.68 |
| june_calibration | ECC-Q risk MPC | -91.87 | 8.53 | 666.73 |
| june_calibration | Hindsight | -1,329.44 | 1,223.07 | 1,669.04 |
| october_recent | Validated rule | 134.11 | -226.62 | 234.21 |
| october_recent | Point MPC | 46.76 | -56.45 | 327.54 |
| october_recent | Fixed-bank risk MPC | 3.35 | -104.81 | 371.75 |
| october_recent | Rolling-bank risk MPC | 834.39 | -886.87 | 601.50 |
| october_recent | ECC-Q risk MPC | -80.77 | 59.59 | 245.38 |
| october_recent | Hindsight | -1,219.76 | 1,190.59 | 750.95 |

CVaR75 is a descriptive mean over the worst quarter of observed incremental daily
losses, with fractional tail mass handled explicitly. Lower loss is better; a
negative value means positive incremental returns even across that quarter on
average. It is neither a maximum-loss constraint nor a population risk guarantee.

## Forecast quality, with matched conventions

| Window | Method | Signal | linear coverage | weibull coverage | Mean width | Empirical CRPS | Normalized CRPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| december_stress | ecc | price | 0.48 | 0.65 | 113.40 | 100.18 | 0.12 |
| december_stress | ecc | solar | 0.68 | 0.75 | 5.95 | 1.66 | 0.31 |
| december_stress | fixed | price | 0.42 | 0.58 | 130.17 | 104.10 | 0.13 |
| december_stress | fixed | solar | 0.72 | 0.78 | 6.35 | 1.81 | 0.33 |
| december_stress | rolling | price | 0.55 | 0.70 | 345.63 | 104.89 | 0.13 |
| december_stress | rolling | solar | 0.71 | 0.78 | 6.38 | 1.77 | 0.33 |
| june_calibration | ecc | price | 0.68 | 0.82 | 63.20 | 12.44 | 0.36 |
| june_calibration | ecc | solar | 0.82 | 0.88 | 5.18 | 1.03 | 0.25 |
| june_calibration | fixed | price | 0.59 | 0.76 | 86.56 | 16.08 | 0.47 |
| june_calibration | fixed | solar | 0.79 | 0.84 | 5.79 | 1.23 | 0.30 |
| june_calibration | rolling | price | 0.69 | 0.83 | 108.75 | 14.47 | 0.42 |
| june_calibration | rolling | solar | 0.81 | 0.87 | 5.60 | 1.15 | 0.28 |
| october_recent | ecc | price | 0.65 | 0.83 | 96.21 | 15.83 | 0.39 |
| october_recent | ecc | solar | 0.58 | 0.67 | 3.01 | 1.79 | 0.28 |
| october_recent | fixed | price | 0.52 | 0.69 | 65.22 | 15.08 | 0.37 |
| october_recent | fixed | solar | 0.68 | 0.78 | 4.93 | 1.60 | 0.25 |
| october_recent | rolling | price | 0.70 | 0.84 | 606.70 | 27.10 | 0.66 |
| october_recent | rolling | solar | 0.65 | 0.75 | 3.95 | 1.72 | 0.27 |

CRPS is scored on the same eight-member empirical forecast for every method.
Coverage must be compared within the same endpoint convention. Width and coverage
alone can be improved by over-widening, so they do not replace proper scores.
Hourly origins have overlapping six-hour targets and are not independent trials.
A joint normalized-score improvement can be driven mainly by solar; inspect the
individual price and solar rows before calling it a price-forecast improvement.
Rank coupling does not establish multivariate extreme-event calibration.

## What happened during the spikes

Exact accounting by price regime is in event_attribution.csv. The event action
figure shows prices, pre-action stored energy, signed battery power and cumulative
incremental cash for the two externally identified event days. Spike snapshots
include the issued point/scenario first-step forecasts and scenario price ranges,
which were unavailable as realized prices when actions were chosen.

The financial difference may combine mean/bias changes, tail representation,
price/solar dependence, and conservative all-path feasibility. The latter can
curtail low-path solar to protect high-path headroom with a shared fraction.
This study does not isolate each of those mechanisms. It does isolate calibration
variants at the same risk weight, actuator, physics and information boundary.
Statistical price forecasts are not truncated to market limits in this matched
comparison; extreme forecast ranges are retained in the snapshots. All financial
accounting uses actual historical prices, not those forecast scenarios.

## Verification

Independent audit passed **18 controller/block results,
48,384 executed intervals, 224 archive hashes**,
and **34,776 error-access records**. Every recorded
latest target precedes its decision. Checks cover source fingerprints, validation
selection, test disjointness, battery dynamics, power/connection limits, cash,
inventory continuity, empirical CVaR and hindsight bounds. Unit tests reproduce
the finite-ensemble measurement effect, enforce maturation and future-input
invariance, and check ECC marginal quantiles and historical rank templates.

All hypothetical reserve income remains excluded. Solar is scaled dispatched
telemetry rather than unconstrained available sunlight. No live bid clearing,
direct RL training, emissions result or financial return guarantee is claimed.

## Research implication

Forecast scoring and calibration should be evaluated alongside the downstream
control objective. The stress case is evidence against assuming that a better
bulk distribution score and a CVaR penalty automatically protect battery value.
The next method comparison should separate decision-focused forecasting and
bounded feedback recourse from pure marginal calibration, with market-consistent
forecast support and new evaluation blocks. Preserve this negative stress result
as a benchmark rather than retuning until it disappears.

## Artifacts

- [Coverage interpretation correction](coverage_correction.md)
- [Unchanged old paths, two endpoint conventions](figures/coverage_measurement_correction.png)
- [Value above passive solar](figures/value_comparison.png)
- [December spike actions and incremental cash](figures/december_spike_actions.png)
- [Forecast quality](figures/forecast_quality.png)
- [Metrics](metrics.csv), [daily values](daily_values.csv), [forecast summary](forecast_summary.csv)
- [Spike decision snapshots](spike_decision_snapshots.csv), [event accounting](event_attribution.csv)
- [Frozen selection](selected.json), [independent verification](verification.json)
- [Source/runtime specification](run_spec.json), [reproduction guide](../../README.md)
