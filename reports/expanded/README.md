# Expanded experiment results — 2026-10-24

## Main finding

Across three predeclared held-out weeks, validation-selected ridge MPC has net
value **AUD 83,543.35**, compared with **AUD 76,911.46**
for the rule: a difference of **AUD +6,631.89 (+8.6%)**. These totals
sum three separate weekly replays, each starting at 10 MWh. They are not a single
continuous 21-day trajectory or annual revenue estimates.

The October spike failure does not generalize unchanged to these seasonal samples.
That does not erase the failure: a controller can perform well in these weeks and
still miss an exceptional price event. Compare both reports together.

## What was frozen and evaluated

84 calendar days acquired: the first 28 days of January, April and July 2026.
Per window: 14 train, 7 validation, 7 held-out test days. Total newly held-out
observations: **6,048 five-minute intervals**, covering 21 days in three blocks.
Seven controllers ran on every test interval. Data, dates and settings were fixed
before inspecting new test cash. Each window's forecast uses only its preceding
training and validation observations. [Full protocol](../../docs/expanded_protocol.md).

Primary experiment: solar plus battery energy control, with **reserve earnings
excluded**. Solar remains scaled measured NYNGAN1 telemetry, not unconstrained
solar availability. Therefore curtailment recovery and regulatory FCAS compliance
remain unsupported claims.

January validation selected **6 hours** and planning terminal
multiplier **1**. Those planning settings were frozen
for all test weeks. Forecast alpha was selected on each local validation set,
then refit through validation. No test-profit tuning was performed. The winning
January validation configuration exceeds the runner-up by only AUD
5.15; do not treat it as a stable universal optimum.

## Net value, including common inventory adjustment (AUD)

| Controller | january | april | july | Total three weeks |
| --- | --- | --- | --- | --- |
| Rule | 24,096.56 | 20,783.63 | 32,031.27 | 76,911.46 |
| Persistence | 20,952.37 | 18,037.40 | 31,461.21 | 70,450.98 |
| Persistence + tie rule | 22,119.95 | 18,683.61 | 31,885.04 | 72,688.59 |
| Previous day | 17,823.72 | 20,856.31 | 33,428.16 | 72,108.19 |
| Ridge 2 h | 24,690.21 | 23,203.27 | 34,084.35 | 81,977.83 |
| Ridge selected | 25,236.89 | 23,878.52 | 34,427.95 | 83,543.35 |
| Hindsight | 34,094.37 | 27,588.62 | 43,392.55 | 105,075.54 |

Cash-only figures, terminal adjustments, throughput and timing are in metrics.csv.
Every controller is scored with the same local pretest median inventory price,
even when its internal planning terminal multiplier differs. The passive solar
counterfactual exports measured-profile output up to the connection limit, with
no battery and no price-responsive curtailment.

## Paired comparisons

| Window | Selected ridge minus rule (AUD) | Selected minus 2h ridge (AUD) |
| --- | --- | --- |
| january | 1,140.33 | 546.68 |
| april | 3,094.88 | 675.24 |
| july | 2,396.68 | 343.60 |

Total incremental battery value above passive solar: selected ridge AUD
24,531.54, rule AUD 17,899.65. This is a
modeled increment, not a real plant's realized profit or a return after capital costs.

## Price regimes in the untouched test weeks

| window | negative_price_intervals | spike_intervals | min_price | max_price |
| --- | --- | --- | --- | --- |
| january | 203 | 0 | -38.16 | 237.84 |
| april | 64 | 0 | -3.64 | 124.54 |
| july | 37 | 0 | -8.77 | 311.91 |

The >AUD 1,000/MWh threshold is descriptive. Dates are not filtered by this
classification, and no price-regime-specific controller was tuned after the fact.
Event attribution is in event_attribution.csv; ordinary and spike cash sum to
cash-only total. These strata are observational, not causal treatment effects.

## Interpretation and next research experiment

The October audit identifies inventory depletion, forecast mistakes, and a flat-
forecast planning tie. The tie comparator is retained alongside the original
persistence baseline; it is not silently substituted into the old results.
[Read the spike diagnosis](../diagnostics/README.md).

A six-hour learned forecast improves the selected controller's planning scope,
but horizon and terminal choices alone are not a demonstrated cure for rare
spikes. The next controlled research experiment should test **joint scenario
forecasts with non-anticipative MPC**, asking whether they preserve useful
inventory around uncertain events without sacrificing excessive ordinary-period
value. Compare against the rule, original/tie-controlled persistence, and both
ridge variants on new held-out blocks. If a direct-RL component is required for
the course, add SAC against this frozen simulator and benchmark rather than
changing the market assumptions at the same time.

Only three test weeks are available. We do not report significance tests, tight
confidence intervals, CVaR guarantees, market-shift robustness or annualized gains.
The historical study follows an already-explored October pilot; it is not a
prospective live trading test. Forecast MAE tables retain each model's horizon:
2h and 6h MAE should not be ranked as if they predict identical targets at identical
lead times. Oracle timing excludes its initial full-window solve and is not
comparable to online-controller per-step latency.

## Verification and reproducibility

Independent audit: **21 controller runs,
42,336 executed intervals, 168 archive
hashes**, physical constraints, cash accounting, inventory continuity, source
fingerprints and hindsight upper bounds passed. Tiny floating-point capacity
values near zero are checked with explicit numerical tolerances.

- [Economic comparison figure](figures/comparison.png)
- [January validation grid](figures/selection_grid.png)
- [All signals and chronological splits](figures/signals.png)
- [Metrics](metrics.csv), [daily inventory-aware values](daily_values.csv)
- [Forecast errors](forecast_metrics.csv), [event attribution](event_attribution.csv)
- [Frozen selection](selected.json), [source/runtime specification](run_spec.json)
- [Independent verification](verification.json)

Run commands are in the root README. Per-window/controller trajectories and
completion checkpoints are stored in this folder. Original pilot artifacts are
preserved under ../archive/pilot_v1.
