> **Coverage interpretation corrected:** the earlier 54–59% figures depend strongly on the eight-member quantile convention. See [the reproduced measurement audit](../calibration/coverage_correction.md). Trading results are unchanged.

# Uncertainty-aware control: research and held-out results

Completed 2026-10-24. This experiment follows a targeted primary-source review and
uses **28 new held-out days**, disjoint from the previous 80-day study. It reports
all outcomes, including failures of the uncertainty model or tuned baseline.

## Main finding

Scenario risk MPC **outperformed point MPC by AUD 1,980.74** in total
inventory-adjusted value. Point MPC totals **AUD 90,234.53**; scenario
risk MPC totals **AUD 92,215.27**. The validation-tuned rule totals
**AUD 81,934.82**, compared with **AUD 81,003.43**
for the original rule (difference AUD +931.38).

The selected CVaR penalty adds only **AUD 444.07** over
risk-neutral scenario MPC. The bootstrap-mean change alone adds AUD
1,203.14 over point MPC. Do not attribute the
whole scenario-versus-point gain to risk aversion.

Pooled worst-quarter daily loss improves relative to point MPC, but the **single
worst daily incremental result is worse** for scenario risk MPC. CVaR at 0.75 is
an average over a quarter of observed days, not a maximum-loss constraint. May
and September also reverse the point-versus-scenario ranking. Neither new test
block has prices above AUD 1,000/MWh, so these data do not establish price-spike
robustness.

These are two separate continuous 14-day replays, each initialized at 10 MWh.
Do not pool these financial totals into the earlier study: the forecast fit is now
strictly separated from calibration and the fractional curtailment actuator is
matched across all new MPC comparators.

## Research and implementation

[Research review](../../docs/research/uncertainty_review.md) covers scenario-MPC
positive/negative evidence, multivariate scenario dependence, newer probabilistic
forecasting and explicit realized-response models. Sources distinguish full-text
reading from abstract screening. [Frozen protocol](../../docs/uncertainty_protocol.md)
and [configuration](../../configs/uncertainty.json) document the exact choices.

- Forecast training: 14 days, ridge alpha 100, six-hour horizon.
- Calibration: next 7 days, 163 complete held-out joint price/solar error paths.
- Controller validation: next 7 days; tests: May 1–14 and September 1–14.
- Eight whole residual paths sampled by time-of-day, preserving cross-signal and
  lead-time dependence within each sampled path. No artificial price-spike injection.
- Every planned charge/discharge/curtailment fraction is shared across paths.
  This is a conservative non-anticipative open-loop plan, with feedback at each
  new solve. It is not a full multistage scenario tree or per-path perfect foresight.
- Only May validation selects controller parameters. Selected CVaR weight:
  **0.25**. Rule charge/discharge quantile levels:
  **0.25/0.6**. Both are frozen for both tests.

## Economic and empirical downside results

CVaR below is the mean of the worst quarter of the **observed daily incremental
losses**. Negative values mean the worst-quarter days still earned positive
incremental value on average; lower loss is better. It is an empirical descriptive
statistic over 28 days, not a population guarantee or a confidence interval.

| Controller | Total net AUD | Battery increment AUD | Mean daily increment AUD | Empirical daily loss CVaR75 AUD | Worst daily increment AUD |
| --- | --- | --- | --- | --- | --- |
| Original rule | 81,003.43 | 15,269.37 | 545.33 | 0.00 | -0.00 |
| Sign-aware rule | 80,891.81 | 15,157.76 | 541.35 | 4.39 | -23.60 |
| Validation-tuned rule | 81,934.82 | 16,200.76 | 578.60 | 18.46 | -99.75 |
| Point MPC | 90,234.53 | 24,500.47 | 875.02 | -146.35 | -46.75 |
| Bootstrap-mean MPC | 91,437.68 | 25,703.62 | 917.99 | -198.68 | -195.97 |
| Scenario neutral MPC | 91,771.20 | 26,037.14 | 929.90 | -224.13 | -151.72 |
| Scenario risk MPC | 92,215.27 | 26,481.22 | 945.76 | -231.19 | -184.63 |
| Hindsight | 124,078.11 | 58,344.05 | 2,083.72 | -1,457.42 | 1,136.94 |

### Per-window inventory-adjusted net value, AUD

| Controller | may_uncertainty | september_uncertainty |
| --- | --- | --- |
| Original rule | 40,893.90 | 40,109.53 |
| Sign-aware rule | 40,845.05 | 40,046.77 |
| Validation-tuned rule | 40,905.77 | 41,029.05 |
| Point MPC | 47,910.81 | 42,323.72 |
| Bootstrap-mean MPC | 44,837.39 | 46,600.28 |
| Scenario neutral MPC | 44,983.15 | 46,788.05 |
| Scenario risk MPC | 45,008.69 | 47,206.58 |
| Hindsight | 61,252.78 | 62,825.32 |

### Per-window empirical daily loss CVaR75, AUD (lower is better)

| Controller | may_uncertainty | september_uncertainty |
| --- | --- | --- |
| Original rule | -0.00 | 0.00 |
| Sign-aware rule | 2.34 | 5.96 |
| Validation-tuned rule | 37.86 | -168.62 |
| Point MPC | -211.48 | -83.93 |
| Bootstrap-mean MPC | 2.25 | -649.28 |
| Scenario neutral MPC | -9.00 | -699.46 |
| Scenario risk MPC | -10.86 | -711.21 |
| Hindsight | -1,336.88 | -1,767.28 |

The passive solar counterfactual exports min(realized solar, connection limit).
Cash and final-minus-initial inventory are recorded separately. Daily inventory
marks telescope to each block's total; there is no daily energy reset.

## Forecast diagnostics

Nominal central-75% bootstrap intervals are assessed at hourly origins. Coverage,
width and point MAE are weighted by the number of forecast leads. Adjacent
six-hour forecasts overlap, so observations cannot be treated as independent.

| Window | Signal | Hourly origins | Central75 coverage | Mean interval width | Point MAE |
| --- | --- | --- | --- | --- | --- |
| may_uncertainty | price | 336 | 0.59 | 58.16 | 17.02 |
| may_uncertainty | solar | 336 | 0.84 | 5.01 | 1.88 |
| september_uncertainty | price | 336 | 0.54 | 36.71 | 26.74 |
| september_uncertainty | solar | 336 | 0.67 | 3.85 | 2.49 |

The bootstrap is not conformal prediction. The seven-day error library can be
biased, stale or miss extreme events. Marginal coverage does not establish joint
path calibration. More scenarios do not manufacture missing tail information.

## Test price regimes

| Window | Days | Negative intervals | Spikes above 1000 | Minimum price | Maximum price |
| --- | --- | --- | --- | --- | --- |
| may_uncertainty | 14 | 86 | 0 | -8.29 | 217.82 |
| september_uncertainty | 14 | 419 | 0 | -18.51 | 299.99 |

Dates were fixed before new test outcomes. No further event-driven date extension
was added. A lack of spikes in these tests would limit any spike-robustness claim.

## What the ablations mean

- Original/sign-aware/tuned rules separate threshold tuning from curtailing solar
  when the **previous** price is negative. Tuning can overfit validation and is
  not guaranteed to improve a new block.
- Point versus bootstrap-mean separates a residual mean adjustment from the
  original point forecast.
- Bootstrap-mean versus scenario-neutral changes the supplied uncertainty and
  all-path feasibility constraints, not just a risk penalty.
- Scenario-neutral versus scenario-risk uses the same paths and constraints,
  isolating the selected CVaR penalty. Report mean and downside together.

| Change | Net difference AUD |
| --- | --- |
| Sign-aware minus original rule | -111.62 |
| Tuned minus sign-aware rule | 1,043.00 |
| Bootstrap mean minus point | 1,203.14 |
| Scenario neutral minus bootstrap mean | 333.52 |
| Scenario risk minus scenario neutral | 444.07 |

These financial differences distinguish which implemented changes helped or hurt.
They do not identify a causal mechanism outside this simulator. In particular,
the neutral-versus-mean comparison changes joint price/solar objective dependence
as well as all-path constraints; it does not isolate conservatism alone.

All-path feasibility with a common curtailment fraction is conservative: guarding
high-solar headroom can curtail too much solar on low paths. That can reduce value
independently of CVaR. Therefore a negative result here is not proof that all
stochastic MPC, calibrated distributions or multistage recourse are ineffective.
The planner's eight scenarios have only two effective CVaR tail paths at alpha
0.75; it is not 95%-tail protection. The planning objective penalizes incremental
battery loss rather than allowing exogenous solar income to conceal it.

## Verification and remaining limits

Independent audit passed: **16 controller/block runs,
64,512 executed intervals, 168 archive hashes**,
calibration-library reconstruction, training/calibration/validation separation,
disjoint new test timestamps, validation-only selection, physical constraints,
cash/inventory accounting, independent daily CVaR and hindsight bounds.

Regression tests include deterministic equivalence for one scenario, duplicate-
path/permutation invariance of the objective, the CVaR loss sign, physical
feasibility, causal sampling, and a counterexample showing why independent
per-path optimization earns unavailable foresight. These verify the implemented
approximation, not a theorem about real-market profits or forecast calibration.

Solar remains scaled dispatched telemetry. Reserve income and live bid clearing
are excluded. No direct RL policy was trained in this experiment. No significance,
coverage, emissions, annual-return or operational-compliance guarantee is claimed.
Per-step latency excludes batched forecast preparation; oracle preparation is
excluded from its per-step timing. Source/runtime specifications and raw hashes
are retained. Prior reports and sources remain preserved.

## Next research decision

The immediate priority is **better joint forecast calibration**, followed by
fresh spike-regime stress tests. Nominal central-75% price coverage is only about
59% in May and 54% in September. A larger or causally rolling mature-error library,
and time-series-adapted calibration, should be validated before interpreting the
scenario CVaR as trustworthy risk information. Use the ablations to distinguish
this calibration issue from conservative open-loop feasibility or the risk penalty. A sensible
next candidate is a better-calibrated joint forecast with an explicit bounded
feedback policy or a genuine non-anticipative scenario tree. Compare it on new
holdouts against the strongest current point MPC and tuned rule; do not keep
adding risk penalties until one happens to win. SAC can use the same frozen
physical environment if the final course scope calls for direct RL.

## Artifacts

- [Value comparison](figures/value_comparison.png)
- [Empirical risk–return comparison](figures/risk_return.png)
- [Validation selection](figures/validation_selection.png)
- [Issued forecast example](figures/forecast_example.png)
- [Full metrics](metrics.csv), [daily values](daily_values.csv), [summary](summary.csv)
- [Forecast diagnostics](forecast_summary.csv), [test regimes](test_regimes.csv)
- [Frozen selection](selected.json), [independent audit](verification.json)
- [Source/runtime spec](run_spec.json), [reproduction guide](../../README.md)
