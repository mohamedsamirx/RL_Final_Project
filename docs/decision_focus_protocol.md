# V2 decision-focused comparison protocol

Configuration and pre-training freeze timestamp: configs/decision_focus.json.
V1 is preserved by annotated Git tag v1-research-baseline, pointing to 09b670c.
GPT_Notes/v2.md is retained unchanged. This milestone implements the note's
immediate decision-focused comparison; the limited FCAS experiment follows it.

## Question and controlled comparison

Does changing the price-learning objective from prediction error to an
optimization-derived decision surrogate improve closed-loop battery value?

A and C use the SAME point MILP, lag/clock observations, price support, asset,
solar forecaster, terminal value, physical projection and held-out trajectories.
Only the learned price weights/checkpoint selection differ. B intentionally uses
a probabilistic-score-selected scenario pipeline; its all-path optimization
restriction remains an explicit method difference, not a physical asset change.

## Dates and exposure

| Window | Train | Initial calibration | Validation | Test |
|---|---|---|---|---|
| November stress regression | Oct 28–Nov 10, 2025 | Nov 11–17 | Nov 18–24 | Nov 25–Dec 1 |
| March calendar | Feb 1–14, 2026 | Feb 15–21 | Feb 22–28 | Mar 1–14 |
| June calendar | May 18–31, 2026 | Jun 1–7 | Jun 8–14 | Jun 15–28 |

The new controllers never fit or select on these test labels. The stress event
is externally documented by AER/AEMO and its prices already appeared in a prior
study's training history. It is therefore a disclosed retrospective REGRESSION
stress test, not pristine unseen market data. The two calendar test blocks are
new controller holdouts. Test dates must not overlap earlier evaluated dates.
Method design itself follows previous project evidence; no prospective deployment
claim is made.

## Forecasts, learning and selection

Ridge alpha 100 provides the common initialization and solar forecaster, fitted
on the first 14 days. All forecasters use the same normalized 18 lag/clock features;
the linear price map has a bias, for 19x72 parameters. Price bounds are -1000 to
20300 AUD/MWh for every online method in these financial-year windows.

SPO+ training uses complete training horizons at two-hour origins and rotates
energy contexts 2,10,18 MWh. Realized training prices label the offline cost oracle.
No target with index >=train_end is allowed. The reflected costs 2*prediction-truth
are intentionally unbounded auxiliary costs, not forecasts. See the research note
for the price-gradient derivation, finite-difference check and limits of the surrogate.

Two Adam learning rates, 0.1/1.0, six epochs and checkpoints at 0/1/3/6 are fixed.
The zero-epoch initialization is a valid fallback. Anchor-gradient weight 0.001,
optimizer constants, gradient clipping and energy contexts are predeclared.
One seed is used; no statistical-stability claim follows.

Only November validation selects global hyperparameters:

- C checkpoint: highest closed-loop inventory-adjusted validation value.
- C forecast ablation: lowest validation price MSE from the SAME checkpoints.
- D ridge ablation: highest validation value across ridge alphas 1/100/10000.
- B scenario family: lowest validation joint normalized empirical CRPS across
  fixed/rolling/ECC. Its risk weight stays 0.25; eight paths and CVaR75 are unchanged.
- Rule thresholds: highest validation value on the existing 3x3 quantile grid.

All choices freeze before any test replay. Each later window trains its own
weights on its own earlier training days with these fixed choices. Solar weights
remain alpha-100 ridge for A, C and D, so alpha selection changes prices alone.
Validation forecasts are scored only when their entire horizon stays in validation.

## Economics and outputs

Terminal price is the median of each window's TRAINING prices, fixed for training
teachers, validation and tests, common to every controller. Report cash and inventory
change separately. A block begins with 10 MWh and never resets overnight. Wear,
connection limits and efficiencies are unchanged. Reserve income is excluded.

Save training logs, checkpoint arrays (not pickle), training-target boundaries,
validation scores, selection, every test interval, daily inventory-aware values,
forecast scores, price-support clipping and source/data hashes. Report mean,
downside and worst day without pooling stress and calendar samples into an annual
profit claim. Any parameter-equivalent methods are labelled; they are not independent
replications.

## Data recovery, without interpolation

March's daily DispatchIS archive lacks 21 evening intervals on March 10; its daily
SCADA feed lacks 20 readings. Recover exact records from AEMO's consolidated March
DISPATCHPRICE and DISPATCH_UNIT_SCADA archives. Compare overlapping daily/monthly
price and SCADA values and require concordance before filling only absent rows.
Record URLs, hashes, repaired timestamps, counts and overlap differences.

This reconstructs historical values, not their real-time publication vintage.
Event-time causality assumes prior-interval prices/telemetry observable; revised
publication latency is not established. No input interpolation, test-date replacement
or silent dropping of missing intervals is permitted.

## Completion boundary

This is supervised decision-focused learning inside MPC, not a directly trained
RL policy. It completes V2's immediate learning milestone, not the full proposed
joint-market project. FCAS capability, activation accounting and enablement remain
separate validation work; the website follows a stable final research narrative.
