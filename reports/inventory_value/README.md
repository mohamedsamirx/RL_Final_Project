# Inventory-dependent reserve continuation value: held-out experiment

## Material Passport

Prepared 26 October 2026. This is a **retrospective held-out study with local
chronological fitting**, not a prospective market trial. Its historical dates
were unprocessed and fixed before acquisition; global method design was informed
by later-calendar prior work. No outcome-driven model/parameter selection occurred.
Course/poster/customer tasks are outside this milestone, and prior results stay
unchanged.

**Answer:** this ridge value-curve implementation does not show a consistent
learning advantage. Context conditioning improves global value-target error in
both weeks, but its economic advantage over the unconditioned curve is negligible
in February and negative in June. Extra inventory shape beyond the contextual
scalar adds little. The complete controls prevent attributing an energy-planner
change to learned reserve valuation.

## Primary contrasts

Operating-value differences in AUD. Each entry is mean [min,max] over three
predeclared IID engineering activation paths on the same market week. Ranges
are not confidence intervals or three independent market weeks.

| Week | Contextual curve − mean curve | Contextual curve − contextual scalar | Contextual curve − fixed mark |
| --- | --- | --- | --- |
| February | +0.76 [+0.44, +1.39] | +1.23 [-0.12, +2.17] | +17.89 [+14.66, +23.60] |
| June | -27.59 [-42.88, -9.65] | +0.06 [+0.06, +0.06] | -5.55 [-13.57, -1.55] |

![Primary contrasts](primary_learning_contrasts.png)

The primary effects are computed within identical forecast, conditional energy
planner and realized activation path. Different delivered reserve changes future
SOC, so later energy actions can differ through feedback. The none condition
retains the same assumed activation probability; it is a placebo/misspecification
condition rather than a controller given advance knowledge of no calls.

## Full policy comparison

Inventory-adjusted gross operating value uses realized cash less modeled wear
plus the **same training-median inventory mark** for every method. Predicted
learned values are never added to reported revenue. IID means average three
synthetic paths; this is not an estimate of actual NEM reserve activation profit.

### February 17–23, 2025

| Method | No calls | IID mean | IID range | IID mean − energy-only |
| --- | --- | --- | --- | --- |
| Energy-only MPC | 10,336.72 | 10,336.72 | [10,336.72, 10,336.72] | +0.00 |
| Joint nominal MPC | 10,457.31 | 10,461.47 | [10,446.48, 10,474.63] | +124.75 |
| Capacity-only filter | 10,392.78 | 10,394.12 | [10,383.50, 10,401.97] | +57.40 |
| Delivery cash only | 10,407.64 | 10,407.61 | [10,394.24, 10,416.83] | +70.89 |
| Fixed inventory mark | 10,371.95 | 10,373.23 | [10,362.67, 10,381.14] | +36.51 |
| Mean linear value | 10,371.70 | 10,372.98 | [10,362.42, 10,380.89] | +36.26 |
| Mean value curve | 10,385.98 | 10,390.36 | [10,385.83, 10,395.16] | +53.64 |
| Contextual linear value | 10,386.54 | 10,389.89 | [10,384.10, 10,394.92] | +53.17 |
| Contextual value curve | 10,386.42 | 10,391.12 | [10,386.27, 10,396.55] | +54.40 |

### June 23–29, 2025

| Method | No calls | IID mean | IID range | IID mean − energy-only |
| --- | --- | --- | --- | --- |
| Energy-only MPC | 220,924.42 | 220,924.42 | [220,924.42, 220,924.42] | +0.00 |
| Joint nominal MPC | 214,421.86 | 214,351.16 | [214,181.50, 214,444.76] | -6,573.26 |
| Capacity-only filter | 221,238.04 | 221,290.22 | [221,250.83, 221,358.90] | +365.81 |
| Delivery cash only | 221,236.92 | 221,293.12 | [221,249.71, 221,357.79] | +368.70 |
| Fixed inventory mark | 221,242.80 | 221,297.88 | [221,252.26, 221,363.66] | +373.46 |
| Mean linear value | 221,295.13 | 221,344.98 | [221,299.01, 221,409.69] | +420.56 |
| Mean value curve | 221,277.80 | 221,319.91 | [221,260.36, 221,392.36] | +395.50 |
| Contextual linear value | 221,241.18 | 221,292.26 | [221,250.65, 221,362.04] | +367.84 |
| Contextual value curve | 221,241.25 | 221,292.32 | [221,250.71, 221,362.11] | +367.91 |

![Policy baselines](policy_baselines.png)

### Why a large headline gain would be misleading

For the contextual curve versus joint nominal MPC, the identity below separates
switching to energy-first planning from the fixed delivery-value control and the
additional learned curve. The terms are differences of means on the same paths.

| Week | Energy-first change | Fixed-value reserve filter | Learned curve beyond fixed | Total vs joint |
| --- | --- | --- | --- | --- |
| February | -124.75 | +36.51 | +17.89 | -70.35 |
| June | +6,573.26 | +373.46 | -5.55 | +6,941.16 |

In June, most of the apparent contextual-curve gain over joint MPC already
exists for energy-only MPC. It is not a learned inventory-value gain. In February,
joint nominal MPC remains stronger than the energy-first filters. The known
delivery-cash and average-linear controls also remain visible; the contextual
curve is not the best method in either week. These are policy-class and
conditional realized differences, not a claim that joint optimization is
intrinsically inferior or reserve access has negative optimal value.

### The June scheduling loss also exists without activation

| Joint − energy-only, no calls | Battery schedule cash | Curtailment cash | Reserve capacity cash | Wear + inventory | Total |
| --- | --- | --- | --- | --- | --- |
| February | +28.36 | +27.40 | +61.55 | +3.28 | +120.59 |
| June | -7,208.85 | -65.28 | +836.00 | -64.43 | -6,502.56 |

The June zero-call loss is AUD 6,502.56: battery scheduling cash loses AUD 7,208.85
while capacity payments add AUD 836.00. The combined energy-export difference on
the 62 price intervals at or above AUD 1,000/MWh is −AUD 7,387.00; other intervals
partly offset it. The component ledger reconciles exactly. Activation consumption
cannot explain a loss in a zero-activation comparison. This identifies a joint
energy-scheduling/forecast issue worth investigating; it does not identify its
unique cause or establish that a particular new planner will fix it.

## Value-prediction evidence and limits

At 24 fixed complete-horizon origins per block, hindsight energy-only continuation
curves are computed after controller outcomes, without refitting. They measure
prediction of that six-hour target, not true infinite-horizon joint value.

| Week | Mean-curve RMSE | Contextual-curve RMSE | Contextual MSE reduction |
| --- | --- | --- | --- |
| February 2025 | 405.61 | 313.71 | 40.18% |
| June 2025 | 11,685.22 | 7,569.68 | 58.04% |

![Value error](value_prediction_error.png)

A post-outcome diagnostic in `value_margin_diagnostics.csv` also checks bounded
one-call depletion differences and a one-step reserve-margin proxy at the
energy-only reference state. It uses hindsight continuation with issued current
forecasts held fixed. Its regret is not realized episode regret or a deployable
oracle policy. Only 19/24 February and 9/24 June probe states permit reserve.
Those diagnostics can improve even when closed-loop financial value does not;
they cannot identify a single failure cause.

The learner has only 51 coarse, nonoverlapping six-hour teaching origins per block,
21 SOC knots and fixed ridge alpha=100. Labels describe energy/solar continuation
and exclude future reserve income/activation. Sparse data, that proxy mismatch,
the ridge class, low reserve exposure and the energy-first restriction remain
plausible limitations, not individually proven causes. Fitting adjacent value
differences with the same linear ridge operator is algebraically equivalent to
differencing fitted curves; simply relabeling the target would not fix it.

## Data and activation

| Week | Minimum energy price | Maximum energy price | Intervals ≥ AUD 1,000/MWh | Negative intervals |
| --- | --- | --- | --- | --- |
| February 2025 | -40.01 | 299.98 | 0 | 563 |
| June 2025 | -20.51 | 16,142.05 | 62 | 25 |

![Every input signal](input_signals.png)

AEMO NSW1 prices and NYNGAN1 observed SCADA are joined without interpolation,
with solar scaled 20/102. Each test has 2,016 five-minute interval ends in fixed
NEM UTC+10, 00:05 through next-day 00:00. Each local fit uses 14 earlier days,
followed by seven days of causal context. Neither test overlaps any prior
processed window in the saved exposure inventory. Six raw archive hashes are
checked; these are consolidated observations, not reconstructed publication vintages.

The Bernoulli full-interval activation model has declared pi=1/96 and seeds
1701/1702/1703 per block. It is independent of prices/time by construction. The
three paths are shared across methods and are never supplied as future policy
information. Actual FCAS event rates, request ramps, acceptance and compliance
are not inferred. The five-minute full-call guard is a model envelope, not a
statement of the mandatory R6 service duration.

## Method and verification

The common energy-only MPC uses a fixed six-hour forecast horizon even at the
scoring boundary. A reserve filter evaluates current capacity/activation cash,
wear, extra curtailment and expected continuation depletion. Mean/context x
linear/curve controls separate conditioning from inventory shape. Capacity-only,
delivery-cash, fixed-mark and joint nominal controls give simpler alternatives.
All hyperparameters and paths were fixed before outcomes. There is no test-winner
selection, source replacement or course-site update.

The separate audit passes **66 actual trajectories / 133,056 intervals** and
**112,896 exact reserve-filter checks**. There are 72 logical cells, including six
zero-reserve physical/cash aliases; their exogenous request columns are not
asserted identical. Exact-state caching uses **9,368 unique
planning solves** and **123,688 cache hits**. It never rounds SOC.
All **12,518 original solver certificates** pass,
including 2,142 training teachers and 1,008 held-out teacher probes. High-relative-
gap records needing absolute certificates: 0.

Audit checks include raw/source hashes, previous input preservation, local
chronology, restored initial inventory marks, reproduced ridge coefficients,
shared forecasts, every cache identity, every scalar reserve optimum, physical
delivery, cash/activation/wear, daily aggregation and terminal marking. Here
“separate” means another accounting/optimization-check implementation in this
repository, not external replication. The initial parser-audit failure is kept:
saved SOC/query files need round-trip float parsing, while model inputs must use
the same default parser as the frozen runner. Exact model equality was preserved
rather than relaxed, and no controller result was changed.

```bash
PYTHONPATH=src python scripts/download_inventory_value.py
PYTHONPATH=src python scripts/run_inventory_value.py
PYTHONPATH=src python scripts/verify_inventory_value.py
PYTHONPATH=src python scripts/diagnose_inventory_value.py
PYTHONPATH=src python scripts/report_inventory_value.py
PYTHONPATH=src pytest -q
```

The runner intentionally refuses to overwrite an existing run specification or
silently rebuild a partial optimization cache. Reproduce in an isolated checkout
with a fresh output directory, retaining the committed design/config/protocol.
Raw data/market CSVs remain ignored; manifests, fitted arrays, curves, actual
trajectories, query mappings and original solver records are retained.
For the full old-input-preservation audit, the previous processed data caches
listed in `design_lock.json` must also be restored; they are not contained in
the Git repository. The new-window downloader alone does not recreate that
entire prior research history. Numerical generation of this study uses only its
own two windows and unchanged source modules. No new isolated end-to-end
environment reproduction is claimed here.

See the [frozen protocol](../../docs/inventory_value_protocol.md) and
[primary-source review](../../docs/research/inventory_value_review.md). SOC-dependent
opportunity values and value-function prediction are established ideas. This
implementation adapts them to a controlled first-action reserve filter; it is
not a reproduction of the cited neural/DP/market-clearing methods or a new
theoretical breakthrough. Stronger joint activation-aware planning and learning
decision-relevant depletion values are possible next hypotheses, not validated
methods. Two price weeks and three paths cannot establish broad reliability,
significance, commercial profit, emissions savings or a universal method ranking.
