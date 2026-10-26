# V4 controlled mechanism study

## Material Passport

Mode: executed experiment + descriptive validation. Prepared 25 October 2026
(America/Toronto). The December/March outcomes were already observed when this
protocol was specified. **These are exploratory mechanism runs, not new holdouts.**
No prior scientific result, selected model or course presentation was overwritten.
No customer/product work, audience change or external submission was performed.

The study isolates forecast replacement, the price–solar cross-moment, the solar
connection envelope and CVaR. All new cells share one causal ECC bank per block.
All 24 specified new runs completed; no value-driven stopping or selection occurred.

## Complete controlled design

M uses the three ensemble means, product-of-means curtailment cost and mean-solar
connection bounds. `C_cross_moment` restores only the cross-moment; it is unrelated
to the older `C_joint_spo` controller. E restores only solar extrema. S restores
both and equals the original zero-risk scenario MILP. B is the preserved CVaR
reference on the identical generated paths; A is the preserved point reference.

The original planner uses a common open-loop schedule, not scenario-dependent
future recourse. At zero risk, expected linear coefficients and solar extrema
are sufficient; temporal scenario dependence matters only if it changes those
quantities, or through the positive-risk objective. See the
[derivation](../../docs/paper/method_decomposition.md).

A collapsed deterministic CVaR cell has the same argmax as M, so it reuses M's
canonical policy rather than inflating the number of independent runs. Actual
solver ties may differ; identical optimizer sets do not imply a unique action.

## Inventory-adjusted value, reserve enabled / synthetic stress

AUD gross operating cash less modeled wear, plus terminal inventory change at a
common training-median mark within each block. Neither annual profit nor realized
reserve acceptance is established. Period lengths differ; compare within blocks.

| Controller / cell | December · 7 days | March · 14 days |
| --- | --- | --- |
| A · Point | 11,850.56 | 72,337.11 |
| M · Ensemble means | 10,638.31 | 77,187.93 |
| M + cross-moment | 10,646.52 | 77,180.44 |
| M + solar envelope | 10,670.04 | 77,507.85 |
| S · Neutral scenarios | 10,675.00 | 77,542.63 |
| B · Scenarios + CVaR | 10,627.89 | 77,346.34 |

![Operating value](operating_value.png)

## Where B minus A comes from

The terms below telescope exactly to B−A. They compare distinct closed-loop
trajectories. The cross-moment and envelope are mathematical controller
interventions, not causal effects of real market information access. Forecast
replacement changes all three forecast signals and is not energy-price centering
alone. The interaction is reported rather than assigned to whichever term helps.

| Block | Means − A | Cross-moment | Envelope | Interaction | CVaR | B − A |
| --- | --- | --- | --- | --- | --- | --- |
| December | -1,212.25 | +8.21 | +31.73 | -3.25 | -47.11 | -1,222.68 |
| March | +4,850.82 | -7.49 | +319.92 | +42.26 | -196.28 | +5,009.23 |

![Mechanism contrasts](mechanism_contrasts.png)

**The ensemble-mean replacement accounts for most of the A/B value gap in
both enabled/stress blocks.** The cross-moment coefficient has a small signed
effect here; the solar envelope has a larger positive effect, especially in
March. CVaR lowers total value versus S in both blocks, but that does not settle
the risk tradeoff.

| B − S | Total value | Worst daily incremental value | Daily CVaR loss |
| --- | --- | --- | --- |
| December | -47.11 | +14.55 | -6.59 |
| March | -196.28 | +40.96 | -9.76 |

Under enabled/stress, CVaR increases the observed worst daily incremental value
and reduces empirical daily CVaR loss in both blocks while giving up some total
value. Loss reductions are favorable, even when the loss is already negative.
These are only 7 and 14 daily observations and a different horizon from the
planning risk objective; they do not establish calibrated tail protection or
significance. A remains better on both total value and downside in December.

The full `contrasts.csv` retains off/none and enabled/none conditions as well
as stress. No term's sign is assumed to generalize. Removing CVaR changes a
planning objective; a positive realized contribution would not establish risk
protection, and a negative contribution would not invalidate risk aversion.

## Matched reserve effects under synthetic stress

Enabled minus the same controller's disabled-reserve value, AUD. Capacity cash is
only one component of each realized result.

| Controller / cell | December | March |
| --- | --- | --- |
| A · Point | -33.53 | -628.70 |
| M · Ensemble means | -42.16 | -885.60 |
| M + cross-moment | -41.79 | -915.23 |
| M + solar envelope | -15.75 | -271.68 |
| S · Neutral scenarios | -16.63 | -267.64 |
| B · Scenarios + CVaR | -40.93 | -232.12 |

## Audit and reproducibility

Independent checks pass **24 new runs / 72,576
intervals**, with 72,576 original solver records,
0 high-relative-gap records checked against absolute certificates,
and 6,048 reconstructed mature-residual trace rows. Twelve A/B reference cells are
reused explicitly, not counted as new executions. There are 48 actual-origin/SOC
comparisons against the original neutral solver; maximum objective-value
difference is AUD 4.54747351e-13. Comparisons use the
declared solver tolerances and do not require equal actions at multiple optima.

Every new trajectory is independently reconstructed for SOC, reserve delivery,
connection limits, cash, activation, wear, inventory marking and daily aggregation.
The source hashes, shared forecast-bank hashes and prior reference artifacts are
unchanged. The cached banks are generated under `data/mechanism/` (ignored); the
manifest records their bytes and array hashes. Raw archives remain governed by
the prior data audit.

An initial launch with BLAS limited to two threads failed the exact ridge-weight
check before any controller outcome was produced (maximum coefficient difference
about 2.6e-14). The original environment was restored without loosening that
equality test. `initial_thread_mismatch.log` retains the failure. No scientific
date, parameter or intervention was changed in response.

```bash
PYTHONPATH=src python scripts/run_mechanism.py
PYTHONPATH=src python scripts/verify_mechanism.py
PYTHONPATH=src python scripts/diagnose_spo_conditioning.py
PYTHONPATH=src python scripts/report_mechanism.py
PYTHONPATH=src pytest -q
```

The runner resumes complete cases only when its frozen source/data/environment
specification matches. Requires the original cached December/March market data;
use `scripts/download_confirmatory.py` if absent. The separate training diagnostic
uses the existing October-window checkpoints/input, not these test labels.

## What this does not establish

Synthetic activation and assumed enabled capacity remain conditional. These
ordinary-price blocks do not test new extreme spikes. Shared-plan scenario MPC
is not a two-stage recourse policy; rolling six-hour CVaR is not automatically
episode CVaR or nested conditional risk. Numerical representations and near-optimal
ties are bounded by solver audits, not assumed perfectly unique. No interval-wise
independence, significance, universal superiority or actual market profit is claimed.

The [SPO+ conditioning report](../spo_conditioning/README.md) identifies masking
at saved checkpoints without claiming a causal repair. The
[targeted primary-source review](../../docs/research/v4_mechanism_review.md),
[paper outline](../../docs/paper/outline.md), [methods note](../../docs/paper/method_decomposition.md)
and [defense notes](../../docs/defense_notes.md) connect the experiments to a
bounded paper contribution. A decision-relevant-moment learning method is proposed,
not claimed implemented or better. Confirmation requires independent dates and
a stronger explicitly specified information/recourse baseline.
