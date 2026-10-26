# Matched SPO+ coordinate and clipping-gradient intervention

## Material Passport

Executed on the previously observed training/validation split. This is an
**exploratory optimization intervention, not a new independent holdout**. No test
period, model family, old numerical source, course result or website was changed.
All 24 prescribed fits and 50 canonical validation trajectories completed.

**Selector outcome:** `physical__straight_through__lr0.001`, median seed validation value **AUD 21,693.72**,
versus common initialization **AUD 21,656.04** (difference **AUD +37.68**).
The criterion averages none/stress within each seed, then takes the median across
seeds 42/43/44. It never chooses the best seed. The winning value belongs to this
reused validation week; no independent generalization or repaired deployment follows.
The equal weighting of no-activation and synthetic-stress cases is a selector
design choice, not an estimate of a real contingency probability or expected
market profit.

The gain is **0.174%** and should not be described as a strong
controller improvement. The physical/exact-clip control at rate .001 already
achieves AUD 21,690.01, gaining
AUD 33.96 without
bypassing the mask. The selected STE candidate adds only
AUD 3.71 to that median.
At .001, paired STE effects range from AUD
-11.21 to
+8.41 across
seeds. Thus the masks do not emerge as a demonstrated primary explanation of
the old training failure. All training-scaled seed means are below initialization
in this tested grid; that is not a theorem that scaling is harmful or that a
different effective step-size grid cannot work.

## What is controlled

Cross physical/training-scaled output coordinates with exact clip/straight-through
gradient rules. Every candidate has the same physical linear forecast class,
initial coefficients, solar model and forward clipping. Only the coordinate and
backward estimator change. A straight-through estimator (STE) is a biased
heuristic, **not** an exact SPO+ subgradient through clipping.

All fits use 52 training origins, the same fixed 2/10/18 MWh curriculum, three
epochs and 156 adversary calls. A common 156-context teacher cache is precomputed
once. The paired seed order is identical across cells/rates. Learning rates
.001/.01 and final-epoch-only selection were fixed before new outcomes; no early
stopping or intermediate validation search occurred.

Training-only output scales are **70.83848916** for energy price and
**2.13184316** for reserve price. We use W=W0+s*delta, with delta initially zero.
The same physical anchor and norm clipping precede the coordinate chain rule.
Adam then acts in those coordinates. Physical update sizes can therefore change;
this is preconditioning, not an innocuous rescaling of the objective or prices.

For this implementation, coordinate Adam is equivalent in real arithmetic to
physical-coordinate Adam with channel rates learning_rate*s and epsilon/s. A
multi-step test checks that identity. Thus any scaling gain is an output-wise
step-size effect, not a new surrogate. The derivative intervention applies to
both price channels; the diagnostics show which actually hit bounds. A zero
direct cost derivative does not imply zero updates, since the anchor, Adam
history and shared features can still move a clipped output.

## All results, including unfavorable cells

Units: AUD inventory-adjusted operating value, averaged across the two synthetic
activation conditions for each seed. The min/max columns describe three training
orders on the same market week, not uncertainty over market conditions.

| Coordinates | Derivative | Rate | Median | Min seed | Max seed | Median − init |
| --- | --- | --- | --- | --- | --- | --- |
| physical | Exact clip | 0.001 | 21,690.01 | 21,688.50 | 21,691.41 | +33.96 |
| physical | STE heuristic | 0.001 | 21,693.72 | 21,680.20 | 21,696.90 | +37.68 |
| training_scaled | Exact clip | 0.001 | 19,523.95 | 18,332.76 | 19,615.75 | -2,132.10 |
| training_scaled | STE heuristic | 0.001 | 19,540.13 | 18,353.47 | 19,606.59 | -2,115.91 |
| physical | Exact clip | 0.01 | 21,031.88 | 20,826.95 | 21,051.97 | -624.16 |
| physical | STE heuristic | 0.01 | 20,970.17 | 20,879.80 | 21,066.84 | -685.87 |
| training_scaled | Exact clip | 0.01 | 14,446.04 | 5,743.07 | 16,814.20 | -7,210.01 |
| training_scaled | STE heuristic | 0.01 | 16,248.26 | 6,015.08 | 16,790.77 | -5,407.79 |

![All validation outcomes](validation_by_seed.png)

## Paired intervention contrasts

Compute each contrast within the same rate and seed before summarizing. The
interaction is combined minus both single interventions plus the physical/exact
control. A median of sums need not equal the sum of medians; the raw per-seed
`factorial_effects.csv` retains the telescoping identity. The mask intervention
also induces later changes in norm clipping and Adam history; it is not an
isolated instantaneous effect of one suppressed coordinate.

| Rate | STE in physical | Scaling under exact clip | Interaction | Combined − control |
| --- | --- | --- | --- | --- |
| 0.001 | +3.71 | -2,164.55 | +7.78 | -2,148.36 |
| 0.01 | +14.87 | -6,380.91 | +333.72 | -4,803.71 |

![Factorial effects](factorial_effects.png)

## Clipping, forecast scores and update geometry

Common initialization: energy MSE 2,438.33, reserve MSE 4.6847, reserve lower clipping 6.85%.

| Coordinates | Rule | Rate | Energy clip | Reserve lower clip | Energy MSE | Reserve MSE | Energy update L2 | Reserve update L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| physical | exact_clip | 0.001 | 0.00% | 8.54% | 2,439.54 | 4.7189 | 0.01055 | 0.00933 |
| physical | straight_through | 0.001 | 0.00% | 8.38% | 2,439.54 | 4.7178 | 0.01055 | 0.00933 |
| training_scaled | exact_clip | 0.001 | 0.00% | 10.45% | 2,585.43 | 4.7972 | 0.67010 | 0.02012 |
| training_scaled | straight_through | 0.001 | 0.00% | 9.93% | 2,584.81 | 4.7908 | 0.67011 | 0.02011 |
| physical | exact_clip | 0.01 | 0.00% | 21.38% | 2,455.48 | 5.5208 | 0.10277 | 0.08962 |
| physical | straight_through | 0.01 | 0.00% | 17.19% | 2,455.43 | 5.3332 | 0.10272 | 0.09046 |
| training_scaled | exact_clip | 0.01 | 0.00% | 30.39% | 3,391.95 | 9.2043 | 6.30582 | 0.19675 |
| training_scaled | straight_through | 0.01 | 0.00% | 23.17% | 3,386.48 | 7.5280 | 6.30769 | 0.19786 |

MSE/clipping diagnostics use complete six-hour validation forecasts at hourly
origins. They are computed after training and are not the selector. Update norms
are mean physical coefficient changes per update, summarized across seeds; they
are not action changes or calibrated task importance. Exact per-update oracle
directions, masks, physical/coordinate gradients, Adam states and epoch coefficients
are retained. Scalar records allow the optimizer to be replayed independently.

![Clipping versus validation value](clipping_vs_value.png)

The scatter is descriptive, not proof that clipping causes the value differences.
Straight-through can retain saturated outputs even when it bypasses the zero
derivative; teacher/adversary agreement can still make oracle directions zero.

## Research contribution and what comes next

Clipping, normalization and STE are established ideas. The
[targeted review](../../docs/research/spo_intervention_review.md) distinguishes
recent portfolio forecast-scale controls, complete-cost normalization and this
matched physical-unit backward intervention. A small numerical example/test
demonstrates why scaling only prices while leaving wear/terminal costs fixed can
change an optimizer's decision. Our experiment does not make that change.

Any validation improvement remains a selected optimization result, not evidence
of broad market superiority. A method that fails here is retained rather than
rescued by unreported rates or epochs. A smooth bounded head would change the
predictor mapping and is a separate future experiment, not silently substituted.
Alternative directional/cost-sensitive losses, decision-relevant moment prediction
and explicit recourse remain research ideas, not implemented stronger methods.
Independent dates/regions must be locked before evaluating a selected method.

## Verification and reproduction

The separate audit reconstructs all **3,744 optimizer updates**, checks
**72 original-oracle replay probes**, and audits
**100,800 validation intervals**. All **104,700 solver records** (teacher, adversary
and validation) meet the declared relative/absolute tolerances; high-relative-gap
records with absolute certificates: 0.
The canonical initialization matches the preserved study's values. Initialization
is reused across seed labels rather than counted as three independent fits.
No test evaluations or best-seed selection occurred.

“Independent” means a separate optimizer/accounting implementation in this
repository, not external replication. Saved oracle directions are checked at
three steps per fit; remaining update replays validate the optimizer against its
recorded oracle inputs rather than independently resolving every training oracle.
Physical feasibility, synthetic delivery, all cash components, wear, inventory
marking, daily aggregation and fractional daily CVaR are checked for all runs.

```bash
PYTHONPATH=src python scripts/run_spo_intervention.py
PYTHONPATH=src python scripts/verify_spo_intervention.py
PYTHONPATH=src python scripts/report_spo_intervention.py
PYTHONPATH=src pytest -q
```

Prerequisites: original cached `october_fcas_fresh/market.csv` and the preserved
ridge initialization in `reports/spo_optimization/seed_42/checkpoints.npz`.
Source/data/environment drift blocks resume. `run_spec.json`, `execution_lock.json`
and the [protocol](../../docs/spo_intervention_protocol.md) preserve the design.
Assumed reserve acceptance, synthetic activation and the original conditional
physical model remain unchanged. This study establishes neither commercial
profit, actual reserve compliance, calibrated episode-level risk nor emissions
reductions. Previous chronological tests remain preserved and unretuned.
