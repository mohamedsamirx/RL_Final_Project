# V3: does more SPO+ optimization repair the negative result?

Selected checkpoint: **`init`**, using the predeclared median validation value across seeds 42/43/44. All 21 seed/candidate pairs are retained; seed-invariant initialization validation is reused explicitly. No controller test period was evaluated by this diagnostic.

The linear model, data, nominal zero-activation surrogate, solar forecasts, constraints and learning-rate candidates stay fixed. Checkpoints at epochs 1, 3 and 12 test training budget and permutation seed. Validation averages the same none/synthetic-stress cases equally; this is not a learned or estimated contingency probability. All test rows were removed before fitting/scoring.

| Checkpoint | Seed 42 | Seed 43 | Seed 44 | Median |
|---|---:|---:|---:|---:|
| init | 21,656.04 | 21,656.04 | 21,656.04 | 21,656.04 |
| lr0.1_epoch1 | 19,023.04 | 19,775.75 | 20,655.27 | 19,775.75 |
| lr0.1_epoch3 | 18,609.30 | 19,042.25 | 19,680.43 | 19,042.25 |
| lr0.1_epoch12 | 11,919.47 | 13,580.13 | 14,087.10 | 13,580.13 |
| lr1_epoch1 | 7,775.78 | 7,177.93 | 3,216.34 | 7,177.93 |
| lr1_epoch3 | 12,242.80 | 15,740.56 | 5,411.62 | 12,242.80 |
| lr1_epoch12 | 5,247.91 | 10,240.63 | 12,182.41 | 10,240.63 |

The unchanged ridge initialization still wins the aggregate validation criterion. Increasing the budget from three to twelve epochs and changing training order did not rescue this configured pipeline on this validation week. That narrows the simple insufficient-epochs explanation, but does not establish convergence, invalidate SPO+, or isolate data scarcity, model capacity, clipping, solar-context error or surrogate/closed-loop mismatch.

![Validation value across seeds and budgets](validation_by_seed.png)

## Scope of the evidence

The initialization and all trained checkpoints are reported, not just the strongest seed. Online epoch-average training losses are not fixed-checkpoint population losses. Longer training can alter validation value adversely; this is evidence about this finite optimization procedure, not a universal DFL conclusion. One validation week and two learning rates leave substantial optimizer/model/data uncertainty.

[Validation forecast diagnostics](validation_forecast_diagnostics.csv) report price MSE and clipping fractions as descriptive diagnostics. They were computed after selection and were not used to retune models. Correlation with these diagnostics is not causal proof. In this study, mean reserve-price clipping across seeds increases from about 6.85% at initialization to 62.99% at the low-rate twelve-epoch checkpoint; energy-price clipping remains zero. This motivates a future learning-rate/channel-scaling/clipping ablation, not a conclusion that clipping caused the loss.

The original FCAS ablation continues to use the original selected C. New probe settings do not overwrite or retune any saved controller test. The [confirmatory lock](../../configs/confirmatory_lock.json) specifies controller-untouched December/March test dates and evaluates fixed seeds without selecting by test performance. Those tests are locked, not executed in this milestone.

## Reproduce

```bash
PYTHONPATH=src python scripts/probe_spo_optimization.py
python scripts/verify_spo_probe.py
PYTHONPATH=src python scripts/report_v3_diagnostics.py
```

[Audit](verification.json) · [Protocol](../../docs/v3_protocol.md) · [Matched FCAS intervention](../fcas_ablation/README.md) · [Clean reproduction](../v3_reproducibility/README.md)
