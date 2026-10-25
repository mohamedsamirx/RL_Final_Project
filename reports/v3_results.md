# V3: reproduce first, then isolate decision value

**Central message:** better forecast/training objectives and higher cross-controller
revenue do not by themselves establish better decisions or incremental FCAS value.
Use matched interventions, chronological validation and explicit reserve obligations.

## Completed checks

| Work | Result |
|---|---|
| Clean computational reproduction | Frozen commit `15ae127` retrained and replayed in an isolated venv. All 24 runs / 72,576 physical and financial intervals match exactly; timings and MIP-gap ratios are excluded from direct equality. Original independent audit reran successfully. |
| Matched reserve off/on | Six new disabled-controller runs / 18,144 intervals; 20 paired method/activation cells audited. Training, forecasts, risk penalty and selected parameters stay fixed. |
| SPO+ optimization diagnostic | Three training seeds, learning rates 0.1/1 and epochs 1/3/12, with 21 candidate/seed records retained. Initialization wins the predeclared median validation-value criterion. No test rows are supplied to fitting/scoring. |
| Next confirmatory periods | December 25–31, 2025 and March 15–28, 2026 locked with a processed-data exposure inventory. Not executed in this milestone. |

The frozen baseline's 55 tests pass in the clean environment. The current suite
passes 57 tests, including a new check that disabling reserve does not accidentally
disable the scenario controller's CVaR penalty. Original results are unchanged.

## What the matched comparison establishes

October, under the same **synthetic activation stress**:

| Controller | Reserve disabled | Reserve enabled | Incremental reserve value |
|---|---:|---:|---:|
| Point MPC | AUD 53,304.90 | AUD 53,692.81 | **+AUD 387.91** |
| Scenario MPC | AUD 57,150.88 | AUD 56,988.98 | **−AUD 161.91** |
| Value-selected ridge | AUD 54,962.07 | AUD 54,691.28 | **−AUD 270.79** |

Scenario MPC has higher overall value here, but enabling FCAS reduces its value
relative to its own matched disabled condition. The cross-controller difference
versus point energy-only MPC cannot be attributed to reserve revenue.

In November's known stress replay, incremental reserve value is negative for all
listed methods under the artificial activation case. The scenario-minus-point
reserve contribution becomes another AUD 339.43 worse in October and AUD 681.96
worse in November under stress relative to no activation. This configured
point/scenario comparison bundles forecast centering, scenarios and CVaR; it does
not isolate probabilistic information alone or a learned activation distribution.

Capacity payments are not the entire reserve effect: energy scheduling,
curtailment, wear and terminal inventory can all change. The paired cash
components sum exactly to each value difference. None of these conditional,
synthetic results establishes actual FCAS profits, acceptance or registration.

## What the optimization diagnostic establishes

Median September validation value across seeds 42/43/44:

| Checkpoint | Mean-over-activation-case validation value |
|---|---:|
| Initialization | AUD 21,656.04 |
| Learning rate 0.1, epoch 1 | AUD 19,775.75 |
| Learning rate 0.1, epoch 3 | AUD 19,042.25 |
| Learning rate 0.1, epoch 12 | AUD 13,580.13 |

Increasing this budget and changing permutation seeds does not repair this
configured pipeline on this one validation week. It does not establish global
convergence or distinguish insufficient data, model capacity, hyperparameters,
clipping, solar-context error and surrogate/closed-loop mismatch. No old test was
retuned or replaced. Initialization remains a genuine, explicitly reported fallback.

## Evidence and next stage

- [Clean replay, environment, logs and comparisons](v3_reproducibility/README.md)
- [Matched FCAS pairs, decomposition and factorial effects](fcas_ablation/README.md)
- [All optimization seeds/budgets and diagnostics](spo_optimization/README.md)
- [Frozen V3 protocol](../docs/v3_protocol.md)
- [Locked confirmatory dates and exposure inventory](../configs/confirmatory_lock.json)
- [Preserved user V3 review](../GPT_Notes/v3.md)

Next: execute the locked confirmatory evaluation without test-guided selection,
then build the interactive project website and poster around this single narrative.
SAC, a larger forecasting architecture, actual market-clearing and historical
activation reconstruction remain separate studies rather than additions made to
force a favorable result. This is progress toward a defensible course report and
potential paper, not a claim of a finished manuscript or commercial bidder.
