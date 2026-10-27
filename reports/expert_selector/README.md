# State-aware RL selection over energy/reserve controllers

## Material Passport

- Completed: 2026-10-27, Toronto.
- Method: model-based batch fitted Q iteration (FQI), choosing one of four constrained controllers every five minutes.
- Training: already observed January, February, April and June 2025 weeks. Development validation: already observed July 21–27, 2025.
- Result: SOC information helps in this development comparison, but the fixed promotion criterion fails. **The reserved August test remains unacquired.**
- Boundary: hypothetical plant, exogenous AEMO prices, assumed accepted R6 capacity and synthetic activation; no independent generalization, novelty or production claim.

## What we learned

A sequential RL selector is implemented and audited. It changes expert choice as battery SOC and causal market observations change, rather than fixing one reserve forecast for the entire week.

For each fitted model, average operating value over the same three IID request paths; summarize the three forest seeds by the **median**, as specified before fitting:

| Policy | July marked value (AUD) |
|---|---:|
| FQI24 with SOC, median seed | **25,477.29** |
| Myopic1 with SOC, median seed | 25,472.83 |
| No-SOC FQI24, median seed | 25,470.47 |
| Original joint, fixed expert | **25,496.83** |
| Persistence, training-selected constant | 25,283.86 |
| Energy-first fixed-mark filter | 25,080.78 |
| Energy-only | 25,011.50 |

FQI beats the training-selected constant in all three forest seeds; the median difference is +193.42. It also beats the no-SOC ablation in all three paired seeds (+27.93, +6.81, +100.47; median **+27.93**). The sequential contribution relative to its identical myopic first-update control is less stable: **−120.62, +4.46, +161.11**, median **+4.46**.

A median paired difference need not equal the difference between the two marginal medians. For example the no-SOC comparison's paired median is +27.93, whereas subtracting its table medians gives +6.81. All seed/path results are retained; none is selected as the best model.

The median FQI value is **AUD 19.55 below original joint**, the strongest fixed control in this development week. Seed 44 exceeds it, but promoting only that seed would violate the selection rule. Four of the five fixed criteria pass; the required median improvement over every fixed expert does not. Consequently the August 25–31 conditional test was not acquired or evaluated, and this prototype is not selected as the final solution.

![Learning contrasts](paired_learning_contrasts.png)

## A useful downside observation, not a changed selection criterion

FQI's median seed mean empirical daily CVaR loss at 0.75 is **11.43**, versus **19.85** for original joint, 20.31 for myopic and 27.51 for the training-selected constant. Lower is better, and all three FQI seeds have lower scores than original joint in this one week. This is a descriptive value/downside tradeoff: a small median total-value sacrifice accompanies a better observed downside score.

The learner was trained on expected shaped reward, not a CVaR objective. Seven days per path and three shared-market request streams do not establish reliable tail protection. The risk observation does not retroactively change the failed return criterion or authorize selecting a seed. A future risk-adjusted objective would require a separate design fixed before evaluation.

## Policy, rewards and data

The four meta-actions invoke energy-only MPC, original joint MPC, reserve-price-persistence joint MPC, or the existing energy-first fixed-mark reserve filter. Each is recomputed at the learner's **actual queried SOC**. Only its first action is committed, then the selector chooses again. Feasibility comes from the original MILP/filter/executor, not a learned safety guarantee. Different expert labels may produce the same physical action, so choice shares or expert switches alone are not battery cycles or unique dispatch changes.

Causal observations contain SOC, the known training-median mark, issued six-hour forecast summaries, historical signal lags/statistics and clock variables. Current/future actual signals are excluded. All original price/solar forecasting models remain fixed and were fitted before their own data weeks. The meta-learner's labels precede July; July is nevertheless reused development data because its older policy results already informed the direction.

At each sampled training origin, query all four experts at the same nine SOC grid values. Generate both no-call and full-call outcomes under known physics, with pi=1/96, retaining different next SOCs. Importance weights correct training-only rare-event origin oversampling. For each expert the target averages **reward plus greedy continuation separately for each branch**; it does not use a nonlinear value evaluated at average SOC.

The scaled reward is `(cash − passive_solar_cash + training_mark × SOC_change) / 100`. Its finite undiscounted sum telescopes to the same marked incremental value used for comparisons. Q0=0, and 24 fitted Bellman updates approximate a finite two-hour allocation horizon. Each underlying expert still uses a six-hour plan. This is not infinite-horizon convergence or an optimal weekly policy claim.

All variants use 64-tree, depth-eight, minimum-leaf-16 ExtraTrees with the same data, inverse-propensity weights and seeds 42/43/44. The first update is the myopic control; the no-SOC learner removes exactly the inventory feature. Known simulator transitions make this **model-based batch RL**, not logged model-free market interaction. Compressed observations need not be Markov, coarse SOC sampling and date/state extrapolation remain, and no forecast or activation-model correctness is asserted outside this simulation.

The best constant is selected only from training-week IID means. Six missing persistent-reserve training replays were generated; other training/fixed validation trajectories are reused with explicit source paths. The original July request paths are shared by all learners and fixed controls. Forest seeds reuse the same transition dataset; request seeds reuse the same market week. Neither supplies independent market replications.

## Computation and audit

- **773 sampled origins × 9 SOC states = 6,957 training states** across four observed weeks.
- **27,828 expert transitions / 55,656 activation branch outcomes**.
- **144 independently retrained Bellman fits**, verifying 24 target updates for full and no-SOC models across three forest seeds. Three first-update myopic models add no separate fits.
- **36 new development replays / 72,576 intervals**, plus **6 training baseline replays / 12,096 intervals**. The fixed experts' 16 validation logical cells are preserved source replays, including energy-only aliases; the selected constant is a view of one fixed expert.
- **30,809 original MILP certificates**: 25,294 training-bank records and 5,515 validation-bank records. Exact SOC/variant cache reuse, no rounding.
- Independent checks of chronological inputs and cached forecasts, sampling/weights, same-state proposals, every two-branch transition and shaping, original bounds and first-action constraints, Bellman targets/models, every validation score/choice/cash/state, training-only constant selection and the five-condition promotion gate.
- **112 tests pass**; training, value, paired-comparison and choice-share PNG/vector-PDF figures visually inspected.

`verification.json` and `audit.log` describe the checked scope. This is a separate numerical audit implementation and deterministic model refit, not an external or new clean-environment reproduction. Audit-development failures are retained as actual numbered tracebacks: date slicing, duplicated cache traversal, CSV reserialization equality, function-definition order numeric handling of intentionally missing metadata. The actual failures, not an invented reconstructed trace, are the evidence. Frozen controller sources, model training and outcomes were not changed to pass the audit.

## Post-outcome score diagnostic and next question

Saved predicted Q functions contain much larger common variation across states than differences between experts. `score_scale_diagnostics.csv` separates inverse-propensity-weighted common-score and centered action-advantage variance, both on all training states and the 1,237 states with distinct first controls. This is a description of **predictions**, not a proof of the unique error source, true value accuracy or a regret bound. It was added after the outcomes and did not fit/select a policy.

This motivates a bounded next question: **does learning the small differences between expert actions separately from common continuation value stabilize the choice?** Value/advantage factorization already has clear prior art in [dueling RL architectures](https://proceedings.mlr.press/v48/wangf16.html); a new advantage-focused selector has not been implemented or tested here. First inspect distinct-action states and action-gap error, then define a separate controlled experiment. Do not relabel that established decomposition as a breakthrough.

The [primary-source review](../../docs/research/expert_selector_review.md) covers fitted-Q battery control, controller switching, recent RL/MPC selection and extrapolation risks. Those ideas are established. The contribution at this stage is the reproducible application and controlled sequential/SOC ablation under the stated market assumptions.

## Reproduction and navigation

```bash
PYTHONPATH=src python scripts/run_expert_selector.py
PYTHONPATH=src python scripts/verify_expert_selector.py
PYTHONPATH=src python scripts/report_expert_selector.py
PYTHONPATH=src python scripts/diagnose_expert_selector.py
PYTHONPATH=src pytest -q
```

The runner refuses to overwrite or silently resume an existing source-locked run. Use an isolated copy with an empty new report directory for a fresh execution, retaining the same saved design lock and required prior input caches. Existing inventory/reserve-validation acquisitions and artifacts are prerequisites; the complete old cache-preservation audit is not a standalone new-window downloader. Local model files are generated by this runner; no external model download is needed. The conditional August window remains untouched.

Read `decision.json`, `best_constant.json`, `model_lock.json`, `summary.json`, `iid_seed_means.csv`, `case_contrasts.csv`, `seed_contrasts.csv`, `median_contrasts.csv`, `training_counts.csv` and `choice_shares.csv`. Per-window datasets, propensities, teacher queries, bound records and missing training baselines are under `training/`; nine fitted models, traces and probes under `models/`; every validation trajectory/query/score under `validation/`. No Q prediction is credited as income.
