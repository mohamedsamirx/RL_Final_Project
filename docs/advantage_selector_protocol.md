# Controlled value/advantage refinement of fitted-Q expert selection

## Material Passport

2026-10-27. A second development experiment on the already observed training and July data. Question: does fitting the small action differences separately from common value improve the prior selector's choices, after matching forest budget? This does not constitute independent validation or a new dueling-RL algorithm.

## Frozen inputs and information

Reuse `reports/expert_selector/training_data.npz`, all original causal contexts, 6,957 sampled SOC states/weights, two activation branches and shaped rewards, four experts, 24 undiscounted Bellman updates, forest depth8/leaf16/n_jobs1 and seeds42/43/44. Do not create new teacher states, change sampling, refit price models or use July in fitting. Keep the prior source, models and outcomes unchanged. Reuse the existing training-selected constant; no new constant selection. July's old fixed/learned policies remain source comparisons, with their exact request streams and marks.

The observations, physical constraints, accepted-capacity assumption, engineering pi=1/96 and reward accounting are exactly the previous protocol's. No prediction is added to realized income. All new policies query the chosen expert at actual SOC, then reselect five minutes later. Forest seeds and synthetic request paths are not independent market weeks.

## New regressors and matched budget

For each iteration k, calculate the same branch-weighted Bellman target Y(s,a) from the previous predictor, initially Q0=0. Let V_target(s)=mean_a Y(s,a) and A_target(s,a)=Y(s,a)−V_target(s). Fit a scalar value ExtraTrees forest to V_target and a four-output advantage forest to A_target. Each has **32 trees**, depth8, leaf16, original inverse-propensity weights. Their random states are seed and seed+1000, respectively. Predict

Q(s,a)=V_hat(s)+A_hat(s,a)−mean_b A_hat(s,b).

The primary `adv_fqi` saves update24. Its identical update1 is `adv_myopic`. The `adv_no_soc` ablation repeats update24 after removing exactly the SOC feature. No cross-validation or hyperparameter choices are made from July. Centering current fixed supervised targets is invariant to a common per-state target shift in exact arithmetic; this does not imply a global policy-invariance or convergence guarantee for iterated approximate backups.

A budget control, `absolute_split`, fits **two 32-tree four-output forests** directly to Y, using the same stream seeds, and averages their predictions. Thus every new predictor uses 64 trees total per iteration, matching the prior absolute-Q forest. Scalar versus four-output partitions differ by design; no equality of parameter count, CPU time or function class is claimed. Retain its first-update model only as a diagnostic, not another scored policy.

For every iteration preserve hashes of targets, common/centered targets, predictions and previous next-state maxima. Record weighted common-value and centered-advantage regression errors and verify that their sum equals the ordinary multi-output mean squared error. Later target arrays differ between methods because their own continuations differ; later residuals must not be compared as errors against one common ground truth. The first update has identical targets and supports a shared-target diagnostic.

## Execution and comparisons

Train three final families (adv_fqi, adv_no_soc, absolute_split), each at all three seeds; adv_myopic reuses the primary first update. These are 12 scored models. Freeze model hashes before evaluating **48 July replays / 96,768 intervals**, each on zero requests plus the same three stored IID paths as every prior policy. Save all predictions, choices, query/control/cache provenance, physical cash/state, daily outcomes and risk metrics. Exact cache reuse only; no SOC rounding or cross-forecast borrowing. Existing fixed and old learned trajectories are source reuses, not new runs.

Primary financial comparison: median paired seed difference of adv_fqi versus the previous absolute FQI, with the matched absolute_split control also required. Secondary comparisons include its own myopic and no-SOC ablations, all fixed controls, every seed/path and empirical daily downside. Report seed range as descriptive variability, never a confidence interval. On fixed common training states, compare seed choice agreement, including control-aware agreement from saved teacher proposals; label-only switching can be physically irrelevant when experts agree.

## Conditional test and gate

The August 4–31, 2025 window, test August25–31, remains the previously reserved disjoint conditional test. Record its non-acquisition and prior timestamp exclusion in the new design lock before fitting. Acquire only if all seven conditions hold:

1. Median seed adv_fqi IID value exceeds every fixed expert's IID value.
2. Median paired adv_fqi minus old absolute FQI IID value is positive.
3. Median paired adv_fqi minus absolute_split IID value is positive.
4. Median paired adv_fqi minus adv_myopic IID value is positive.
5. Median paired adv_fqi minus adv_no_soc IID value is positive.
6. At least two of three adv_fqi seeds exceed the existing training-selected constant.
7. Median seed mean empirical daily CVaR loss at0.75 is no worse than that constant's score.

No best seed or retrospective change of return/risk objective. These are development decisions, not significance tests or protection guarantees. If any fails, finish the experiment, keep August unacquired and retain all outcomes. Do not fit another variant within this study. If all pass, freeze the family and evaluate the new families, old absolute FQI and fixed controls on the one reserved week under matched zero/IID requests, without refitting the learner or selecting seeds. Preserve source-data failures rather than shift dates or interpolate.

## Verification and limits

Independently verify old/new source hashes, unchanged dataset, budget/seed/centering formulas, all target trace identities and deterministic model refits, shared first-update diagnostics, models locked before replays, every chosen expert/control, physical/cash ledger, paired statistics and all seven gate conditions. Test reconstruction, centering, fixed-target shift invariance, budget equivalence and the branch-backed update on a toy process. Existing market-fidelity, compressed-observation, sparse-grid, nonstationarity and finite-horizon limitations remain. A favorable result would still be development evidence requiring the conditional test; value/advantage factorization has established prior art.
