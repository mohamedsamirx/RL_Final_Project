# Frozen rollout-label pairwise selector experiment

## Question and evidence boundary

Does a value-gap-weighted pairwise selector trained on the existing fixed-joint-MPC continuation labels improve causal July development replay value relative to the fixed experts, old FQI, value/advantage FQI, and matched ranking controls? July has already been observed and reused. Training labels use hindsight prices for supervision; policy observations retain exactly the prior 33 causal features, including actual inventory. These Q24 labels are historical path-conditioned 24-step scores under a fixed joint-MPC continuation: only the current no-call/full-call branches are averaged with probability pi; future requests follow the single fixed IID-1701 path. They are not expectations over future activation paths or optimal Q values. This is supervised rollout policy improvement, not fitted Q iteration or a new sequential RL algorithm. No algorithmic novelty, WAP guarantee, independent test result, or weekly recoverable-oracle claim is made.

## Frozen training population and labels

Use all 6,921 eligible existing states across January, February, April and June 2025; their 769 origins and nine designed SOC values are not independent samples. Join `reports/training_tail/{week}/candidates.csv` to the corresponding original `reports/expert_selector/training/{week}/dataset.npz` by local state ID and expert within week. Preserve original local and global indices, timestamps, decision indices, original 33 feature vectors and inverse inclusion-probability weights. Require all four expert labels at every eligible state and no duplicate keys. No new teacher rollouts, prices, forecast fitting or labels are acquired.

For each unordered pair `(i,j)` in lexicographic order over experts energy_only, joint_nominal, q_persistence, fixed_mark, retain examples only when `abs(target_i-target_j)>1e-6 AUD`. Features concatenate the unchanged 33 observations and six-dimensional one-hot pair ID. Class 1 means expert i has higher target value. Primary sample weights are original origin inverse-inclusion weights times absolute target gap, normalized to mean one over retained examples. The IPW-only control retains the same non-tied rows but omits gap multiplication. SOC is a designed grid, not probabilistically reweighted.

## Four families, three seeds

Each family uses one ExtraTreesClassifier with 64 trees, maximum depth 8, minimum leaf size 16, one worker, and explicitly max_features=1.0 (all input features eligible at each split); seeds 42,43,44. Full classifier get_params metadata is retained per model. The tree count matches prior regressors, but 39 inputs versus 33 and classification versus regression do not establish equal parameter capacity. No model tuning, checkpoint selection or best-seed selection occurs.

1. `q24_gap`: 24-step fixed-policy Q24 labels, IPW times absolute gap; primary.
2. `q24_ipw`: same Q24 labels and pair filtering, IPW alone; matched value-weight control.
3. `m1_gap`: marked first-step M1 labels with IPW times absolute M1 gap; continuation control.
4. `q24_gap_no_june26`: same primary construction after excluding every training state whose local market timestamp date is 2025-06-26. This origin-date cluster ablation is a diagnostic, not an independent test or promotion choice. It retains lagged observations, forecast context and preceding-day continuations that can contain June-26 information; it is not a purged event-free test.

At inference, evaluate the six pairs for the current causal observation. Each expert receives the sum of its three soft win probabilities; a probability p contributes p to the pair's first expert and 1-p to the second. Score sums equal six; cycles are allowed. The reused greedy_choice selects the first expert within 1e-9 of maximum score. The chosen expert replans at actual SOC through unchanged physical and market code. Soft Borda aggregation is a simple heuristic, not a global preference consistency guarantee. Legacy replay columns q_0 through q_3 and score_gap contain dimensionless soft Borda scores and score differences; they are not Q values or calibrated probabilities. This schema is saved before fitting.

## Execution locks and replay

Before fitting, independently audit the completed source study. Freeze protocol, configuration, new training sources, original causal/physical sources and source dataset/label hashes in design_lock.json. Save state and pair arrays and hash them in pair_data_lock.json before model fitting. Save run_spec.json and execution_lock.json, then fit all 12 models sequentially. Freeze model hashes before July replay. An existing run_spec causes a hard refusal to overwrite or silently resume.

Replay each model on the same July week with no activation and IID paths 1701,1702,1703: 48 runs, 96,768 intervals. The no-activation path is secondary; primary value first averages the three IID paths per seed, then reports median across seeds. Preserve all seeds, all controls and per-interval evidence. Seed the new planner from the exact saved advantage-selector solver bank; append new records in a new study folder. Preserve the old files and solve IDs. Independently audit joins, target copies, pair orientation and weights, deterministic fits, feature usage, causal rollout/actual-SOC replanning, physics/cash, solver certificates and decision arithmetic. Interpret training-grid rankings only as in-sample diagnostics.

## Promotion rule

All seven conditions must hold for `q24_gap`:

1. Median IID value exceeds every fixed expert's IID value.
2. Median paired IID difference against old FQI is positive.
3. Median paired IID difference against value/advantage FQI is positive.
4. Median paired IID difference against own Q24 IPW-only control is positive.
5. Median paired IID difference against own M1 gap-weighted control is positive.
6. At least two of three primary seeds exceed the training-selected constant expert.
7. Median seed daily empirical CVaR loss at 0.75 is no worse than that constant's.

The June-26 ablation does not enter the gate. No new variant is selected after seeing these results. August remains unacquired by this study even if all development conditions pass; any fresh evaluation requires a separately reviewed frozen plan. The seven daily risk observations and three forest seeds do not establish generalization.
