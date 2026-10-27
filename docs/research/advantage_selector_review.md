# Value/advantage refinement: method context

## Material Passport

2026-10-27. Targeted primary-source review for one controlled refinement of the existing expert selector. The prior dataset, forecasts, reward model and controller library remain fixed.

[Wang et al. (2016), Dueling Network Architectures for Deep Reinforcement Learning](https://proceedings.mlr.press/v48/wangf16.pdf) separates a common value stream and action advantages, with a mean-centered aggregation in equation9. The abstract and architecture/aggregation sections were inspected through the official PDF and Agent Reach's Jina route. It is neural, trained with a Q-learning objective; its representations and empirical Atari findings are not reproduced here. Our two separately supervised tree regressors instead fit the mean and centered components of each fitted-Q target. The factorization is established prior art, not a new theorem or algorithmic priority claim.

The common target here is the uniform mean across the four expert heads. It is **not** claimed to equal the optimal state value. Reconstructing Q with a zero-mean advantage makes the representation identifiable under that convention. A common shift of fixed supervised targets leaves their centered component unchanged; this does not guarantee policy invariance after repeated approximate Bellman updates, where successor values depend on action and SOC.

## Controls needed to interpret the test

- A 32-tree common stream plus a 32-tree advantage stream has 64 trees total, matching the old absolute-Q model.
- A two-by-32 absolute-Q average controls for splitting the forest and its random streams. Scalar versus four-output leaves and function classes still differ; CPU time and parameter count are not claimed equal.
- First-update targets are identical across methods and permit a shared fit diagnostic. Later methods have different bootstrapped targets, so their residual losses are not directly comparable against one common truth.
- Same-state seed agreement can improve without improving decisions. On the fixed training query states, compare both labels and saved first-control coordinates, and keep those diagnostics separate from July returns.

## Executed conclusion

The refinement narrows observed primary-family seed return range and lowers common-state first-control disagreement, but does not improve the primary value comparison. Median paired advantage-minus-old-FQI is −41.94 AUD; the marginal median is 46.25 lower. Its shared first-update gap fit error is also higher at this budget. No unique causal explanation follows: stream capacity allocation, shared-feature regularization, sparse decision differences and approximate bootstrapping remain possible contributors.

A next scientific check should quantify action-library coverage and the value of distinct available choices, especially because all four experts share the energy forecast. This would establish whether the learner has useful alternatives at the states that matter. It is a proposal, not an executed oracle, upper bound or new policy. Further training/architecture choices should use a separate protocol; the untouched August signals remain reserved.
