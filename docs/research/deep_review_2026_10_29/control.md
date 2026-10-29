# Control and approximate-policy-iteration literature

Seven primary full texts were available and the listed method/theory sections were examined. This is a targeted review, not exhaustive reading of every proof or an independent reproduction.

## Ross and Bagnell (2014)

[Reinforcement and Imitation Learning via Interactive No-Regret Learning](https://arxiv.org/pdf/1406.5979). Examined: Sections 2–3 algorithms and distribution assumptions; appendix Lemma 4.3 and telescoping proof.

Cost-to-go supervision and collection under the learner distribution are coupled design choices. Appendix Lemma 4.3 expresses total performance difference through reference-policy advantages on the evaluated policy’s occupancy. This directly motivates our full-week accounting. Our deterministic sample-path telescope is an arithmetic specialization, not implementation of AGGREVATE or a no-regret theorem for our forests.

## Lagoudakis and Parr (2003)

[Approximate Policy Iteration using Large-Margin Classifiers](https://www.ijcai.org/Proceedings/03/Papers/228.pdf). Examined: Sections 3–5: rollout classification, representative-state distribution, experiments.

Rollouts can supply action labels for a classifier without fitting a global value function. The paper explicitly discusses representative-state selection and withholding labels when action values are indistinguishable. Our pairwise ranker is therefore connected to established classification-based policy iteration; changing the classifier alone is not a novelty claim. Neither imperfect labels nor incomplete state coverage yields automatic policy improvement.

## Lazaric, Ghavamzadeh and Munos (2016)

[Analysis of Classification-based Policy Iteration Algorithms](https://www.jmlr.org/papers/volume17/10-364/10-364.pdf). Examined: Introduction, algorithm and finite-sample error decomposition; proof statements inspected, not all appendix derivations verified.

Action-regret-weighted classification is an established reduction. Analysis separates estimation, policy-class approximation and sampling-distribution coverage. A lower error on our old grid does not establish improvement under a new policy’s visitation. The finite-sample discounted setting and concentrability conditions cannot be imported as guarantees for one reused finite battery week.

## Bertsekas, Tsitsiklis and Wu (1997)

[Rollout Algorithms for Combinatorial Optimization](https://web.mit.edu/dimitrib/www/rollout.pdf). Examined: Sections 2–4: sequential improvement conditions and alternative/fortified rollout constructions.

One-step improvement uses continuation of the same base heuristic under stated consistency/termination conditions. Comparing truncated returns closed with a linear inventory mark is not the same comparison as full base-policy continuation. The combinatorial setting differs from battery MPC, but the distinction between a base-policy value and a convenient terminal proxy transfers directly.

## Pirotta, Restelli, Pecorino and Calandriello (2013)

[Safe Policy Iteration](https://proceedings.mlr.press/v28/pirotta13.pdf). Examined: Sections 3–5: distribution-distance bounds, exact/approximate conservative improvement and stopping.

Approximate evaluation or restricted policy classes can defeat monotone greedy improvement. Conservative updates trade estimated advantage against distribution movement and stop when the bound cannot certify improvement. Our economic replay gates are not this theorem, and hard physical feasibility is a separate property from a revenue-improvement certificate. Consider conservative learning only after diagnosing value and occupancy errors.

## Kakade and Langford (2002)

[Approximately Optimal Approximate Reinforcement Learning](https://homes.cs.washington.edu/~sham/papers/rl/aoarl.pdf). Examined: Section 4 through Theorem 4.1/Corollary 4.2 and algorithm description, inspected via OCR pages 4–8 because text encoding is damaged.

Exploratory restart distributions and conservative policy mixtures address the interaction of advantage estimation and state visitation. Improvement requires the stated advantage/error assumptions; ordinary finite forests and our selected state grid do not satisfy a demonstrated certificate. OCR is imperfect: no constants or detailed proof reconstruction are claimed here.

## Gros and Zanon (2019)

[Data-driven Economic NMPC using Reinforcement Learning](https://arxiv.org/pdf/1904.04152). Examined: Section III Theorem 1, Corollary 1 and conditions; parameterized NMPC and RL tuning sections.

Theory shows how suitable stage/terminal costs can recover an optimal policy even with an incorrect prediction model under explicit conditions. It does not say that our fixed median-price inventory mark is adequate. Learning costs or terminal values inside a feasible MPC is a credible later direction, but is premature until the current terminal-proxy mismatch is measured.
