# Rollout-label pairwise selector — method position and interpretation

## Material Passport

Date: 2026-10-29. Scope: one predeclared supervised rollout-policy-improvement
experiment after the training-tail implementation review. No new market data;
July remains reused development evaluation. This note precedes scientific fits.

## Established method family

[Error Limiting Reductions Between Classification Tasks, ICML 2005](https://icml.cc/Conferences/2005/proceedings/papers/007_Error_BeygelzimerEtAl.pdf)
provides established cost-sensitive pairwise classification prior art. Its
Weighted All-Pairs construction uses transformed costs and hard pairwise votes.
Our simpler absolute-gap weighting and soft-score aggregation differ. We do not
inherit that reduction's guarantees or claim a new classification algorithm.
The algorithm section was inspected; this is not a reproduction of its results.

Our narrow hypothesis is that training on fixed-joint-policy continuation
comparisons and emphasizing costly pair errors may improve feasible expert
selection over existing baselines. It is supervised rollout-policy improvement,
not a new FQI/Bellman iteration or an independently discovered RL algorithm.

## Why these controls

The primary pairwise classifier uses Q24 label differences, original origin
inverse-inclusion weights and absolute pair gaps. A same-label IPW-only control
isolates gap weighting. An M1-gap control isolates the continuation label. The
origin-date exclusion of June 26 tests dependence on a concentrated training
block; it is not an event-free holdout. Lagged observations, forecast fitting
and earlier origins' future tails can retain information about the date.

All families share one classifier architecture and complete explicit settings,
including max_features=1.0. Equal tree count with old regression forests does
not establish equal parameter count, task capacity or runtime: pair inputs
have 39 features and a different output/row structure. No architecture search
or post-outcome hyperparameter choice is part of this study.

## Labels, inputs and scores

Q24 labels average only the current activation branches; future activation uses
one conditioned saved path and future prices are historical. These are valid
training-only hindsight labels under a stated comparator, not true expected
optimal Q. The observations remain the original causal 33 features. Pair IDs
supply no market outcomes. July never supplies training labels.

Only non-tied expert pairs contribute binary examples. Thus 6,921 eligible grid
states do not imply 6,921 informative training examples. Preserve actual pair
support and origin counts. Original weights correct rare-origin sampling, not
SOC occupancy, date clustering or future-path uncertainty.

Classifier predict_proba values are cost-weighted classifier scores. They are
not calibrated probabilities of winning in a market. Soft Borda can cycle and
does not guarantee a globally consistent preference ordering. Its four scores
are dimensionless and sum to six; legacy rollout q_0...q_3 fields therefore
contain Borda scores, not AUD Q estimates. In-sample grid fit is separate from
actual-SOC causal replay and cannot establish weekly policy improvement.

## Verification before interpretation

The preceding training-tail audit found an omitted dynamic model-code dependency
but demonstrated its current source matches its prior lock and Git milestone.
A range-versus-mean label is corrected without changing numerical scores.
Origin materiality in state-specific strata is documented with an additional
within-stratum statistic; highlighted price-stratum results remain correct.
See the dated implementation audit and retrospective dependency evidence.

Fit all seeds and controls under fixed source/data/model locks. Require every
prespecified development condition; report all failures, downside and the
June-date ablation. Do not select a winning seed/control after outcomes. Even a
successful development gate only motivates a separately frozen independent
study. August is not acquired by this experiment.
