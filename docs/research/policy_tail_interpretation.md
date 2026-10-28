# Fixed-policy continuation: interpretation contract

## Material Passport

Date: 2026-10-28. Stage: controlled continuation diagnostic following V5.
Scope: frozen expert first actions on previously observed July development
states; no training, promotion, August acquisition, or publication claim.
Written before the new continuation outcomes.

## What is held fixed

Every candidate starts at the same time and inventory. Replace only the first
expert action, execute current activation branches separately, then follow
original joint MPC at the resulting inventory for the remaining 23 five-minute
intervals. Its issued forecast, constraints, six-hour planning horizon and
inventory mark are unchanged. Future realized prices, solar and request path
are common inputs across candidates. The one-hour score is a prefix of the
same two-hour trace, not a separate fitted or selected method.

The two-hour comparison uses 24 intervals including the first action. Exclude
only existing V5 origins with insufficient observations for that full horizon;
no state is retained or removed according to its financial gap. Integrate the
current no-call/full-call branch with pi=1/96. Future requests are conditioned
on each saved path, not integrated over all possible paths. Thus these are
path-conditioned historical rollout scores, not true expected action values.

## Accounting and inventory interpretation

For candidate a and current branch alpha, write cash C_j and inventory e_j:

    Q24(a,alpha) = sum_{j=0}^{23} C_j + m*(e_24-e_0)
    M1(a,alpha)  = C_0 + m*(e_1-e_0)
    Q24-M1      = sum_{j=1}^{23} C_j + m*(e_24-e_1).

Average those quantities over the current branch only. The correction Q24−M1
measures this fixed-policy tail's marked continuation, not a learned policy's
optimal value. Future passive-solar cash is common across candidates at a given
origin/path, so it cancels in candidate differences. Do not compare raw levels
of full-cash rollout values with the older passive-solar-subtracted fitted-Q
scores as prediction errors. Compare within-state action gaps and continuation
spreads instead.

A candidate-dependent correction would demonstrate that this particular
historical continuation can distinguish successor inventories that the frozen
model's local maximum treated identically. It would not prove the model is
wrong about its own different policy/expectation target or that changing the
learner will improve weekly performance. The terminal linear mark and finite
horizon still limit this comparator.

## Ranking and numerical ties

Use score winner sets within AUD 1e−6. A disjoint winner-set comparison is more
meaningful than a different arbitrary argmax label. Evaluate the best rollout
score among the one-step winner set, so tied one-step alternatives receive the
most favorable rollout interpretation. Report its shortfall from the rollout
winner, and separately the frequency exceeding AUD 1. No threshold may be
chosen after inspecting the new outcome.

Persist all candidates, branches, endpoints and exact planner references. A
cached suffix must have identical time, SOC float.hex, request path and end
index, in addition to the common fixed policy. Planner caching may omit the
request path because planning is nominal, but execution/value caching cannot.

## What this study cannot establish

The origins overlap and all seeds/request paths share one market week. These
are descriptive paired diagnostics, not independent market replications or
unbiased weekly gap estimates. Local gap sums remain non-recoverable: changing
one action changes subsequent inventories and future choices. A two-hour
rollout winner is not a sequential oracle or a weekly upper bound.

No fifth action is optimized, so shared deficiencies of all four experts remain
unmeasured. No new full-week selector is run in this milestone. New ranking
labels, if useful, would need training-only construction and a separately frozen
learning/evaluation study. The July diagnostics cannot become independent test
evidence; the reserved August 2025 gate is not relaxed.
