# Fixed-policy continuation — rankings change, costly reversals are sparse

## Material Passport

Study date: 2026-10-28. Scope: controlled continuation diagnostic on the
already-observed July 2025 development week. Four frozen expert first actions,
then one common joint-MPC continuation. No learner, full-week selector,
chronological test, or August acquisition. Verification is recorded separately
in `verification.json`.

## Answer

**Inventory-sensitive continuation changes the local rankings, but this July
sample contains only two distinct time origins where a one-step-best choice
loses more than AUD 1 under the two-hour reference.**

- One-step-best and two-hour-best expert sets are disjoint at **415 / 1,503
  sampled occurrences (27.61%)**, covering 48 unique origins.
- With favorable treatment of one-step ties, its best choice loses more than
  AUD 1 at **18 / 1,503 occurrences (1.20%)**. These are repeated seed/path views
  of only **two origins**, not 18 independent market events.
- The mean shortfall of the one-step-best set is **AUD 0.0801**; maximum 7.2230.
- The independent continuation correction differs across experts at **875 /
  1,503 occurrences (58.22%)**. Its across-expert span averages **AUD 0.7521**,
  median 0.0549. Thus the frozen learner's previously measured local flatness
  is not explained solely by identical successor opportunities under this
  particular fixed-policy, historical-path comparator.
- The one-hour prefix and two-hour primary winner sets are disjoint at only
  **21 / 1,503 occurrences (1.40%)**, covering three origins. Neither horizon
  was selected based on its outcome.

These are conditional historical scores, not true action values, weekly
recoverable profit, or an upper bound on expert switching. In particular, the
fixed-joint tail is a different policy/path target from the learned FQI maximum;
this comparison is not an estimate of the learner's ground-truth Q error.

## Changing continuation reverses the model comparison

Evaluate the same choices at the same 1,503 old-FQI states. Each entry is mean
best-minus-chosen local score, in AUD, with lower values better under that
specific reference:

| Choice | One-step linear mark | One-hour fixed-joint prefix | Two-hour fixed-joint continuation |
|---|---:|---:|---:|
| Old FQI | 0.4606 | **0.1311** | **0.1495** |
| Frozen advantage selector | **0.3548** | 0.1743 | 0.1812 |
| Original joint expert | 0.7398 | 0.2741 | 0.2705 |

The advantage choice looks better under the one-step mark; old FQI looks better
with either fixed-policy continuation. The latter ordering aligns with their
previous full-week July values, but is **not independent validation**: both
analyses use July, and these are states reached by old FQI. It does not prove
that either local reference predicts weekly performance generally. Per-seed
local shortfalls also need not follow the weekly seed ordering; the visited
state distributions and continuation policies differ.

The top 76 occurrences (5%) contain 92.67% of the summed two-hour old-FQI local
shortfall. Never interpret the sum as a cash improvement available to a weekly
policy. Changing a first action changes later states and decisions.

![Ranking and inventory sensitivity](ranking_and_inventory.png)

## Two material examples

The examples below are selected after outcomes, one canonical representative
(minimum forest seed 42 and request seed 1701) for each origin exceeding the
predeclared AUD 1 threshold. All first actions share the same starting SOC and
future joint-MPC policy. Scores average the current request branches only.
Market timestamps below are NSW market time (UTC+10).

| Origin | SOC | One-step-best first action | Two-hour-best first action | Two-hour loss of one-step-best set |
|---|---:|---|---|---:|
| July 23, 19:05 | 0.3509 MWh | Discharge 4 MW, no reserve | Hold energy, enable 4 MW reserve | **AUD 7.2230** |
| July 25, 13:05 | 3.8947 MWh | Discharge 6 MW, reserve 4 MW | Discharge 10 MW, no reserve | **AUD 2.5751** |

At the evening origin, energy-only/fixed-mark score 15.1854 for the first step
versus joint/persistence 0.7461. After the common joint-policy tail, the ordering
reverses: 11.4497 versus 18.6727. At the midday origin, original joint's first-step
score −0.4721 beats energy-only/fixed-mark −9.3758; their two-hour scores reverse
to 454.3953 versus 456.9704. Raw full-cash score levels across different origins
are not comparable measures of opportunity.

These examples show opposite desirable first moves under their respective
historical tails: preserve energy in one, discharge more in the other. They do
not identify a universal reserve rule. The separate post-outcome case probe
reconstructs both activation branches from saved suffix links and verifies
prefix scores at intervals 1, 12 and 24 against the candidate table.

![Representative conditional continuation traces](material_case_traces.png)

## Controlled design

Reuse all V5 states whose full two-hour window fits the saved week: offsets
0…1992 in increments of 12, **167 origins × three forest seeds × three request
paths = 1,503 occurrences**. Only the final nine V5 occurrences are excluded,
for horizon availability rather than financial outcomes. July contains no
intervals at the predeclared extreme-price thresholds; no spike behavior is
inferred from empty strata.

For each of the four saved expert proposals, execute the current interval with
activation zero and one separately. Then replan original joint MPC at the
resulting actual SOC for the next 23 intervals. Its six-hour issued forecasts,
4 MW reserve limit, robust delivery constraints and training inventory mark are
unchanged. Future cash uses historical current prices/solar and the same saved
IID request path. The tail policy itself does not know future realized inputs.

Weight only the first branches by 95/96 and 1/96. The future 23 requests remain
conditioned on the saved path, so this is **not** expectation over future market
or activation uncertainty. Total score is cash plus the existing inventory mark
times endpoint-minus-initial SOC. The one-hour sensitivity is the first 12
intervals of the same two-hour trace with its own endpoint mark; no extra solves
or horizon-specific policy are used.

For each action, Q24−M1 equals the 23-interval tail cash plus the mark on the tail
inventory change. Compare the span of this correction across experts. Passive
solar cash is common across candidates and cancels in differences; raw levels
must not be compared with passive-solar-subtracted fitted-Q predictions as
prediction errors.

Winner sets include every expert within AUD 1e−6 of the maximum. The one-step
set is given its **best** two-hour member before measuring shortfall; material
means above the predeclared AUD 1 threshold. Different arbitrary argmax labels
do not by themselves establish a reversal.

[Locked protocol](../../docs/policy_tail_protocol.md) ·
[Interpretation contract](../../docs/research/policy_tail_interpretation.md) ·
[Previous V5 diagnostic](../expert_opportunity/README.md)

## Verification and provenance

The corrected run saves **6,012 first proposals and 12,024 current-branch
rollouts**, representing 288,576 logical interval visits. Exact memoization uses
16,545 unique suffix-state executions and 11,384 suffix hits. The planning bank
preserves 9,088 prior V5 records and adds 2,835 solves; imported records are a
preserved bank, not a claim that every imported record was queried here.

Suffix execution/value reuse requires identical time, SOC float.hex, request
path, endpoint and policy. Planner reuse requires the exact time/SOC/limit/
forecast key. No SOC rounding is used. All 47 locked input hashes are preserved.
The full numerical audit passes: it reconstructs cash/SOC for every suffix node
and first branch, checks all complete and prefix marked scores, exact cache
links, winner sets, aggregates, and all solver records. Maximum recorded relative
solver gap is 9.97607e−7, within 1e−6. All **136 tests pass**, including nine new
ranking, cache, recursion/prefix and summary integration tests. Separate report
and representative-case endpoint checks pass; all four PNG/vector-PDF pairs
are visually checked. Details are in `verification.json` and
`report_verification.json`.
These are within-project reconstructions, not external replication.

An initial launch was stopped during its first solve after a summary-writer
column mismatch was caught; it produced no score tables. Its spec, sampling,
interruption record and exact compressed source snapshots are preserved in
`reports/policy_tail_attempt_01/`. The summary names and empty-stratum handling
were corrected, smoke-tested and locked **before** the completed numerical run.
No numerical outcomes were used to change the design or parameters. An early
verifier expected zeros rather than missing values for empty strata; its literal
traceback is retained and its expectation was corrected. Producer outputs and
cash values were unchanged.

The producer's `summary.json` retains its original creation status; the separate
verification record is the authoritative later audit. The case probe is
post-outcome and has its own source lock and endpoint checks. The report script
re-renders its saved trace data with the final figure layout. Reported seeds,
request paths and overlapping windows are not independent market samples.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/run_policy_tail.py
PYTHONPATH=src:scripts python scripts/verify_policy_tail.py
PYTHONPATH=src:scripts python scripts/diagnose_policy_tail_cases.py
PYTHONPATH=src:scripts python scripts/report_policy_tail.py
PYTHONPATH=src:scripts python scripts/verify_policy_tail_report.py
PYTHONPATH=src:scripts pytest -q
```

Use an isolated copy with an empty new `reports/policy_tail` output directory;
the producer and case probe refuse overwrite. Keep earlier reports/models as
source-locked inputs and do not rerun old report writers in place. No new market
download is required.

## Scientific decision and next question

**Do not train a new ranking architecture from this July result alone.**
The continuation reference matters, yet the largest discrepancies occur at very
few time origins. The next bounded step is to repeat this fixed-policy label
analysis on the already-observed training weeks, including their more volatile
periods: do material continuation-sensitive opportunities recur across blocks?
That would determine whether training-only rollout labels justify a new ranking
objective. It is proposed, not executed here.

No learner was promoted and the reserved August 2025 test remains unacquired.
The study narrows the failure mechanism; it does not establish the cause of the
full weekly gap, library adequacy, a superior policy, or a novel algorithm.
