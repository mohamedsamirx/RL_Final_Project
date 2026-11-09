# V27: shield selection is an identification problem

**Question.** With a small number of pre-cutoff scarcity events, can any
selection rule identify the shield that generalizes to the frozen test panel?
We compare mean+min, CVaR-of-return, minimax regret, paired-difference,
paired-minimax, and regime-weighted selection on the same 14-ladder candidate
pool.

**Status.** Frozen V26 panel and candidate pool; 14 unique ladders, 238
candidate-event runs, zero infeasible intervals. The V27 prospective window
(2026-12-01..12-07) is pre-registered but not yet published.

## 1. Candidate pool and validation

The 14 unique ladders are the top-8 discrete + top-8 continuous + consensus
from the V26 hand pool. The validation block is the three V26 shield events:
**Feb 1-9, Apr 5-12, Oct 5-12 2025**. The test panel is the 14 frozen V26
windows (Nov 20-27 stress replaces Nov 1-8).

The tuned scalar R=16 has validation returns [8,676, 20,785, 12,484].

## 2. The rules and the selections

| Rule | Selected ladder | Test mean | Test regret vs oracle | Test vs scalar |
|---|---|---:|---:|---:|
| mean + 0.25·min | 2/2/1/0 | 11,215 | 2,471 | -457 |
| CVaR (mean + 0.5·worst-half) | 2/2/1/0 | 11,215 | 2,471 | -457 |
| minimax regret | 2/2/1/0 | 11,215 | 2,471 | -457 |
| paired mean + 0.5·worst-half | 2/2/1/0 | 11,215 | 2,471 | -457 |
| regime-weighted CVaR | 2/2/1/0 | 11,215 | 2,471 | -457 |
| paired minimax | 6/2/2/2 | 9,700 | 3,986 | -1,972 |
| **hindsight best fixed** | **4/4/4/0** | **13,194** | **492** | **+1,522** |
| V26 hand 6/4/2/0 | 6/4/2/0 | 13,105 | 581 | +1,432 |
| oracle | per-event best | 13,686 | 0 | — |

The hindsight best fixed is `4/4/4/0` at 13,194; the V26 hand 6/4/2/0 is
13,105, only 89 AUD behind. No three-event rule selects either.

The paired-minimax rule is the only three-event rule that leaves the mild
ladder; it selects `[350:6, 1500:2, 5000:2, 15000:2]`, which is a near-duplicate
of the continuous 6/4/2/0 on the validation events. Its validation values are
Feb 14,187, Apr 38,018, Oct 17,921 versus 13,899/38,018/17,921 for 6/4/2/0:
a 288 AUD February advantage and identical April/October. On the test panel the
two ladders diverge catastrophically: January 2026 is **44,046** for 6/4/2/0 and
**3,785** for 6/2/2/2, a 40,261 AUD gap. The validation block cannot distinguish
them.

### 2.1 The full-pool exact LP: the good protective ladders are never selectable

The grid is confirmed exactly by a linear program that minimizes the
\(L_\infty\) reweighting from the uniform validation mixture subject to a
candidate being the argmax of the exact mean+0.25·min score. Only two
candidates are feasible:

| Candidate | Test mean | Minimum L∞ flip | Flip weights (Feb, Apr, Oct) |
|---|---:|---:|---|
| pool_0 (2/2/1/0) | 11,215 | 0.000 | uniform |
| pool_4 (6/2/2/2) | 9,700 | 0.149 | 0.483, 0.184, 0.333 |

All nine ladders that beat pool_0 on the test — including the good protective
6/4/2/0, 4/4/4/0, 8/6/4/1 and the 15k-floor ladders — are **infeasible**: no
weighting of the three validation events makes any of them the winner. The
nearest flippable alternative is the near-duplicate 6/2/2/2, and it loses 1,515
AUD/event. The flip distance 0.149 is **smaller than the n=3 sampling standard
error 0.272**; a statistically insignificant reweighting flips the shield to a
worse ladder.

This also corrects the V26 leave-one-out reading. The V26 Feb+Oct LOO selected
6/4/2/0 from a **six-candidate shortlist**; in the full 14-ladder pool, Feb+Oct
selects 6/2/2/2. The good protective ladder is a design choice, not a
data-selected one.

The bootstrap over validation events confirms the stability of the wrong
choice: mean+min selects 2/2/1/0 in 73.7% of resamples, CVaR in 64.6%,
minimax regret in 74.8%, paired in 62.5%, regime-weighted in 62.7%;
paired-minimax selects 6/2/2/2 in 68.5%. The selection is stable; the
**identification** is wrong.

Leave-one-event-out is equally revealing: dropping February selects the
continuous 6/4/2/0 under minimax regret; dropping April or October selects the
mild ladder. The V25.3 protective result is exactly the Feb+Oct pair.

## 3. Why this happens

The validation events span three scarcity types, but none is the January 2026
type: a long episode with many intervals above 5,000 AUD/MWh but few above
15,000. The two protective ladders differ mainly in the **1500 and 15000 MWh
reserves**; the three validation events do not exercise the state/price
combination that separates them. Their validation values are within 288 AUD;
their test January values differ by 40,261 AUD.

This is an **identification failure**, not a variance problem. More resamples
of the same three events cannot fix it; the missing regime must be added to the
validation support. The standard selection bound is also vacuous at n=3
(42,792 AUD for a 1,432 AUD effect), but the deeper problem is support, not
sample size.

## 4. The tail is not forecastable from pre-event features

A causal logistic classifier uses only the 24 hours before each event
(pre-event mean/max/std, previous 12 h mean/max, month, day of week) to predict
whether the protective 6/4/2/0 ladder beats the mild 2/2/1/0. Leave-one-event-out
on the 14 test windows:

| Metric | Value |
|---|---:|
| LOO accuracy | 0.500 |
| LOO balanced accuracy | 0.292 |
| LOO AUC | 0.083 |
| Policy event mean | 11,107 |
| Always mild | 11,215 |
| Always protective | **13,105** |
| Two-ladder oracle | 13,405 |

The two protection-favoring tails (January 2026 and October 2026 stress) get
predicted probability **0.067**; several events where mild wins get
probabilities above 0.5. The classifier is worse than always-mild and far below
always-protective. The pre-event features do not identify the tail.

The decomposition is decisive: always-protective captures **86%** of the
two-ladder oracle gain over always-mild (1,890 of 2,190 AUD/event); perfect
regime selection would add only **300 AUD**. The protection level is the
dominant decision; the timing/selection value is small and not forecastable.
The deployable policy is **protect, don't predict**.

## 5. Regime-diverse validation block

The V27 data audit built a **148-episode NSW1 catalog** (2021-01..2025-10,
508,320 intervals) from AEMO monthly archives. The V26 three-event block
contains only short episodes (<=30 min) and a maximum pre-event 24 h mean of
150 AUD/MWh; it has no long episode and no high-opportunity-cost event. That is
the composition gap.

The chronology-clean fallback is six windows after the V26 critic train
(Sep 2024-Jan 2025): **Feb, Mar, Apr, May, Jun, Oct 2025**, plus **Sep 2025**
as a calm control. They cover short clusters (Feb/Apr), a 1.5 h cluster (Mar),
long episodes (May/Jun), a single 20,300 spike (Oct), and calm (Sep). June is a
high-opportunity-cost long episode but is also in the V26 hand-value baseline;
the clean-six block excludes it. The full 10-window block (adding 2024-05,
2024-09, 2024-11, 2024-12) is clean only with a critic trained before
2024-05-08, which is a V28 experiment.

All windows are 2,304 rows (288 warm-up + 2,016 evaluation), complete SCADA,
zero infeasible intervals. Paths are under `data/expanded/v27_events/`.

## 6. Regime diversity and scale normalization restore identification

Adding the V27 event catalog changes the result. The validation block is now
**Feb, Mar, Apr, May, Oct 2025 plus September calm** (six events, all after the
V26 critic train; none in the hand-value baseline). The rank correlation between
validation score and test mean rises from **ρ=0.147 (p=0.615)** on the three V26
events to **ρ=0.433 (p=0.122)** on the six-event block. The exact LP now makes
the good 6/4/2/0 ladder feasible at an \(L_\infty\) reweighting of only
**0.073**; on the three-event block it was infeasible.

The selection result flips. Raw mean+min still selects the mild 2/2/1/0 (test
11,215; −457). But **scale-normalized paired minimax** — normalize each event
by the scalar, then maximize the worst paired gain — selects **6/4/2/0**, the
ladder that earns **+1,432 AUD/event** on the frozen test. The mechanism is
visible in the normalized ratios: mild has a higher mean (1.571 vs 1.518) but a
worse worst case (1.119 vs 1.170). The robust rule chooses protection.

Adding the high-opportunity June event (196,702 AUD for the scalar) raises the
rank correlation to **ρ=0.754 (p=0.002)** and makes every candidate feasible,
but raw rules over-protect to 12/8/4/0 (test 12,669; +996). **Scale
normalization fixes the level**: normalized mean+min and normalized
mixture-matched selection both return 6/4/2/0 (+1,432). The high-opportunity
event is useful for rank information but dangerous for the level unless the
returns are normalized.

The deployable recipe is therefore:

1. build a **regime-diverse** validation block (short, clustered, long,
   single-spike, calm);
2. **normalize** each event by a reference scalar policy;
3. select with a **robust score** (paired minimax, or mixture-matched
   mean+min);
4. keep the band-conditional guarantee at the selected ladder.

This is a positive protocol result, not a new general theorem. The six-event
block was chosen after V26 and the test panel is reused; the 2024-01
long-moderate event (the closest analogue to January 2026) is still missing and
is the next support gap.

## 7. Consequence: protect, don't predict

The V26 hand-shield result is robust: 6/4/2/0 earns +1,432 AUD/event over the
scalar. But **no predeclared three-event rule identifies it**. The rules select
either the mild ladder (which loses 457) or a near-duplicate that loses 1,972.
The selection rule, not the shield, is the binding problem. The causal regime
classifier is worse still (AUC 0.083; policy 11,107), and perfect regime
selection would add only 300 AUD over always-protecting.

The deployable decision is therefore simple: **choose the protective shield,
do not try to predict the tail.** The next experiment is regime-diverse
validation — add pre-cutoff events with the missing long-moderate-spike profile
(Dec 2024, Mar 2025, May 2025) — to test whether a separating event exists. If
it does, a regime-matched validation block can identify the right protective
ladder. If it does not, the identification failure is fundamental and the
prospective window is the only clean test.

The identification bound is in `docs/v27_selection_identifiability.md`: for a
binary choice between two validation-consistent ladders with test separation
\(\Delta\), a deterministic rule has worst-case regret at least \(\Delta\);
a randomized rule at least \(\Delta/2\). For the V27 pair the separation is
40,261 AUD, so even the randomized bound (20,130) is far above the observed
3,986 regret. The missing regime is the binding constraint.

Full data: `v27_candidate_returns.csv`, `v27_selection_rules.csv`,
`v27_selection_bootstrap.csv`, `v27_selection_loo.csv`, `v27_oracle.json`.
Prospective pre-registration: `preregistration.md`. Theory:
`docs/v27_selection_identifiability.md`.
