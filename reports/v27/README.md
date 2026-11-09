# V27: shield selection is an identification problem

**Question.** With a small number of pre-cutoff scarcity events, can any
selection rule identify the shield that generalizes to the frozen test panel?
We compare mean+min, CVaR-of-return, minimax regret, paired-difference,
paired-minimax, and regime-weighted selection on the same 14-ladder candidate
pool.

**Status.** Frozen V26 panel and candidate pool; 14 unique ladders, 238
candidate-event runs, zero infeasible intervals. The three-event block has no
rank information. The independent 2024 block (eight events, including a calm
week) ranks the ladders at rho=0.565; the naive p=0.035 is optimistic, and the event bootstrap is positive in 82.0%. Normalized mean+min selects
4/4/4/0, the best fixed ladder (+1,522 AUD/event). A same-label 2024-01
long-moderate event is a null separator. The V27 prospective window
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
2024-09, 2024-11, 2024-12) is clean for **shield selection** because the
candidate ladders are evaluated with the frozen hand value; the critic-training
chronology caveat applies to learned critics, not to this hand-value selection
experiment. The V28 experiment would retrain critics before 2024-05-08.

All windows are 2,304 rows (288 warm-up + 2,016 evaluation), complete SCADA,
zero infeasible intervals. Paths are under `data/expanded/v27_events/`.

## 6. Regime diversity and scale normalization restore identification

Adding the V27 event catalog changes the result. The validation block is now
**Feb, Mar, Apr, May, Oct 2025 plus September calm** (six events). **This block
is not independent of V26.** The February, April, and October windows contain
the same catalog episodes as the V26 shield-validation windows (the V27 windows
are shifted by one day), and September is the exact `sep_2025` window used in
V26 validation. Only March and May 2025 are new. The block is therefore a
retrospective consistency check: it tests whether adding long and calm support
makes the V26 hand ladder feasible, not whether the protocol would have selected
it blind. The rank correlation between validation score and test mean rises
from **ρ=0.147 (p=0.615)** on the three V26 events to **ρ=0.433 (p=0.122)** on
the six-event block. The exact LP now makes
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
block was chosen after V26 and the test panel is reused; because four of its six
events overlap V26 validation, it cannot confirm the V26 ladder independently.

## 6.1 The independent 2024 block: calm support identifies the best fixed ladder

The cleaner test uses eight events that predate the V26 hand-value tuning
(Jan/Jun/Jul 2025) and the V26 shield validation (Feb/Apr/Oct 2025):

| Window | Regime | Why it is independent |
|---|---|---|
| 2024-01-21 | long moderate | before hand tuning and V26 selection |
| 2024-05-08 | long high-opportunity | before hand tuning and V26 selection |
| 2024-06 | calm | before hand tuning and V26 selection |
| 2024-09-29 | single 15k | before hand tuning and V26 selection |
| 2024-11-27 | long | before hand tuning and V26 selection |
| 2024-12-06 | short cluster | before hand tuning and V26 selection |
| 2025-03-15 | clustered | not in V26 tuning or shield validation |
| 2025-05-13 | long | not in V26 tuning or shield validation |

On this block the scalar-normalized mean+min score ranks the 14 ladders with
**Spearman ρ=0.565** (naive p=0.035; the event bootstrap is the relevant inference); the raw score ranks them at ρ=0.336 (p=0.240).
The event bootstrap is less precise: the normalized rank correlation has median
0.398, 5th-95th -0.218 to 0.904, and is positive in 82.0% of resamples. The
point estimate is positive; the rank information is not tightly identified.
Five of the seven normalized rules — mean+min, CVaR, mean-regret, paired mean,
and mixture-matched — select **pool_2 = 4/4/4/0**, the best fixed ladder on the
frozen test (13,194 AUD/event, **+1,522 vs the scalar**, regret 492 against the
13,686 oracle). The support, not the rule, determines the winner: on the
clean-six block 4/4/4/0 is feasible only at an extreme L-infinity reweighting
of 0.833, while on the independent block it is the uniform winner at 0.000. The V26 hand 6/4/2/0 is second at 13,105 (+1,432). Raw rules
all select pool_11 = 12/8/4/0 (12,669; +996) because the 2024-05
high-opportunity event dominates raw returns; normalization is what fixes the
level. Two normalized rules fail: max-regret selects the near-duplicate
6/2/2/2 (9,700) and paired minimax selects 12/8/4/0 (12,669).

Leave-one-event-out is stable in the point estimate: **6 of 8** held-out
selections keep 4/4/4/0. Dropping the calm week flips to 12/8/4/0; dropping the
2024-11 long event flips to mild 2/2/1/0; dropping the 2024-12 short cluster
flips to 8/6/4/1. The event bootstrap is less reassuring: 4/4/4/0 is selected
in **43.6%** of resamples, mild in 23.1%, 12/8/4/0 in 19.9%; the median
bootstrap test mean is 12,669 (5th-95th: 7,049-13,194). The point selection is
the best fixed ladder; the selection uncertainty is real and is driven by
whether the block contains a calm event.

The calm week is the stabilizer. Without 2024-06, the normalized mean+min
selects 12/8/4/0 (12,669; +996); with it, 4/4/4/0 (13,194; +1,522). The
mechanism is visible in the normalized ratios. On the 2024-05 high-opportunity
event, mild earns 0.197 of the scalar and 4/4/4/0 earns 0.362; under-protection
is expensive. On the 2024-06 calm week, mild earns 3.785 and 12/8/4/0 earns
2.321; over-protection is expensive. Mean+min balances the two and selects
4/4/4/0. The three-event V26 block had neither a calm event nor this kind of
high-opportunity event, so it could not identify the balance.

### 6.1.1 Normalization is a target-weighting choice

The 4/4/4/0 selection depends on the scale used to compare events. Re-running
the independent-block selection under four economically meaningful
normalizations gives:

| Normalization | Selected ladder | Test mean | Gain vs scalar | Rank rho |
|---|---|---:|---:|---:|
| \(G/S\) (per-event scalar) | 4/4/4/0 | 13,194 | +1,522 | 0.565 |
| \((G-S)/\max(S,1000)\) | 4/4/4/0 | 13,194 | +1,522 | 0.565 |
| \((G-S)/\mathrm{median}(S)\) | 12/8/4/0 | 12,669 | +996 | 0.165 |
| \(\log((G+1)/(|S|+1))\) | 12/8/4/0 | 12,669 | +996 | 0.446 |

The ratio and gain-with-floor rules weight low-revenue events more heavily;
the common median scale and log ratio weight the high-opportunity events more
heavily. The first selects 4/4/4/0, the second over-protects to 12/8/4/0. Both
are protective and both beat the scalar by about 1,000-1,500 AUD/event, but
they are not the same policy. **Normalization is not neutral preprocessing: it
encodes the target event mixture.** The exact ladder is identified only after
the event weighting is predeclared; the protection level is the robust
conclusion.

### 6.1.2 The long-moderate label is a null separator

The V27 hypothesis was that the missing regime was a January-2026-like
long-moderate event (many intervals above 5k, none above 15k). The 2024-01-21
window is exactly that shape: 105 minutes, 12 intervals above 5k, zero above
15k, max 9,570. On this window **no shield, mild 2/2/1/0, and 4/4/4/0 all earn
exactly 50,980.56 AUD**; the heavier 12/8/4/0 loses 104 AUD and the extreme
12/12/12/12 ladder loses 3,804 AUD. The ladder is non-binding for the moderate
reserves. The January-2026
separation (44,046 vs 25,181) is therefore **not reproduced by a same-label
event**. The regime label does not identify the mechanism; the separation is
specific to the state/price path of that event. Identification comes from the
combination of high-opportunity and calm support, not from the long-moderate
label.

This also corrects the V27 prescription: adding a 2024-01 long-moderate window
would not have fixed the three-event block. Adding a calm week and a sustained
high-opportunity event does.

## 6.2 What the independent result changes

The deployable ladder is **4/4/4/0**, not 6/4/2/0. The difference is 89
AUD/event (0.7%): both are protective, both beat the scalar by more than 1,400
AUD/event, and both are far above the mild 2/2/1/0. The important decision is
protection versus under-protection, not the exact 350/1500 split.

The selection result is still retrospective: the test panel is reused, the
event catalog was built after V26, and the candidate pool is the V26 shortlist.
A 210-ladder predeclared grid is the robustness check against the candidate-pool
circularity; its result is reported in §6.3. The first full week of December
2026 is the only genuinely prospective test, and the protocols now disagree,
so that window can discriminate among them.

## 6.3 Predeclared grid robustness: the exact ladder is not identified

The 210-ladder robustness check uses the monotone reserve tuples in
{0,2,...,12} at 350/1500/5000/15000, defined independently of the V26 search.
On the independent block, normalized mean+min selects **6/6/6/2** with
validation score 1.7423, only **0.0102** above 4/4/4/0 (rank 4). On the frozen
test 6/6/6/2 earns **12,942 AUD/event (+1,269 vs the scalar)**, which is
**252 AUD/event below 4/4/4/0** (13,194; +1,522). The grid's rank correlation
across the 14 shared pool ladders is ρ=0.679 (p=0.094).

The top-10 grid ladders are near-duplicates on validation (scores within
0.0239), but their test performance is **negatively ranked** by the validation
score: Spearman **-0.904** (descriptive; the top-10 are selected near-ties). The selected 6/6/6/2 is the **worst** of
the top-10 on the test (12,942), while 6/6/0/0 is the best (13,208; +1,535) and
4/4/4/0 is sixth (13,194). The test spread is 266 AUD/event, about 2% of the
scalar revenue. This is a sharp negative result for exact-ladder selection:
within a near-tie band, the validation score does not rank the test, and can
anti-rank it. It also shows that the 14-pool "best fixed" 4/4/4/0 is not the
best tested ladder; 6/6/0/0 is 14 AUD better. We do not promote 6/6/0/0 because
it was chosen by looking at the test.

The broad grid therefore does **not** reproduce the exact 4/4/4/0 choice. The
top of the grid is a near-tie, and the exact ladder is not identified by this
evidence. The qualitative protection result survives: the selected grid ladder
still beats the scalar by 1,269 AUD/event and is far above the mild 2/2/1/0
(-457). The decision that is identified is **protection versus
under-protection**; the exact 350/1500/5000 split is a near-tie within the
protective family. The December 2026 window is pre-registered with both the
pool-based 4/4/4/0 and the grid-based 6/6/6/2 so it can discriminate.

The Dec 2026 window is the only genuinely prospective test.

## 6.4 Ten-event update, normalization and DASS (V28)

Two clean windows were added to the independent block: 2024-02-29 (clustered)
and 2024-08-05 (long high-opportunity). The ten-event block ranks the ladders
at **ρ=0.824** (naive p=0.00029); the event bootstrap median is **0.670**
(5th-95th 0.090-0.916, positive in **97.3%**). 4/4/4/0 is selected in **53.7%**
of bootstrap resamples and kept in **8/10** leave-one-out selections; test
13,194 (+1,522). The eight-event block remains the frozen primary; the ten-event
block is a stronger secondary.

The exact ladder is still not identified. Per-event ratio and gain-with-floor
normalization select 4/4/4/0; a common median scale or log ratio selects
12/8/4/0 (+996). Normalization is target weighting, not neutral preprocessing.
Bid-vector comparison shows the top-10 ladders are distinct on the stress
events but collapse into four classes on the calm week and 2025-03; 4/4/4/0
and 4/4/0/0 have equal test revenue but distinct bids. A DASS max-min
event-selection prototype does not beat random or chronological coverage
designs (12,694 vs 12,619 at size 6; 13,155 vs 13,153 at size 8), so the
missing January-2026 event cannot be manufactured by reweighting the catalog.
Full V28 report: `reports/v28/README.md`.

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

The corrected theory is in `docs/v27_selection_identifiability.md`. The
realized 288/40,261 pair is a **non-certification diagnostic**, not a regret
lower bound: if a rule happens to choose the better ladder, its January regret
is zero. A valid two-point minimax bound requires two explicitly constructed
worlds with opposite optimal actions and a total-variation penalty. The
earlier 20,130 deterministic/randomized claim is withdrawn.

The rare-regime bound is also corrected. The safe ladder is optimal under the
rare-regime distribution only if \(pB>(1-p)c\). At \(B=c=20{,}000\),
\(p=1/14\) the condition fails, so the bound is zero; a bound above the 1,432
effect requires \(B\approx311{,}000\). The empirical failure is the exact LP
and the event bootstrap, not the withdrawn bound. The binding constraint is
still the missing support.

Full data: `v27_candidate_returns.csv`, `v27_selection_rules.csv`,
`v27_selection_bootstrap.csv`, `v27_selection_loo.csv`, `v27_oracle.json`.
Prospective pre-registration: `preregistration.md`. Theory:
`docs/v27_selection_identifiability.md`.
