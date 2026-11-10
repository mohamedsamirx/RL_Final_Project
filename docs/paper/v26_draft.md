# Protection Caps the Value of Learning

**Substitution and the limits of dual-calibrated battery bidding**

## Abstract

Price-contingent inventory shields are widely used to keep battery storage
available for scarcity events. We prove an exact band-level condition for the
scenario LP that underwrites these shields: a discharge band is pinned by the
reserve ladder, and its bid is invariant to the learned continuation value,
whenever the band-specific reserve opportunity cost plus the critic cost
exceeds the band's gross marginal revenue. If the reserve cost alone exceeds it,
the band is pinned for *every* admissible critic. The set of bands in which a
critic can act therefore shrinks as protection deepens: protection and learned
valuation are economic substitutes. We test the prediction on Australian NEM
data with a strict pre-validation split, a causal dual-calibrated controller,
and an exact dual audit (767 perturbations, 448 identified, mean relative error
\(4.6\times10^{-13}\)). Deepening the scalar reserve from 0 to 20 MWh collapses
the spread across value models from **13,926 to 189 AUD per event** (74x), and
the generation bid becomes identical across value models; the learned critic
systematically under-protects even with 44,064 training intervals and 13 severe
episodes, and a dual-calibrated fixed point is generically unattainable because
a positive reserve dual requires the binding row that already prices the lower
bands. A finite-sample selection bound shows that the
three-event shield-validation block cannot certify the observed revenue
advantage. The selection problem is deeper than the rule: all predeclared
three-event rules select the mild ladder; paired minimax selects a near-duplicate
6/2/2/2 that looks 288 AUD better on validation and then loses 40,261 AUD in
January 2026. The validation data are consistent with both ladders, so no
validation-only rule can certify the better one. This is an
observational-equivalence statement, not a universal regret lower bound: the
realized 40,261 AUD gap does not imply that every rule must regret 20,130 AUD. A causal pre-event classifier is no better
(leave-one-event-out AUC 0.083, accuracy 0.50); always-protective captures 86%
of the two-ladder oracle gain and perfect regime selection would add only 300
AUD. A regime-diverse six-event block raises the rank correlation and selects
6/4/2/0 (+1,432), but four of its six events overlap V26 validation. An
independent block of 2024 events plus March/May 2025 and a 2024 calm week —
none used in V26 tuning or shield selection — ranks the 14 ladders at
\(\rho=0.565\) (naive \(p=0.035\); the event bootstrap is the relevant inference), and normalized mean+min selects 4/4/4/0, the
best fixed ladder in the 14-ladder pool on the frozen test (13,194; +1,522).
The bootstrap selects it in 43.6% of resamples and mild in 23.1%; calm support
is the stabilizer. A predeclared 210-ladder grid selects a different near-tie,
6/6/6/2 (12,942; +1,269), 0.010 above 4/4/4/0 on validation but 252 AUD below
it on the test, so the exact ladder is not identified; the protection level is.
Adding the 2024-02 and 2024-08 windows strengthens the block: ρ=0.824, bootstrap
median 0.670, positive in 97.3%, and 4/4/4/0 selected in 53.7% of resamples. A
decision-aware event-selection prototype does not beat random or chronological
coverage designs, so the missing January-2026 event cannot be manufactured by
reweighting the catalog. A same-label 2024-01 long-moderate event is a null
separator: no shield, mild, and 4/4/4/0 all earn exactly 50,981 AUD, so the
January-2026 separation is not a generic regime effect. The deployable conclusion is **protect by default, and if
calm-supported regime-diverse validation is available, select the protective
level with a scalar-normalized mean+min rule**. The contribution
is a structural cap on what learning can buy under a certified shield, an
observational-equivalence argument (with a correct constructed-world minimax bound) for shield selection, and the finding that shield
support, not shield depth or critic quality, is the binding problem.

## 1. Introduction

Battery bidding papers increasingly combine a learned price or value model with
a constrained optimization layer. The implicit premise is that a better
forecaster or critic improves the bid. We show that this premise has a sharp
boundary when the optimizer contains a **price-contingent reserve ladder**: the
ladder itself prices some bid bands out of the money, and on those bands the
critic cannot act.

The result is classical LP duality applied to a specific object: nested floors
on the bid curve, rather than a single physical state-of-charge floor. The
object matters because the floors are band-conditional: the row at threshold
\(\tau_k\) protects only the bands priced below \(\tau_k\). The highest band is
never protected, and a band priced exactly at a threshold is not in that
threshold's row. This incidence produces a measurable substitution curve.

We make four contributions.

1. **A band-zero theorem (Proposition 1).** For a fixed optimal dual, a band has
   zero optimal discharge whenever total opportunity cost exceeds gross
   marginal revenue. If the reserve opportunity cost alone exceeds it, the band
   is pinned for every critic with nonnegative cut slopes.
2. **A protection–learning substitution cap (Corollary 2).** The
   critic-sensitive band set is contained in the bands where the reserve cost is
   below gross revenue. The cap predicts that deeper shields shrink the set and
   the economic value of the critic; we measure the curve.
3. **A causal, strictly chronological evaluation.** The critic is trained on
   January 2025 only; February, April and October 2025 select the shield; the 14
   post-cutoff windows are frozen. The dual layer uses only the previous price
   and a trailing scarcity signal, and a future-price invariance test is
   mandatory for every controller.
4. **A negative dual-calibration result with an explanation.** The DC-PCIS
   fixed point is generically unattainable; the observed activation rate is a
   prediction of the active-set geometry. The identified set is small, the
   reserve dual is exact when identified, and a positive dual requires the
   binding row that already prices the lower bands.
5. **A shield-selection fragility result.** Severe validation is not sufficient:
   two of three leave-one-event-out pairs select the mild ladder, and the
   V25.3 protective result is exactly the Feb+Oct pair. The selection bound
   explains why a three-event block cannot settle the choice.

## 2. Related work

The value-matching idea is not new. Wang and Udell (2026) compare a
risk-adjusted conditional marginal value with an opportunity-cost dual on the
state-of-charge row. Wu et al. (2026) calibrate a conformal set on the learned
marginal opportunity value and dispatch conservatively inside it. Baker et al.
(2023) learn the marginal opportunity value; Secomandi (2010) characterizes
price- and inventory-dependent target levels; Jiang and Powell (2015) embed a
learned storage value in hour-ahead bidding; Pereira and Pinto (1991) construct
piecewise-linear future-cost cuts from duals. Imannezhad et al. (2026) use
quantile forecast errors plus a real-time reserve for NEM arbitrage. Our
contribution is not the value-matching condition; it is the **band-level cap on
where any critic can act**, its monotonicity in shield depth, and the measured
substitution curve.

## 3. The band-zero condition

The scenario LP maximizes expected cash flow plus a concave continuation value,
subject to scenario energy rows, a CVaR tail, and the ladder

\[
\frac{\Delta t}{\eta_d}\sum_{b:\,p_{d,b}<\tau_k}q_{d,b}\le E-R_k.
\]

Let \(\mu_k\ge0\) be the reserve multiplier, \(\alpha_{s,k}\ge0\) the hypograph
cut multiplier, and \(w_s=1/S+\nu_s\). Stationarity in \(q_{d,b}\) is

\[
\sum_s w_s C_{d,s,b}
=
\underbrace{\frac{\Delta t}{\eta_d}\sum_{k:\,p_{d,b}<\tau_k}\mu_k}_{\mathcal R_b}
+
\underbrace{\frac{\Delta t}{\eta_d}\sum_{s,k}\alpha_{s,k}a_k
\mathbf 1[p_{d,b}\le p_s]}_{\Lambda_b}
+\kappa_d+\gamma_b-\rho_b.
\]

**Proposition 1.** If
\(\mathcal R_b+\Lambda_b+\kappa_d+\gamma_b>\sum_s w_s C_{d,s,b}\), then
\(q_{d,b}^*=0\). If \(\mathcal R_b>\sum_s w_s C_{d,s,b}\), then
\(q_{d,b}^*=0\) for every admissible critic with \(a_k\ge0\).

The proof is complementary slackness. The reserve and critic terms are both
nonnegative and **add**; they do not compete one-for-one. This corrects the
natural but false statement that "reserve multipliers exceeding the critic's
marginal value" pin the band.

For the six-band grid and four thresholds, the incidence is:

| band | active rows |
|---:|---|
| 85, 150 | 350, 1500, 5000, 15000 |
| 350 | 1500, 5000, 15000 |
| 1500 | 5000, 15000 |
| 5000 | 15000 |
| 15000 | none |

The highest band is never protected. This is the economic boundary of the
band-conditional guarantee.

## 4. Protocol and measurement

**Split.** Critic train: September 2024 through January 2025, 44,064
intervals, 89 spikes at or above 5,000 AUD/MWh and 44 at or above 15,000
(13 severe episodes), all strictly before 2025-02-01. Baseline validation:
June/July 2025. Shield validation: February 1-9, April 5-12 and October 5-12
2025; February and April contain severe episodes. Test: 14 windows from
2025-11-01, with the Nov 1-8 calm slice replaced by Nov 20-27 (the Nov 25/26
severe episodes).

**Causality.** The dual layer uses the previous published price and the maximum
of the trailing hour. A regression test perturbs the current and future prices
and asserts that every controller's submitted bid is unchanged.

**Information–protection sweep.** For scalar \(R\in\{0,2,\ldots,20\}\), evaluate
the same LP with no continuation value, four hand values, a high-scarcity hand
value, and the ten-critic ensemble. The spread across models is the value of the
continuation value at depth \(R\).

**Bid invariance.** At the same state (the hand controller's energy
trajectory), compare the bid under the hand value and the learned ensemble;
measure the identical-bid fraction, the binding fraction, and the band distance
as functions of \(R\).

**Dual audit.** Perturb every reserve row across binding, above-floor,
below-floor and power-limited states and compare the dual with left/right finite
differences.

## 5. Results

### 5.1 The value of learning collapses with protection

| R (MWh) | Spread across value models | Hand spread | Learned - hand |
|---:|---:|---:|---:|
| 0 | 13,926 | 8,381 | -3,892 |
| 4 | 6,686 | 3,647 | -977 |
| 8 | 6,080 | 4,176 | -2,136 |
| 12 | 4,729 | 4,307 | -2,328 |
| 20 | 189 | 79 | -25 |

The spread is the difference between the best and worst continuation-value
model on the same three-event shield block. At R=0, choosing the value model is
worth 13,926 AUD per event; at R=20 it is worth 189 AUD. The generation bid is
identical across the hand and learned models in every sampled interval at R=20.
The cap is exact in the sample; the approach is non-monotone at moderate depth
because the active set changes. A linear fit gives a spread slope of -652 AUD
per MWh of reserve (95% event-bootstrap CI [-1,250, -272], \(R^2=0.85\)).

### 5.2 Shield selection is fragile

On the three-event block, the discrete hand ladder selects 2/2/1/0 (score
27,698) and the continuous selects 6/4/2/0 (26,755). The V25.2 curve scores
26,480. Two of three leave-one-event-out pairs select the mild ladder; the
V25.3 protective result is exactly the Feb+Oct pair. Adding April flips the
hand choice to mild because April's opportunity cost dominates the score.

The test explains why. In January 2026 the tuned scalar earns 45,909 AUD; the
continuous protective ladder earns 44,046 (-1,863), while the mild discrete
earns 25,181 (-20,728) and the learned ensemble 25,272 (-20,637). In October
2026 stress the scalar earns 59,949; continuous earns 64,358 (+4,409), while
the mild discrete earns 52,567 (-7,382) and the learned ensemble 42,091
(-17,858). The protective shield is tail insurance. The validation block saw
February and October but not a January-like event; April rewarded ordinary
release, so the score selected the mild ladder that the test tail punishes.
Severe validation is necessary but not sufficient: the type of scarcity in the
validation block must match the tail risk.

### 5.3 Every learned arm chooses mild

A six-arm factorial holds the architecture and candidate pool fixed and varies
the objective and the data: Jan-only mean, expanded real mean (44,064 intervals,
13 severe episodes), pinball (tau=0.05), tail-weighted (spike weight 5),
pinball+tail, and synthetic-augmented. Every arm selects the same 2/2/1/0
ladder. The frozen-test means are 11,482, 11,133, 11,482, 11,485, 11,482 and
11,838 AUD; the hand 6/4/2/0 shield earns 13,105. Expanding real data does not
help (it is slightly worse than Jan-only), pinball and tail weighting are
indistinguishable from the mean objective, and synthetic scarcity augmentation
is the best learned arm but remains 1,267 AUD below the hand shield. The
under-protection is a property of the value-function/optimizer coupling, not of
data coverage or the risk objective.

### 5.4 Dual audit and causal DC-PCIS

767 perturbations, 448 identified, 0 kinks, mean relative error
\(4.6\times10^{-13}\), max \(8.4\times10^{-12}\). On the three-event shield
block with the causal signal, the static shield scores 24,007 AUD; the full
DC-PCIS (kappa=5, eta=0.5) scores 23,999, the dual-only arm 24,107, and the
price-only arm 24,169. The full rule does not dominate; the price-only arm
improves both mean and worst event, but by less than 1% of the score. The 24 h
arm is a static no-op. The activation rate is a prediction of the identified
set, not a tuning defect. The frozen test and factorial results are in the
repository report.

### 5.5 Selection is not identified by three events

We compare six predeclared selection rules on a 14-ladder pool and the three
shield events. Mean+min, CVaR, minimax regret, paired-mean and regime-weighted
selection all choose the mild 2/2/1/0; paired minimax chooses
\(6/2/2/2\). The mild ladder earns 11,215 AUD on the test and loses 457 versus
the scalar; the paired-minimax ladder earns 9,700 and loses 1,972. The
hindsight best fixed ladder is 4/4/4/0 at 13,194 (regret 492 against the
13,686 oracle); the V26 hand 6/4/2/0 is 13,105, only 89 AUD behind. **No
three-event rule selects either.**

The failure is identification, not variance. An exact linear program minimizes
the \(L_\infty\) reweighting from the uniform validation mixture subject to a
candidate being the argmax of the mean+0.25·min score. Only two candidates are
feasible: the mild 2/2/1/0 (zero reweighting) and the near-duplicate 6/2/2/2
(\(L_\infty=0.149\)). All nine ladders that beat mild on the test, including
the good 6/4/2/0, are **infeasible**: no reweighting of the three validation
events selects them. The flip 0.149 is smaller than the n=3 sampling standard
error 0.272. The V26 Feb+Oct leave-one-out selected 6/4/2/0 from a
six-candidate shortlist; in the full 14-ladder pool it selects 6/2/2/2.

The pairwise failure is stark: 6/4/2/0 and 6/2/2/2 have validation returns
13,899/38,018/17,921 and 14,187/38,018/17,921 — a 288 AUD February difference
and identical April/October — while their January 2026 returns are 44,046 and
3,785, a 40,261 AUD gap. This is a diagnostic of non-certification, not a
regret lower bound. Under the corrected rare-regime construction, the safe
ladder is optimal only if \(pB>(1-p)c\); at \(B=c=20{,}000\), \(p=1/14\)
the condition fails and the bound is zero. A bound above the 1,432 effect
requires \(B\approx311{,}000\). The earlier 7,857 AUD claim is withdrawn.
Adding more events of the same regime cannot help; the validation block lacks
the support that separates the ladders.

### 5.6 The tail is not forecastable: protect, don't predict

A causal logistic classifier uses only the 24 hours before each event to
predict whether 6/4/2/0 beats 2/2/1/0. Leave-one-event-out: accuracy 0.500,
balanced accuracy 0.292, AUC 0.083. The two protection-favoring tails (January
2026 and October 2026 stress) get predicted probability 0.067; several
mild-favoring events get probabilities above 0.5. The policy earns 11,107, below
always-mild (11,215) and far below always-protective (13,105). The two-ladder
oracle is 13,405: always-protective captures 86% of the oracle gain over
always-mild, and perfect regime selection would add only 300 AUD. The
protection level dominates; the timing value is small and not forecastable.

Two support failures compound the result. The validation block is all
severe/moderate, while the test panel is 43% calm; the protective ladder's worst
test regret (6,829 AUD) is in a calm event, and the density ratio there is
undefined. And the mean+0.25·min score is not coherent: it is not translation
invariant (\(\rho(X+c)=\rho(X)+1.25c\)) and is superadditive. At \(n=3\),
CVaR with \(\alpha\ge2/3\) equals the maximum, so the CVaR rule collapses to
a mean-max rule. The selection problem is a support and coherence problem, not
a search over rules.

### 5.7 Regime diversity and normalization restore identification

The negative result is specific to the three-event block. A six-event block —
February, March, April, May, October 2025 plus September calm — raises the
validation-to-test rank correlation from \(\rho=0.147\) (\(p=0.615\)) to
\(\rho=0.433\) (\(p=0.122\)). This block is not independent of V26: the
February, April, and October windows contain the same catalog episodes as the
V26 shield validation (shifted by one day), and September is the exact V26
validation window. Only March and May are new. The block is a retrospective
consistency check, not a blind confirmation. The exact LP makes the good 6/4/2/0 ladder
feasible at an \(L_\infty\) reweighting of 0.073; on the three-event block it
was infeasible.

The selection flips. Raw mean+min still selects mild (11,215; -457). But
**scale-normalized paired minimax** — normalize each event by the scalar, then
maximize the worst paired gain — selects 6/4/2/0, which earns **+1,432
AUD/event** on the frozen test. Mild has the higher mean normalized ratio
(1.571 vs 1.518) but the worse worst case (1.119 vs 1.170); the robust rule
chooses protection.

Adding the June high-opportunity event (196,702 AUD for the scalar) raises the
rank correlation to \(\rho=0.754\) (\(p=0.002\)) and makes every candidate
feasible, but raw rules over-protect to 12/8/4/0 (12,669; +996). Normalizing
each event by the scalar fixes the level: normalized mean+min and
mixture-matched selection both return 6/4/2/0 (+1,432).

The deployable protocol is: build a regime-diverse validation block; normalize
each event by a reference scalar; select with a robust score (paired minimax or
mixture-matched mean+min); keep the band-conditional guarantee. This is a
protocol result, not a new theorem. The six-event block was chosen after V26,
the test panel is reused, and four of its six events overlap V26 validation. The
independent check uses 2024 windows (which predate the hand-value tuning and the
V26 shield validation) plus March/May 2025 and a 2024 calm week; the Dec 2026
window is the only genuinely prospective test.

### 5.8 Independent 2024 validation identifies 4/4/4/0

The clean-six block is not independent of V26: four of its six events overlap
the V26 shield validation or the September validation window. The cleaner block
uses eight events that predate both the hand-value tuning (Jan/Jun/Jul 2025) and
the V26 shield validation (Feb/Apr/Oct 2025): 2024-01-21 (long moderate),
2024-05-08 (long high-opportunity), 2024-06 (calm), 2024-09-29 (single 15k),
2024-11-27 (long), 2024-12-06 (short cluster), 2025-03-15 (clustered), and
2025-05-13 (long).

On this block the scalar-normalized mean+min score ranks the 14 ladders at
\(\rho=0.565\) (naive \(p=0.035\); the event bootstrap is the relevant inference); the raw score ranks them at \(\rho=0.336\)
(\(p=0.240\)). The event bootstrap of the normalized rank correlation has
median 0.398 (5th-95th -0.218 to 0.904) and is positive in 82.0% of resamples;
the point estimate is positive but not tightly identified. Five of seven normalized rules — mean+min, CVaR, mean-regret,
paired mean, and mixture-matched — select **4/4/4/0**, the best fixed ladder on
the frozen test (13,194 AUD/event; **+1,522 vs the scalar**; regret 492 against
the 13,686 oracle). The V26 hand 6/4/2/0 is second at 13,105 (+1,432). Raw rules
select 12/8/4/0 (12,669; +996) because the 2024-05 high-opportunity event
dominates raw returns; normalization fixes the level. Max-regret selects the
near-duplicate 6/2/2/2 (9,700) and paired minimax selects 12/8/4/0 (12,669), so
the robust-label rules are not uniformly safe.

Leave-one-event-out keeps 4/4/4/0 in 6 of 8 held-out selections; dropping the
calm week flips to 12/8/4/0, dropping 2024-11 flips to mild, and dropping
2024-12 flips to 8/6/4/1. The event bootstrap selects 4/4/4/0 in 43.6% of
resamples, mild in 23.1%, and 12/8/4/0 in 19.9%, with a median test mean of
12,669 (5th-95th 7,049-13,194). The point selection is the best fixed ladder;
the uncertainty is real. Calm support is the stabilizer: without the 2024-06
week, mean+min selects 12/8/4/0; with it, 4/4/4/0. On the high-opportunity
2024-05 event mild earns 0.197 of the scalar and 4/4/4/0 earns 0.362; on the
2024-06 calm week mild earns 3.785 and 12/8/4/0 earns 2.321. Mean+min balances
under- and over-protection.

### 5.8.1 The exact ladder is not identified by a broader grid

The 14-ladder pool is the V26 shortlist, so the 4/4/4/0 result could be a
candidate-pool artifact. A predeclared monotone grid of 210 ladders (reserves
in {0,2,...,12} at 350/1500/5000/15000, defined independently of the V26
search) selects **6/6/6/2** on the independent block, with validation score
1.7423 versus 1.7321 for 4/4/4/0 — a margin of 0.0102. On the frozen test
6/6/6/2 earns 12,942 AUD/event (+1,269), 252 below 4/4/4/0. The grid's rank
correlation across the 14 shared pool ladders is \(\rho=0.679\)
(\(p=0.094\)).

The top-10 grid ladders are near-duplicates on validation (scores within
0.0239), but their test performance is **negatively ranked** by the validation
score: Spearman **-0.904** (descriptive; the top-10 are selected near-ties). The selected 6/6/6/2 is the
**worst** of the top-10 on the test (12,942), while 6/6/0/0 is the best
(13,208; +1,535) and 4/4/4/0 is sixth (13,194). The test spread is 266
AUD/event, about 2% of scalar revenue. This is a sharp negative result for
exact-ladder selection: within a near-tie band, the validation score does not
rank the test, and can anti-rank it. It also shows that the 14-pool "best
fixed" 4/4/4/0 is not the best tested ladder; 6/6/0/0 is 14 AUD better. We do
not promote 6/6/0/0 because it was chosen by looking at the test.

The broad grid therefore does not reproduce the exact ladder. The top of the
grid is a near-tie; the exact 350/1500/5000 split is not identified. The
qualitative protection result survives: the selected grid ladder still beats
the scalar by 1,269 AUD/event and is far above mild (-457). The identified
decision is protection versus under-protection; the exact ladder within the
protective family is a near-tie. The December 2026 window is pre-registered
with both 4/4/4/0 and 6/6/6/2.

### 5.8.2 Normalization is a target-weighting choice

The 4/4/4/0 selection depends on the event scale. On the independent block:

| Normalization | Selected ladder | Test mean | Gain vs scalar |
|---|---|---:|---:|
| \(G/S\) | 4/4/4/0 | 13,194 | +1,522 |
| \((G-S)/\max(S,1000)\) | 4/4/4/0 | 13,194 | +1,522 |
| \((G-S)/\mathrm{median}(S)\) | 12/8/4/0 | 12,669 | +996 |
| \(\log((G+1)/(|S|+1))\) | 12/8/4/0 | 12,669 | +996 |

The ratio and gain-with-floor rules weight low-revenue events more heavily;
the common median scale and log ratio weight the high-opportunity events more
heavily. The first selects 4/4/4/0, the second over-protects to 12/8/4/0. Both
are protective and both beat the scalar, but they are not the same policy.
Normalization is not neutral preprocessing: it encodes the target event
mixture. The exact ladder is identified only after the event weighting is
predeclared; the protection level is the robust conclusion.

### 5.9 The long-moderate label is a null separator

The V27 hypothesis was that the missing regime was a January-2026-like
long-moderate event: many intervals above 5k, none above 15k. The 2024-01-21
window is exactly that shape (105 minutes, 12 intervals above 5k, zero above
15k, max 9,570). On it, no shield, mild 2/2/1/0, and 4/4/4/0 all earn **exactly
50,980.56 AUD**; the heavier 12/8/4/0 loses 104 AUD and the extreme
12/12/12/12 ladder loses 3,804 AUD. The ladder is non-binding for the moderate
reserves. The January-2026 separation
(44,046 vs 25,181) is therefore not reproduced by a same-label event. The regime
label does not identify the mechanism; the separation is specific to the
state/price path. Identification comes from the combination of a sustained
high-opportunity event and a calm event, not from the long-moderate label.

### 5.10 Ten-event block, behavioral equivalence and the DASS negative result

Two clean windows, 2024-02-29 (clustered) and 2024-08-05 (long
high-opportunity), extend the independent block to ten events. The
scalar-normalized mean+min score now ranks the 14 pool ladders at
\(\rho=0.824\) (naive \(p=0.00029\)); the event bootstrap median is
**0.670**, 5th-95th **0.090-0.916**, positive in **97.3%** of resamples. The
selected ladder remains 4/4/4/0 (13,194; +1,522), chosen in **53.7%** of
bootstrap resamples and kept in **8/10** leave-one-out selections. The ten-event
block is a stronger retrospective check, not a confirmatory test.

The exact ladder is still not identified. Re-running the selection under four
normalizations gives 4/4/4/0 for \(G/S\) and \((G-S)/\max(S,1000)\), but
12/8/4/0 (+996) for \((G-S)/\mathrm{median}(S)\) and the log ratio.
Normalization encodes the target event mixture: the per-event ratio weights the
calm week heavily, while a common scale weights the high-opportunity events
heavily. The protection level is robust; the exact split is not.

A bid-vector equivalence test sharpens the point. On January 2026, 2024-05 and
2024-11, all top-10 grid ladders produce distinct bids; on the calm week and
2025-03 they collapse into four classes. 4/4/4/0 and 4/4/0/0 have identical
test revenue (13,194.04) but distinct bids on all five events, so revenue
equality is not behavioral equivalence. 6/6/6/2 and 6/6/0/0 are identical on
the calm week and 2025-03, but differ on January 2026 by 3,722.52 AUD — the
entire 265.9 AUD/event near-tie is a one-event phenomenon.

Finally, a DASS prototype selects validation subsets to maximize the minimum
pairwise separation. On the ten-event block it does **not** beat simple
baselines: at size 6 the mean test is 12,694 for DASS versus 12,619 for random
coverage-matched subsets; at size 8 it is 13,155 versus 13,153. Chronological
coverage is 13,194 at both sizes. The max-min objective saturates, and the
coverage constraint does most of the work. Decision-aware event selection
cannot create the missing January-2026 state/price path. This is a negative
result for DASS as a selector, but a useful diagnostic of why regime-diverse
validation is necessary and still insufficient.

### 5.11 External validity: duration and region

The 4-hour, 20 MWh NSW1 result is local. Three checks bound it.

A full 210-ladder bid-vector equivalence test gives **210 distinct classes on
2024-05** but only **155 on January 2026**, where the largest class contains ten
`12/12/*/*` ladders. The event determines which reserve thresholds are
decision-relevant; exact-parameter identification is not well-posed without the
target event class.

Scaling the asset to 10/20/40 MWh flips the optimal ladder. At 10 MWh the
selection rule picks mild and loses **3,489 AUD/event** versus the scalar
(best: 12/8/4/0, +367). At 40 MWh it picks 12/8/4/0 (+1,490) while mild is best
(+2,883). The 4-hour protection benefit is not a universal storage law.

On SA1 the scalar dominates every NSW1 ladder. With scalar in the candidate set
the rule selects scalar (59,352 AUD/event); ladder-only it selects 4/4/4/0 and
loses **29,014 AUD/event** with rank correlation ≈ 0. The best NSW1 ladder
still loses 10,590. The scalar fallback is essential; the protection class is
region-conditioned.

Corrected sign consistency among informative events reaches 0.667 (size 6) and
0.500 (size 8); the earlier 0.500 cap was a tie-counting artifact. Rank stability
is negative, so the validation events disagree about the ranking. No event
selection heuristic repairs the missing target. The correct object is a
context-conditioned policy class plus a scalar fallback, not a unique ladder.

### 5.12 Advantage-certified protection fails at onsets

CABS chooses a reserve ladder only when a contamination-weighted, baseline-relative
scenario advantage score (not a lower bound) is positive, with the scalar as an explicit fallback. Over 41
NSW1/SA1 events it averages 24,597 AUD/event versus 57,106 for the scalar and
wins only 23/41; the robust correction adds 2,758 AUD/event over the mean-only
ablation, but the losses concentrate at onsets (SA1 2026-01-26: −270,123; NSW1
2024-05: −156,383). The mechanism is measured: 58.8% of distinct onsets in the
2021–2025 catalog begin from a zero-severity trailing day, where the hazard is
0.44% versus 8.28% in the highest severe bin. A causal abstention rule can see at
most 41.2% of onsets; the scalar is insurance against the rest. A scalar option is
not a safety guarantee: CABS had the baseline available and still lost 32,509
AUD/event on average.

The first V30 representation claim was invalid and is withdrawn: the
continuation term is weighted by each band's clearing mask, so a state-only
value does not add a common marginal to every band. Exact representability is
an inverse-optimization feasibility problem over a concave value function. V31
finds no genuine gap once the target pair is required to be jointly
shield-realizable: 22,734 two-band pairs, zero unshielded-infeasible cases.
V33/V34 find a genuine three-band gap for state-dependent protection for every
real cap \(c<5\) (low interval slope ≤150, high interval slope ≥250, violating
concavity), with a 166.67 AUD objective-regret lower bound. The gap survives
monotone adaptive protection (3,000/3,000), while fixed reserve ladders show no
gap in 2,877 sampled cells; the fixed-ladder statement is a conjecture. The structural branch is closed for the deployed fixed ladder
and open for adaptive state-dependent protection.

## 6. What the result does and does not say

The band-zero condition is exact for a fixed dual and a stable active set. It is
not a global dynamic regret theorem: a critic can change the state of charge and
therefore future LPs. The correct cumulative statement is occupancy-weighted.
The monotonicity of the critic-sensitive set in \(R\) is a tested prediction,
not a theorem, because changing \(R\) can change the active set and the duals.
The DC non-attainability is a non-genericity argument, not a proof.

The selection result is retrospective, not confirmatory. The frozen test panel
is reused, the V27 catalog was built after V26, and the candidate pool is the
V26 shortlist. The independent block excludes the V26 tuning and shield events,
but the events were still chosen with knowledge of the broader catalog. The
event bootstrap of the rank correlation is positive in 82.0% of resamples and
the selection bootstrap picks 4/4/4/0 in 43.6%, so the point estimate is not a
certificate. The December 2026 window is the only genuinely prospective test;
the protocols disagree (mild 2/2/1/0, 6/4/2/0, 4/4/4/0), so that window can
discriminate among them. The 4/4/4/0 and 6/4/2/0 ladders differ by only 89
AUD/event on the frozen test; the robust conclusion is the protection level,
not the exact ladder.

## 7. Conclusion

A certified reserve ladder does not merely constrain the battery; it caps what
a better continuation value can buy. The cap is exact band by band, measurable
on NEM data, and it explains why a sophisticated critic and a dual-calibrated
feedback rule can lose to a hand-designed shield. The selection result sharpens
the practical implication: with a small, regime-incomplete validation block, no
rule can identify the right shield, and a pre-event classifier cannot find the
tail. The default is to protect, not to predict. If a calm-supported,
regime-diverse block can be built, normalize each event by a reference scalar
and select with a mean+min score. On the independent 2024 block this recovers
4/4/4/0, the best fixed ladder, at +1,522 AUD/event; the clean-six block
recovers 6/4/2/0 at +1,432; a 210-ladder grid recovers a different near-tie,
6/6/6/2, at +1,269. The difference among the protective ladders is 89-253
AUD/event; the decision that matters is protection versus under-protection. The selection is not yet certifiable: the bootstrap selects
4/4/4/0 in 43.6% of resamples, and a same-label long-moderate event does not
separate the ladders. Invest in validation support — especially calm and
sustained high-opportunity events — before investing in a better forecaster or
a more elaborate selection rule.
