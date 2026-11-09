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
advantage. The contribution is a structural cap on what learning can buy under
a certified shield, not another controller.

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

## 6. What the result does and does not say

The band-zero condition is exact for a fixed dual and a stable active set. It is
not a global dynamic regret theorem: a critic can change the state of charge and
therefore future LPs. The correct cumulative statement is occupancy-weighted.
The monotonicity of the critic-sensitive set in \(R\) is a tested prediction,
not a theorem, because changing \(R\) can change the active set and the duals.
The DC non-attainability is a non-genericity argument, not a proof.

## 7. Conclusion

A certified reserve ladder does not merely constrain the battery; it caps what
a better continuation value can buy. The cap is exact band by band, measurable
on NEM data, and it explains why a sophisticated critic and a dual-calibrated
feedback rule can lose to a hand-designed shield. The practical implication is
to invest in the protection level and the validation design before investing in
a better forecaster.
