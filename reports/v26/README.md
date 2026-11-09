# V26: Protection caps the value of learning

**Question.** Does a certifiable price-contingent reserve ladder reduce the
economic value of a better continuation-value critic? And can a dual-calibrated
feedback rule improve on a static shield once the price signal is causal and the
critic is trained strictly before validation?

**Status.** Strict chronological evaluation on 14 post-cutoff windows. Critic
training uses the **expanded pre-February panel**: September 2024 through
January 2025, 44,064 intervals, 89 spikes at or above 5,000 AUD/MWh and 44 at or
above 15,000 (13 severe episodes), all strictly before 2025-02-01. Baseline
tuning uses June/July 2025. Shield validation uses **February 1-9, April 5-12
and October 5-12, 2025**; February and April contain severe episodes. The test
panel replaces the calm Nov 1-8 slice with **Nov 20-27**, which contains the
Nov 25/26 severe episodes. No genuinely fresh post-2026-11-07 data is available.

**Bottom line.** V26 corrects the V25.3 noncausal price signal and the
train/validation chronology, then tests the **protection–learning substitution
cap**: as the reserve ladder deepens, the set of bid bands whose quantity can
depend on the critic shrinks, and the spread in performance across value models
falls. The spread collapses from **13,926 AUD per event at R=0 to 189 AUD at
R=20** (slope -652 AUD/MWh, 95% CI [-1,250, -272]). The hand continuous ladder
**replicates the V25.3 positive result on a re-cut test panel**: +1,432 AUD per
event over the tuned scalar (p = 0.008; event CI [559, 2,337]; Holm 0.156). The
three-event validation score, however, selects the mild discrete ladder, which
**loses 457 AUD per event**; the protective Feb+Oct leave-one-out ladder wins.
The expanded ten-critic ensemble still chooses the mild ladder and loses 1,972
AUD per event to the hand continuous; data coverage and objective arms do not
close the gap. The full DC-PCIS is statistically indistinguishable from the
static shield (+66 AUD, p = 0.95): the shield, not the learning or the dual
feedback, carries the result. Results are reported below.

## 1. P0 corrections relative to V25.3

| Issue | V25.3 | V26 |
|---|---|---|
| DC price signal | realized `RRP[t]` (noncausal) | previous price + trailing one-hour scarcity signal |
| DC tuning objective | price arm tuned with `risk_only`, tested with `mean` | same value mode in tuning and test |
| Effective-update denominator | 26/2,304 reported as 0.11% | **1.13% of scheduled updates; 0.094% of intervals** |
| Critic chronology | Jan + Apr train, Feb validation (Apr after Feb) | **Sep 2024 - Jan 2025**; Feb/Apr/Oct validation |
| Severe validation | one severe event (Feb) | **two severe events (Feb, Apr)** plus Oct |
| Ensemble pool | repaired after per-seed selections | predeclared from the hand candidate pool |
| Quantile baseline | absolute trigger inactive on test | relative 24 h vs 3-day q95, tuned on Jun/Jul |
| Dual checks | 12 perturbations | **767 cases, 448 identified** |
| Causal regression test | none | future-price invariance for every controller |

## 2. Theory: the band-zero condition

For discharge band \(b\), stationarity in the scenario LP is

\[
\sum_s w_s C_{d,s,b}
=
\mathcal R_b+\Lambda_b+\kappa_d+\gamma_b-\rho_b,
\qquad
\mathcal R_b=\frac{\Delta t}{\eta_d}\sum_{k:\,p_{d,b}<\tau_k}\mu_k,
\]

where \(\mathcal R_b\) is the reserve opportunity cost and \(\Lambda_b\ge0\)
is the critic/cut term. If

\[
\mathcal R_b+\Lambda_b+\kappa_d+\gamma_b>\sum_s w_s C_{d,s,b},
\]

then \(q_{d,b}^*=0\): the band is pinned by the constraints, not by the critic.
If \(\mathcal R_b\) alone exceeds gross marginal revenue, the band is pinned for
**every** admissible critic. The critic-sensitive band set is therefore

\[
B_{\mathrm{critic}}
=
\left\{b:\ \mathcal R_b(\mu)+\Lambda_b(a)
<\sum_s w_s C_{d,s,b}-\kappa_d-\gamma_b\right\},
\]

which shrinks as the ladder deepens. Protection and learned valuation are
economic substitutes.

The exact band incidence for the four thresholds is:

| discharge band | active reserve rows |
|---:|---|
| 85 | 350, 1500, 5000, 15000 |
| 150 | 350, 1500, 5000, 15000 |
| 350 | 1500, 5000, 15000 |
| 1500 | 5000, 15000 |
| 5000 | 15000 |
| 15000 | none |

The highest band is never protected; the 350 band is not in the 350 row.

Full derivation: `docs/v26_protection_substitution.md`.

## 3. Protocol

| Role | Windows | Use |
|---|---|---|
| Critic train | **Sep 2024 - Jan 2025** | 44,064 intervals, 10 seeds, 30 epochs, no synthetic data |
| Baseline validation | Jun, Jul 2025 | hand value, scalar, quantile, fixed |
| Shield validation | **Feb 1-9, Apr 5-12, Oct 5-12 2025** | discrete, continuous, learned, ensemble, DC |
| Test | 14 windows from 2025-11-01; Nov 20-27 stress replaces Nov 1-8 | frozen evaluation |

## 4. Results

### 4.1 Strict shield selection is event-composition dependent

On the three-event shield block (Feb 1-9, Apr 5-12, Oct 5-12), the discrete
hand ladder selects **2/2/1/0** (score 27,698 AUD; Feb 12,880, Apr 41,915,
Oct 18,640), while the continuous hand ladder selects **6/4/2/0** (score 26,755;
Feb 13,899, Apr 38,018, Oct 17,921). The V25.2 curve selects 2.73/2.61/2.22/0.51
(score 26,480). Adding April flips the hand choice to the mild ladder because
the mild ladder's April revenue is 3,897 AUD higher, which outweighs its
1,019 AUD February loss under the mean-plus-min score.

The leave-one-event-out selections make the fragility explicit:

| Selected on | Held out | Selected ladder | Held-out value |
|---|---|---|---:|
| Feb + Apr | Oct | discrete 2/2/1/0 | 18,640 |
| Feb + Oct | Apr | continuous 6/4/2/0 | 38,018 |
| Apr + Oct | Feb | discrete 2/2/1/0 | 12,880 |

Two of the three pairs select the mild ladder. The V25.3 protective result is
exactly the **Feb+Oct** pair; adding April reverses it. A severe validation
block does not guarantee a protective shield if the severe event's opportunity
cost dominates the score.

All five expanded per-seed critics select the mild 2/2/1/0 ladder. Their
three-event validation scores are 25,382, 25,783, 25,793, 26,009 and 26,130
AUD; validation means 22,148-22,790 and minima 12,938-13,444. The ten-critic
ensemble also selects 2/2/1/0 (mean 22,436 vs 20,793 for 6/4/2/0 and 19,695 for
8/6/4/2). Tripling the critic-training data and including 13 severe episodes did
not change the critic's preference. This is a **data-coverage falsification**:
the under-protection is not caused by a scarcity-poor training set.

### 4.2 Information–protection substitution: the value of learning collapses

The same scalar-reserve LP was evaluated with seven continuation-value models:
no value, four hand values, a high-scarcity hand value, and the expanded
ten-critic ensemble. The spread across models is the economic value of the
continuation value at that protection depth.

| R (MWh) | Spread across models | Hand-model spread | Value of any value | Learned − hand |
|---:|---:|---:|---:|---:|
| 0 | **13,926** | 8,381 | 13,926 | −3,892 |
| 4 | 6,686 | 3,647 | 6,686 | −977 |
| 8 | 6,080 | 4,176 | 6,080 | −2,136 |
| 12 | 4,729 | 4,307 | 4,729 | −2,328 |
| 20 | **189** | 79 | 0 | −25 |

At R=0 the choice of continuation value is worth 13,926 AUD per shield event;
at R=20 it is worth 189 AUD. The hand-model spread falls from 8,381 to 79. The
critic's value is capped by the shield, exactly as the band-zero condition
predicts. The learned-vs-hand gap is non-monotone at moderate depth because the
active set changes, but it collapses to −25 AUD at R=20. This is the central
V26 result: protection and learned valuation are economic substitutes, and the
substitution is large. A linear fit gives a spread slope of **−652 AUD per
MWh** of reserve (95% event-bootstrap CI [−1,250, −272], R² = 0.85): each
additional MWh of protection buys about 0.65k AUD less dependence on the
continuation value.

### 4.3 Bid-level critic sensitivity: the cap is real but not smooth

At the same state (the hand controller's energy trajectory), the generation bid
under the expanded ten-critic ensemble differs from the hand bid by 2-3 MW on
average at R=0-12, but is **identical in every sampled interval at R=20**:

| R (MWh) | reserve binds | identical bid | mean generation distance |
|---:|---:|---:|---:|
| 0 | 0.0% | 77.2% | 2.25 MW |
| 4 | 69.5% | 75.6% | 2.44 MW |
| 8 | 71.5% | 70.3% | 2.90 MW |
| 12 | 81.3% | 76.8% | 2.03 MW |
| 20 | 100% | 88.2% | 0.00 MW |

The deep-shield cap is exact in the sample: R=20 pins the generation bid. The
approach is not monotone because the active set changes: at R=4-8 the shield
binds more often than at R=0, but the critic still reallocates the unmasked
bands, and that reallocation is larger than at R=0. The remaining 11.8% at R=20
is the **consumption** bid, which the reserve ladder does not constrain. The
prediction to test is the cap, not a smooth monotone curve.

### 4.4 Causal DC-PCIS

The dual-calibrated rule uses the previous published price and a trailing
one-hour scarcity signal; the future-price invariance test passes. On the
three-event shield block:

| Method | Validation mean | Validation min | Validation score |
|---|---:|---:|---:|
| Static ensemble shield | 20,794 | 12,855 | 24,007 |
| DC-PCIS full (κ=5, η=0.5) | 20,786 | 12,852 | 23,999 |
| DC-PCIS dual-only (κ=0) | 20,904 | 12,812 | 24,107 |
| DC-PCIS price-only (κ=0) | 20,896 | 13,092 | **24,169** |

The full dual-plus-risk rule is 8.6 AUD below static on the score; the dual-only
arm is +100; the price-only arm is +161 and improves both mean and minimum. The
24 h arm is a static no-op: all 16 daily configurations reproduce the static
score exactly. The full rule does not dominate; the causal price signal gives
the price-only ablation a small, consistent edge on validation.

On the frozen test panel the rule is almost never active: the full DC-PCIS
moves the ladder on 21 of 2,304 scheduled recalibrations (0.91%; 0.08% of all
intervals; mean effective change 0.19 MWh), the dual-only arm on 15, and the
price-only arm on 19. The full rule is statistically indistinguishable from
static (+66 AUD, p = 0.95). The activation rate is the identified-set geometry,
not a tuning failure.

### 4.5 Dual audit

767 cases, 448 identified, 0 kinks. Mean relative error \(4.6\times10^{-13}\),
median \(1.1\times10^{-13}\), p95 \(1.9\times10^{-12}\), max
\(8.4\times10^{-12}\). Identified mean dual 52.8 AUD/MWh.

The identified set is small on the test panel. For the continuous shield the
reserve dual is positive in 17.8% of intervals, the row is power-limited in
81.7%, and the battery is above its floor in only 2.3% of positive-dual
intervals; the mean max dual is 4.8 AUD/MWh. The learned ensemble is positive in
13.1%, power-limited in 83.9%, and above-floor-positive in 11.1% of positive
intervals; the mean max dual is 7.0. The scalar reserve is positive in 33.6%
with a mean max dual of 63.0. A dual-calibrated rule has little room to act.

### 4.6 Selection bound

The standard uniform bound at \(n=3\), \(K=24\), \(B=20{,}000\) is **42,792
AUD** for a 1,567 AUD effect. The three-event shield block cannot certify the
effect. Paired differences with \(B_d=2{,}000\), \(K=2\) require about 15
events; \(B_d=6{,}000\) requires about 129. The bound is reported as a limit,
not a confirmation.

### 4.7 Frozen test: the protective shield replicates, the validation winner loses

The frozen panel has 22 controllers and 14 post-cutoff windows, with Nov 20-27
stress replacing the calm Nov 1-8 slice. All 308 runs had zero infeasible
intervals.

| Controller | Event mean | Event min | Stress total | Calm total |
|---|---:|---:|---:|---:|
| DC-PCIS full | 13,162 | 248 | 163,141 | 15,177 |
| DC-PCIS price-only | 13,151 | 234 | 162,854 | 15,215 |
| **Continuous 6/4/2/0** | **13,105** | 256 | **166,833** | 12,740 |
| LOO Feb+Oct (6/4/2/0) | 13,105 | 256 | 166,833 | 12,740 |
| DC static | 13,096 | 220 | 162,166 | 15,181 |
| Prior V24 curve (exposed) | 13,047 | 256 | 166,865 | 12,061 |
| DC dual-only | 12,910 | 220 | 159,530 | 15,210 |
| Best learned seed (44) | 12,213 | 855 | 141,411 | 22,260 |
| Tuned scalar | 11,673 | 256 | 154,965 | 6,144 |
| **Discrete 2/2/1/0** | **11,215** | 256 | 138,298 | 14,631 |
| LOO Feb+Apr / Apr+Oct (2/2/1/0) | 11,215 | 256 | 138,298 | 14,631 |
| Learned ensemble (2/2/1/0) | 11,133 | 344 | 130,461 | 18,401 |
| Relative quantile | 10,663 | 256 | 130,278 | 14,920 |
| No shield | 8,233 | 256 | 95,672 | 15,512 |

The continuous protective ladder earns **+1,432 AUD per event** over the tuned
scalar (78.6% of events; exact sign-flip p = 0.008; event bootstrap CI
[559, 2,337]; day-cluster CI [51, 426]; 22-controller Holm p = 0.156). The
discrete mild ladder — the winner of the three-event validation score — **loses
457 AUD per event**. The two mild LOO ladders lose the same; the protective
Feb+Oct LOO ladder wins. The validation score selected the wrong ladder for the
test.

The learned ensemble earns 1,972 AUD less than the hand continuous ladder
(CI [-6,505, 1,434]); all five per-seed critics choose the mild ladder. Their
seed mean is 11,599 ± 433 AUD, stress total 134,467 ± 5,709, calm total
20,591 ± 1,501; the best seed (44, 12,213) is still 892 AUD below the hand
continuous. The data-coverage and objective factorial (below) test whether any
learning arm closes the gap.

The full DC-PCIS is statistically indistinguishable from the static shield
(+66 AUD, p = 0.95, CI [-52, 268]); the price-only arm is +11 AUD versus full
(p = 0.99). The static shield, not the dual feedback, carries the +1,423 AUD
static-vs-scalar gain. The exposed prior V24 curve earns +1,374 (Holm p = 0.010);
it remains the only Holm-significant controller and is not a clean comparator.

**The ranking is a tail-insurance result.** Two events drive it. In January
2026 the tuned scalar earns 45,909 AUD; the continuous protective ladder earns
44,046 (-1,863), but the mild discrete earns 25,181 (-20,728) and the learned
ensemble 25,272 (-20,637). In October 2026 stress the scalar earns 59,949;
continuous earns 64,358 (+4,409), while the mild discrete earns 52,567 (-7,382)
and the learned ensemble 42,091 (-17,858). The protective shield gives up some
calm/moderate revenue to avoid these inventory-depletion tails. The three-event
validation block saw February and October but not a January-like event; April
rewarded ordinary release, so the mean-plus-min score selected the mild ladder
that the test tail punishes. **Severe validation is necessary but not
sufficient: the type of scarcity in the validation block must match the tail
risk.**

### 4.8 LOO shield sensitivity: the protective pair wins out of period

The leave-one-event-out ladders are evaluated on the frozen test panel:

| Selected on | Ladder | Test event mean | vs tuned scalar |
|---|---|---:|---:|
| Feb + Apr | 2/2/1/0 | 11,215 | -457 |
| Feb + Oct | 6/4/2/0 | 13,105 | **+1,432** |
| Apr + Oct | 2/2/1/0 | 11,215 | -457 |
| Full three-event score | 2/2/1/0 (discrete) | 11,215 | -457 |
| Full three-event continuous | 6/4/2/0 | 13,105 | +1,432 |

Two of three leave-one-out pairs select mild and lose; the one protective pair
(Feb+Oct) wins and matches the continuous ladder. The three-event validation
score selected mild because April's opportunity cost dominates the mean term.
The test says the protective ladder was the right choice. This is a
**validation-rule failure**, not a shield failure: the score, not the protection
level, is what needs more events.

### 4.9 Objective and data factorial: every learned arm chooses mild

The factorial ranks the same predeclared candidate pool on the three shield
events with six ten-critic ensembles. Every arm selects the same mild 2/2/1/0
ladder.

| Arm | Selected ladder | Validation score | Test mean |
|---|---|---:|---:|
| Jan-only mean | 2/2/1/0 | 25,737 | 11,482 |
| Expanded mean (44k, 13 severe) | 2/2/1/0 | 25,668 | 11,133 |
| Pinball (τ=0.05) | 2/2/1/0 | 25,737 | 11,482 |
| Tail-weighted (spike weight 5) | 2/2/1/0 | 25,736 | 11,485 |
| Pinball + tail | 2/2/1/0 | 25,737 | 11,482 |
| Synthetic-augmented | 2/2/1/0 | 26,007 | 11,838 |
| **Hand continuous** | **6/4/2/0** | 26,755 | **13,105** |

The result is a complete causal falsification of the two obvious explanations.
Expanding the real critic-training set to 44,064 intervals and 13 severe
episodes does **not** move the selected ladder and is slightly worse on the
test than the Jan-only arm (11,133 vs 11,482). Changing the level loss to a
pinball/quantile target or tail-weighting the decision loss leaves the selected
ladder and the test mean essentially unchanged. Synthetic scarcity augmentation
is the best learned arm (11,838) but still 1,267 AUD below the hand shield. The
under-protection is a property of the **value-function/optimizer coupling**, not
of data coverage or the risk objective.

## 5. Limits

- The test panel is reused; no post-2026-11-07 data. The +1,432 AUD result is a
  chronological holdout, not a blind prospective confirmation.
- The band-zero condition is local to a fixed dual and active set; it is not a
  global dynamic regret theorem. The monotonicity of the critic-sensitive set
  with R is a tested prediction, not a theorem.
- The three-event shield block is too small for a non-vacuous selection bound
  (42,792 AUD for a 1,567 AUD effect). The test-selected mild ladder loses; the
  validation rule, not the shield, is the binding statistical problem.
- The critic is one architecture; the substitution cap is structural, but the
  measured curve is one battery, one region, 14 windows.
- The relative quantile baseline is active in V26 (selected q95/9 MWh/ratio 1.1)
  and loses 1,010 AUD to the scalar on the test panel; it is a genuine
  comparator, not an inactive one.

## 6. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v26_build_training_panel.py
PYTHONPATH=src:scripts python scripts/v26_train_expanded.py --seeds 42 43 44 45 46 47 48 49 50 51 --epochs 30 --workers 5
PYTHONPATH=src:scripts python scripts/v26_tune.py --workers 4
PYTHONPATH=src:scripts python scripts/v26_loo.py --workers 4
PYTHONPATH=src:scripts python scripts/v26_selection_bound.py
PYTHONPATH=src:scripts python scripts/v26_dual_checks.py
PYTHONPATH=src:scripts python scripts/v26_dc_tune.py --workers 4
PYTHONPATH=src:scripts python scripts/v26_test.py --workers 4
PYTHONPATH=src:scripts python scripts/v26_information_sweep.py --events shield --workers 4
PYTHONPATH=src:scripts python scripts/v26_bid_invariance.py
PYTHONPATH=src:scripts python scripts/v26_factorial.py --workers 6
PYTHONPATH=src:scripts python scripts/v26_analysis.py
PYTHONPATH=src:scripts python scripts/v26_manifest.py
PYTHONPATH=src:scripts python -m pytest -q tests/test_v26_causality.py
```
