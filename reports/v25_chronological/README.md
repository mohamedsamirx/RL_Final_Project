# V25: strict chronological validation and full-LP reserve duals

**Question.** Does a price-contingent inventory shield still improve the
revenue–risk frontier when every controller parameter is selected before a
fixed cutoff and the shield is frozen for later market periods? And what do the
actual scenario-LP reserve duals say about the one-step substitution formula?

**Status.** V25 is a **reused-period chronological evaluation**. All tuning
uses pre-cutoff data, and no test window enters parameter selection. The test
windows themselves have appeared in earlier project phases, so this is not a
project-level blind holdout. The exposure ledger is
`reports/v25_chronological/v25_exposure_ledger.csv`.

## 1. Protocol

| Role | Windows | Use |
|---|---|---|
| Train | Jan, Feb, Apr 2025 | hand value, scalar reserve, quantile rule, fixed rule; ladder candidate ranking; fresh critic training |
| Baseline validation | Jun, Jul 2025 | select hand value, scalar reserve, quantile rule, fixed rule |
| Shield validation | Sep, Oct 2025 | select the discrete ladder, continuous-parameter ladder and learned-critic ladder |
| Test | every window starting on/after 2025-11-01 | frozen evaluation |

The cutoff is 2025-11-01. The two validation blocks are disjoint. A fresh
concave critic was trained on real Jan/Feb/Apr 2025 data only, with no synthetic
stress days and no post-cutoff rows. The older V19 checkpoint appears only as
an exposed prior baseline.

The test panel is deliberately broader than V24's eight windows: 14 windows,
96 days, 4 predeclared stress windows (Dec 2025 stress, Jan 2026, Feb 2026,
Oct 2026 stress), 6 calm windows and 4 mixed/volatile windows. The daily
metrics weight each day equally; the event metrics weight each window equally;
the interval metrics are unweighted across five-minute intervals. The report
shows all three rather than hiding the weighting choice.

### Exposure ledger

The test panel is not project-level blind. Every window has a prior use in
V18–V24 or in the expanded-data studies. The ledger records the specific prior
use for all 21 event windows. The V25 claim is therefore narrower and
defensible:

> No V25 parameter was selected with test-window data. The test periods are
> chronologically later than every V25 tuning period, but they were not unseen
> by the research programme.

## 2. Controllers

| Controller | Learning component | Control component | Status |
|---|---|---|---|
| Tuned scalar reserve | hand-fitted concave value | six-band scenario LP + one reserve row | strong simple baseline |
| Tuned discrete ladder | hand-fitted concave value | scenario LP + four discrete reserve rows | tests whether continuous reserve levels add value |
| Continuous-parameter ladder | hand-fitted concave value | scenario LP + four continuous reserve rows | V25 proposed control method |
| Quantile-triggered shield | causal trailing-price quantile | scenario LP + time-varying scalar reserve | quantile-style baseline |
| Learned critic + shield | fresh pre-cutoff concave critic | scenario LP + four reserve rows | explicit RL + control |
| No shield (mean–CVaR) | hand-fitted concave value | scenario LP, no reserve rows | tests whether the optimizer already withholds |
| No shield (risk 0.20) | hand-fitted concave value | scenario LP, higher CVaR weight, no reserve rows | risk-aware sensitivity |
| Learned critic, no shield | fresh pre-cutoff critic | scenario LP, no reserve rows | isolates the critic |
| Fixed-threshold rule | none | fixed price thresholds + six MWh carve-out | control-only baseline |
| Prior grid4 / audit / V24 curve | hand-fitted value | prior ladders | exposed prior baselines |
| Prior critic + prior curve | V19 critic | V24 selected curve | exposed prior RL + control |

Every proposed method contains both a learning/fitted-value layer and a
constrained control layer. The fixed-threshold rule is a control-only baseline,
not a pure neural policy.

## 3. Tuning

- Hand value: base/scarcity grid on the baseline development set.
- Scalar reserve: 0–20 MWh grid on the baseline development set.
- Discrete ladder: 24 monotone four-threshold candidates, ranked on train and
  selected on the two shield-validation windows; no prior selected curve is a
  candidate.
- Continuous-parameter ladder: 24 monotone softmax candidates, same budget and
  selection rule.
- Quantile shield: causal trailing 24 h quantile, high/low reserve, tuned on the
  baseline development set.
- Fixed rule: charge/ordinary/spike price grid, tuned on the baseline
  development set.
- Learned shield: top hand candidates re-ranked with the fresh critic on train
  and selected on the shield-validation windows.

The selected parameters are:

| Parameter | Selected value |
|---|---|
| Hand value | base 110, scarcity 85 (boundary check to base 170 did not improve) |
| Scalar reserve | **16 MWh** |
| Discrete four-threshold ladder | 2 / 2 / 1 / 0 MWh |
| Continuous-parameter ladder | 2.73 / 2.61 / 2.22 / 0.51 MWh |
| Quantile-triggered shield | trailing q95 ≥ 1,000 → 9 MWh; otherwise 3 MWh |
| Fixed-threshold rule | charge 50, ordinary 500, spike 1,500 AUD/MWh, 6 MWh carve-out |
| Fresh-critic shield | 2 / 2 / 1 / 0 MWh |

The hand-value grid was extended to base 140 and 170; 110/85 remains the best
score, so the selection is not a grid-boundary artifact
(`v25_hand_value_boundary.csv`). The tuned scalar is deliberately aggressive
because the baseline validation block contains the June 2025 stress event. The shield-validation block
(Sep/Oct 2025) selects a much milder ladder. That difference is itself a
result: the two pre-cutoff validation roles emphasize different parts of the
frontier. The test panel decides which trade-off is better out of period. The
fresh critic selects the same 2/2/1/0 MWh ladder as the discrete shield, but
its shield-validation revenue is higher (12,762 vs 11,070 AUD), so the critic
changes the bid value without changing the protection level.

![Scalar-reserve tuning](figures/fig_v25_scalar_tuning.png)

The mean tuning revenue peaks at R = 16 MWh, while the worst-window revenue
peaks at R = 6 MWh. The selection score (mean + 0.25 × minimum) therefore
chooses the aggressive scalar, but the figure already shows why a single
scalar cannot represent both the mean and the worst-window objective.

The selected parameters are written to `v25_tuning.json`.

## 4. Test results

The test panel contains 14 windows and 96 days. Results are reported per event,
per day and per interval. The headline is not an equal-weighted mean of eight
selected windows. Tables are in `v25_tables.md`; figures are in `figures/`.

### Main event-level result

| Controller | Stress total | Calm total | Event mean | Event min | Day mean | Day p10 | Infeasible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned scalar R=16 | 143,999 | 6,191 | 11,087 | 256 | 1,524 | −200 | 0 |
| V25 continuous ladder | 124,564 | 13,356 | 10,823 | 256 | 1,506 | −211 | 0 |
| V25 discrete ladder | 122,599 | 13,356 | 10,694 | 256 | 1,487 | −211 | 0 |
| Quantile-triggered shield | 139,448 | 13,334 | 11,879 | 256 | 1,660 | −211 | 0 |
| Fixed-threshold rule | **150,000** | 2,839 | 11,090 | 253 | 1,515 | −226 | 0 |
| Fresh critic + shield | 109,739 | 19,714 | 10,627 | 191 | **1,613** | −109 | 0 |
| No shield (mean–CVaR) | 80,254 | 13,356 | 7,697 | 256 | 1,050 | −211 | 0 |
| No shield (risk 0.20) | 86,733 | 13,097 | 8,129 | 256 | 1,111 | −211 | 0 |
| Prior V24 curve (exposed) | 151,998 | 12,014 | **12,569** | 256 | 1,757 | −200 | 0 |
| Prior critic + prior curve (exposed) | 149,589 | 12,021 | 12,400 | −307 | **1,830** | −118 | 0 |

Zero infeasibilities across all 182 controller-event runs (110,592 dual
intervals; 27,648 per shield controller).

![V25 frontier](figures/fig_v25_frontier.png)

### Paired comparisons against the tuned scalar

| Controller | Event mean Δ (95% CI) | Event win rate | Day mean Δ (95% CI) | Day win rate |
|---|---:|---:|---:|---:|
| V25 continuous ladder | −264 (−3,920, 2,333) | 71% | −18 (−579, 381) | 32% |
| V25 discrete ladder | −392 (−4,077, 2,400) | 71% | −37 (−662, 387) | 32% |
| Fresh critic + shield | −460 (−5,783, 3,832) | 64% | +89 (−742, 655) | 73% |
| Quantile-triggered shield | +793 (−1,391, 2,512) | 79% | +136 (−204, 392) | 31% |
| Fixed-threshold rule | +3 (−594, 683) | 29% | −9 (−105, 106) | 16% |
| Prior V24 curve (exposed) | +1,483 (850, 2,250) | 86% | +233 (140, 337) | 31% |
| Prior critic + prior curve (exposed) | +1,313 (377, 2,382) | 79% | +306 (211, 403) | 64% |

Intervals are not treated as independent observations. The event and day
bootstrap intervals resample windows and days, respectively.

![V25 daily distribution](figures/fig_v25_daily.png)

### What the test actually shows

The clean V25 continuous and discrete ladders do **not** beat the tuned scalar
on event mean. Their point estimates are slightly negative and the 95%
intervals include zero. They are much better on the calm-event total (13,356 vs
6,191 AUD) and much worse in the two severe stress windows. The event-mean loss is
concentrated in January and October 2026:

| Event | Scalar R=16 | V25 continuous | Prior V24 curve |
|---|---:|---:|---:|
| Jan 2026 stress | 45,909 | 25,972 | 47,254 |
| Oct 2026 stress | 59,949 | 54,048 | 62,493 |
| Dec 2025 stress | 23,975 | 28,627 | 26,954 |
| Feb 2026 stress | 14,166 | 15,916 | 15,296 |
| Dec 2025 calm | 2,134 | 4,171 | 4,070 |
| Nov 2025 mixed | 2,710 | 9,755 | 8,112 |

![V25 event heatmap](figures/fig_v25_event_heatmap.png)

The positive event-mean gains are confined to **exposed prior baselines**:
the prior V24 curve (+1,483 AUD), the prior audit ladder (+1,351), the prior
grid4 ladder (+1,048) and the prior critic + prior curve (+1,313). No
V25-clean controller has an event-mean interval that excludes zero. The prior
V24 curve is the strongest of these, but V24 selected it on a validation set
that included January 2026, one of the V25 test stress windows. Its strong January 2026 result is therefore not a
forward-time out-of-sample result. The clean V25 selection, which never sees
January 2026, chooses a mild ladder and fails on that event. This is the
central V25 finding: **the V24 advantage does not reproduce under a strictly
chronological shield-selection protocol; the prior curve's apparent advantage
is consistent with validation leakage into a test stress event.**

The quantile and fixed-threshold baselines are competitive but not dominant.
The fixed rule is a stress specialist (150,000 stress, 2,839 calm). The
quantile rule is a balanced compromise (139,448 stress, 13,334 calm) with a
positive point estimate but a confidence interval that includes zero. The
risk-aware no-shield LP improves over the mean–CVaR no-shield baseline but
remains far below any shield on stress: risk-aware optimization alone does not
learn enough withholding.

The fresh critic + shield is a calm-improving trade-off, not a mean
improvement. It wins 73% of days but loses on the severe stress events
(109,739 stress versus 124,564 for the hand continuous ladder). The prior
critic + prior curve has the highest day mean (1,830) and a negative worst
event (−307), again with the V24 validation exposure.

### Latest window

November 2026 is the latest window, not an untouched holdout. It is calm (no
intervals above 5,000 AUD/MWh), and the calm/stress trade-off is visible:

| Controller | November 2026 total (AUD) |
|---|---:|
| Fresh critic + shield | **2,435** |
| V25 continuous / discrete ladder | 934 |
| Quantile shield | 934 |
| Prior V24 curve | 890 |
| Tuned scalar R=16 | 483 |
| Fixed-threshold rule | 469 |

The fresh critic and the mild ladders outperform the aggressive scalar in the
latest calm window, which is consistent with the broader calm-period advantage.
It is not evidence of stress robustness.

## 5. Full-LP reserve duals

The V24 theory used one-step illustrative shadow prices. V25 extracts the
actual reserve-row duals:

\[
\pi_k=-\texttt{ineqlin.marginals}[k]\ge0
\]

in AUD/MWh of stored energy. The normalized discharge multiplier is
\(\mu_k=(\Delta t/\eta_d)\pi_k\) in AUD/MW.

The single-scenario exact reduction is
\(\pi=(A-\lambda)_+\). The power-limited corollary is

\[
\pi_R=(A-\lambda(R))_+\,\mathbf 1\!
\left[\frac{(E-R)\eta_d}{\Delta t}<\bar q_d\right].
\]

For the experimental battery, \(\bar q_d=5\) MW, \(\Delta t=1/12\) h and
\(\eta_d=0.94868\), so the one-interval dischargeable energy is about
0.439 MWh. A 6 MWh reserve only binds when stored energy is within roughly
0.44 MWh of the floor.

### The timeline: a band-conditional guarantee, not a physical floor

![Dual timeline](figures/fig_v25_dual_timeline.png)

The Jan 2026 timeline shows the continuous shield's max-dual floor at about
2.7 MWh while the battery falls to about 0.5 MWh during the spike. This is not
a solver failure. The 350 AUD/MWh row protects only the bands priced below 350;
the 15,000 AUD/MWh band can still clear and consume the reserve. The V22
guarantee is conditional on the realized price being below the relevant
threshold, and above the highest threshold no additional total floor is
guaranteed. The ladder is a nested **band-conditional** guarantee, not a
physical state floor. The mild V25 ladders can therefore enter a >15,000
AUD/MWh spike with less energy than the aggressive scalar or the prior V24
curve, because their lower-band reserves are smaller. This is a structural
explanation for the Jan/Oct 2026 stress gap, not just a tuning artifact.

### Dual results

| Controller | Positive dual | Tight | Power-limited | Above floor | Mean dual | p90 dual | Max dual | Mean reserve derivative |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned scalar R=16 | 34.3% | 34.3% | 65.7% | 1.5% | 63.9 | 166.0 | 883.3 | 0.70 |
| V25 continuous ladder | 12.6% | 12.6% | 87.4% | 8.1% | 12.8 | 5.3 | 1,040.6 | 0.89 |
| V25 discrete ladder | 4.5% | 7.4% | 92.6% | 0.4% | 3.3 | 0.0 | 539.8 | 0.05 |
| Fresh critic + shield | 17.3% | 20.3% | 79.7% | 3.2% | 8.1 | 38.9 | 808.3 | 0.25 |

The aggressive scalar is the most frequently marginal: its reserve row is
tight in 34% of intervals and its mean dual is 64 AUD/MWh. But the battery is
above its floor in only 1.5% of intervals, so the reserve derivative is zero
most of the time. The right-hand-side shadow price is positive while the
battery is already at or below the floor; increasing the floor further would
not change the value. This is the \(R\ge E\) caveat in action. The mild V25
ladders are power-limited in 87–93% of intervals and bind in only 4.5–12.6%;
their value is concentrated in a small number of near-floor intervals.

### Full-LP dual versus the one-step diagnostic

| Controller | Raw current-price one-step Pearson | Scenario-average one-step Pearson | Scenario-average MAE |
|---|---:|---:|---:|
| Tuned scalar R=16 | 0.108 | **0.933** | 6.7 |
| V25 continuous ladder | 0.094 | **0.811** | 17.8 |
| V25 discrete ladder | 0.099 | **0.658** | 7.7 |
| Fresh critic + shield | 0.090 | **0.701** | 24.4 |

The current-price one-step formula is a poor proxy for the full-LP dual: its
correlation is about 0.09–0.11. The scenario-average one-step diagnostic, which
evaluates the gap across the trailing scenario set at the max-dual floor,
correlates 0.66–0.93 with the actual dual. This is the empirical case for the
multi-scenario extension: the dual is driven by the scenario distribution, not
by the current price alone.

### Finite-difference validation

The full-LP finite-difference check sampled 12 scalar-reserve intervals (12
binding, 12 slack attempted; only 12 above-floor intervals were available). The
mean relative error between the HiGHS dual and the finite difference of LP
profit is \(8.3\times10^{-12}\); the maximum is \(2.0\times10^{-11}\); the
correlation is 1.0. The sign convention
\(\pi_k=-\texttt{ineqlin.marginals}[k]\) is therefore validated on the actual
optimizer.

### Forward-looking diagnostic

The reserve dual has a modest ability to rank future six-hour spike
probability: AUC 0.56–0.59, versus 0.59 for the current price. It is a local
sensitivity, not a strong forward predictor. The dual should be used to
diagnose the current constraint, not as a standalone spike forecast. This is
why V25 leaves the dual-calibrated controller as future work.

## 6. What this says

- The V24 claim that the continuous shield dominates the tuned scalar **does
  not survive** the strictly chronological V25 protocol. The clean V25
  continuous and discrete ladders are slightly worse than the scalar on event
  mean, with confidence intervals that include zero. They trade severe-stress
  revenue for calm-period revenue.
- The prior V24 curve remains the best event-mean controller, but it is an
  exposed baseline. V24 selected that curve on a validation set that included
  January 2026, a V25 test stress window. The clean V25 selection never sees
  January 2026 and fails on it. The V24 advantage is therefore consistent with
  validation leakage, not a demonstrated forward-time improvement.
- The fixed-threshold rule and the quantile-triggered shield are competitive
  baselines. The fixed rule is a stress specialist; the quantile rule is a
  balanced compromise. Neither dominates the scalar with statistical
  confidence on event mean.
- Risk-aware optimization without a shield improves over mean–CVaR without a
  shield, but remains far below every shield on stress. The optimizer alone
  does not learn enough withholding.
- The fresh critic does not robustly improve the shield. It improves calm and
  day-level performance but loses on severe stress. The prior critic + prior
  curve has a high day mean but a negative worst event and the same V24
  exposure.
- The January/October stress gap is structural, not only a tuning artifact. The
  ladder is a nested band-conditional guarantee: a band above its threshold can
  still clear and consume the reserve, and above the highest threshold no total
  floor is guaranteed. The mild ladders enter >15,000 AUD/MWh spikes with less
  energy than the aggressive scalar or the prior V24 curve.
- The full-LP dual study explains the mechanism: the mild ladders are
  power-limited in most intervals and bind in only a few near-floor intervals.
  The aggressive scalar binds more often, but is above its floor in only 1.5%
  of intervals, so its right-hand-side dual is often not a reserve derivative.
  The current-price one-step formula is a poor proxy for the full-LP dual; the
  scenario-average diagnostic is much better.

**Bottom line.** The shield is a real stress hedge, but the V25 evidence does
not support a universal dominance claim for the continuous-parameter ladder.
The V24 result was retrospective; the strict protocol exposes the
stress/calm trade-off and the validation-leakage risk. The correct conclusion is
a frontier statement, not a single winner: the aggressive scalar and prior V24
curve sit on the stress side; the fixed-threshold rule is the most extreme
stress specialist; the mild ladders and fresh critic sit on the calm side; the
quantile rule is intermediate.

## 7. What changed from V24

- V24 trained on August 2026 and tested on earlier 2025 windows. V25 tunes only
  before 2025-11-01 and tests only after it.
- V24 reused the V19 critic, which had been selected using post-cutoff stress
  events. V25 trains a fresh pre-cutoff critic and labels the V19 checkpoint as
  an exposed prior baseline.
- V24 selected the hand value on March/August/November 2025. V25 selects it on
  January/February/April plus June/July 2025.
- V24 used a single validation set for several selection stages. V25 separates
  baseline tuning (Jun/Jul) from shield selection (Sep/Oct).
- V24 reported event-equal means. V25 reports event, day and interval levels,
  paired day/event bootstrap intervals, and an exposure ledger.
- V24's one-step shadow prices were illustrative. V25 extracts and validates
  the full-LP reserve duals.

## 8. Limits

- The test windows are reused, not project-level blind.
- The shield-validation block (Sep/Oct 2025) is moderate and does not contain a
  >15,000 AUD/MWh spike. This biases the selected ladder toward the calm side;
  the test exposes that bias. A future protocol should select the shield on a
  validation block that contains at least one severe scarcity event.
- The fresh critic uses one seed; critic-seed uncertainty is not estimated.
- The test panel is 14 windows and 96 days; it is broader than V24 but still
  small relative to the NEM's regional and seasonal diversity.
- The simulator is a price-taking BDU proxy, not NEMDE or a market-compliance
  claim.
- The dual study is local. A positive dual is not by itself evidence that the
  learned critic underestimates future scarcity.
- A dual-calibrated learned shield is left as future work.

## 9. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v25_train_critic.py --seed 42 --epochs 30
PYTHONPATH=src:scripts python scripts/v25_tune.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_extend_scalar.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_test.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_dual_study.py
PYTHONPATH=src:scripts python scripts/report_v25.py
PYTHONPATH=src:scripts python -m pytest -q tests/test_v25_duals.py tests/test_v25_artifacts.py
```

Full derivation: `docs/v25_full_lp_duals.md`.
