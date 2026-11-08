# V24: continuous PCIS and independent stress events

**Question.** Can a continuous, monotone inventory curve be learned on older
real stress events and generalize to new, held-out real stress events better
than a scalar reserve or a discrete PCIS ladder?

The theory behind the learning/protection interaction is in
`docs/v24_substitution_theorem.md` and the [theory page](../../website/theory.html).

**Answer (exploratory).** The continuous curve is a balanced frontier point.
It dominates scalar R=8 on all four aggregate metrics (stress, calm, mean,
worst), but does not dominate the more aggressive grid4 shield on stress and
mean. It is best on the two new held-out stress events among the hand-value
controllers.

## 1. Events

| Event | Role | Dates | Intervals >= 5,000 AUD/MWh | Max price |
|---|---|---|---:|---:|
| jan_2025 | train | 2025-01-15 to 2025-01-22 | 8 | 17,500 |
| feb_2025 | train | 2025-02-01 to 2025-02-08 | 5 | 17,500 |
| aug_2026 | train | 2026-07-25 to 2026-08-01 | 0 | 532 |
| jan_2026 | validation | 2026-01-05 to 2026-01-11 | 10 | 11,938 |
| oct_2025 | validation | 2025-10-05 to 2025-10-11 | 1 | 20,300 |
| mar_2026 | validation | 2026-03-01 to 2026-03-08 | 0 | 173 |
| oct_stress_2026 | test | 2026-10-08 to 2026-10-15 | 12 | 23,200 |
| jun_stress_2025 | test | 2025-06-10 to 2025-06-17 | 42 | 17,026 |
| dec_2025 | test | 2025-12-18 to 2025-12-25 | 9 | 14,001 |
| jul_2025 | test | 2025-07-21 to 2025-07-28 | 0 | 301 |
| fresh_nov_2026 | test | 2026-11-02 to 2026-11-07 | 0 | 207 |
| apr_2025 | test | 2025-04-05 to 2025-04-11 | 5 | 17,499 |
| feb_2026 | test | 2026-02-01 to 2026-02-07 | 9 | 20,300 |
| oct_2026 | test | 2026-10-22 to 2026-10-29 | 0 | 202 |

The training events are older real stress events. The validation events are
newer real stress events. **Apr 2025** and **Feb 2026** are held-out real stress
events used only for testing. The five V21 windows and Oct 2026 calm are also
test-only.

## 2. Protocol

- Thresholds: 350, 1,500, 5,000 and 15,000 AUD/MWh.
- Curve: (R_1, ..., R_4) = 20 * cumulative softmax(logits), so
  R_1 >= ... >= R_4 >= 0. This is a monotone continuous extension of V22.
- Training events: Jan 2025, Feb 2025, Aug 2026.
- Validation events: Jan 2026, Oct 2025, Mar 2026.
- Test events: the five V21 windows plus **Apr 2025** and **Feb 2026**
  (new held-out real stress events) and **Oct 2026 calm**.
- The curve is evaluated through the existing six-band scenario LP with the
  tuned hand value (base 80, scarcity 40). The learned critic is evaluated on
  the test set as a robustness check.
- Search: 20 candidates (V22/audit/scalar seeds plus random and local
  perturbations), parallel over training events, with score
  mean + 0.25 * minimum. Validation selects among the top three training
  candidates.

The learned curve is:

| Threshold | Protected MWh |
|---:|---:|
| 350 | 7.23 |
| 1,500 | 7.23 |
| 5,000 | 3.41 |
| 15,000 | 1.12 |

![Curves](fig_v24_curves.png)

## 3. Aggregate test results

All 64 test runs have zero infeasible intervals.

| Controller | Stress total | Calm total | Mean | Worst | Learned stress | Learned mean | Learned worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continuous curve | 241,853 | 10,009 | 31,483 | 401 | 237,335 | 30,860 | -59 |
| PCIS grid4 | 256,211 | 5,492 | 32,713 | 78 | 255,270 | 32,575 | 13 |
| PCIS audit | 246,434 | 9,305 | 31,967 | 312 | 242,446 | 31,401 | -119 |
| Scalar R=8 | 238,333 | 9,305 | 30,955 | 312 | 234,134 | 30,362 | -119 |

![Aggregate](fig_v24_aggregate.png)



### RL-CPCIS refinement

The hand-value search above is a control/ablation warm start. The
**RL-CPCIS** variant re-ranks the top hand-value curves using the learned
concave critic on the training events, validates on the newer events, and tests
on the independent set. Its selected curve is:

| Threshold | Protected MWh |
|---:|---:|
| 350 | 8.32 |
| 1,500 | 6.50 |
| 5,000 | 2.25 |
| 15,000 | 0.00 |

On the independent-event test set it earns
**228,846 stress / 8,411 calm /
29,657 mean / -147 worst**, with
0 infeasible intervals. This is **worse** than the hand
continuous curve (241,853 /
10,009 /
31,483 /
401) and slightly worse than scalar learned
R=8 on stress/mean. The learned critic selection overfits the validation
events and does not transfer to the independent test set. This is a negative
result for the RL layer, not a failure of the control layer. The explicit
RL + control method is:

| Layer | V24 implementation |
|---|---|
| RL | learned concave value critic (approximate DP) plus policy search over shield parameters |
| Control | six-band scenario LP, receding-horizon replanning, battery dynamics, power/connection limits and the conditional shield |

The fixed-threshold, hand-value and discrete-ladder rows are control/ablation
baselines, not claims that a pure neural policy is sufficient.


The continuous curve:

- stress: **241,853 AUD**, versus
  238,333 for scalar R=8;
- calm: **10,009**, versus
  9,305;
- mean: **31,483**, versus
  30,955;
- worst: **401**, versus
  312.

It is therefore a strict improvement over scalar R=8 on this test set, but a
**balanced** point rather than the stress-maximizing one. Grid4 has higher
stress and mean but much lower calm and worst-window revenue. The audit ladder
is close on stress/mean, with lower calm and worst than the continuous curve.

## 4. Per-event results

| Event | Type | Continuous | Grid4 | Audit | Scalar R=8 |
|---|---|---:|---:|---:|---:|
| Oct 2026 | stress | 60,410 | 62,731 | 60,245 | 60,245 |
| Jun 2025 | stress | 109,322 | 124,908 | 115,759 | 108,524 |
| Dec 2025 | stress | 27,537 | 26,535 | 27,049 | 26,182 |
| Apr 2025* | stress | 30,232 | 28,198 | 29,147 | 29,147 |
| Feb 2026* | stress | 14,352 | 13,839 | 14,235 | 14,235 |
| Jul 2025 | calm | 8,148 | 4,794 | 7,691 | 7,691 |
| Nov 2026 | calm | 1,460 | 621 | 1,302 | 1,302 |
| Oct 2026 calm | calm | 401 | 78 | 312 | 312 |

![Events](fig_v24_events.png)

New held-out stress events:

| Event | Continuous | Grid4 | Audit | Scalar R=8 |
|---|---:|---:|---:|---:|
| Apr 2025 | 30,232 | 28,198 | 29,147 | 29,147 |
| Feb 2026 | 14,352 | 13,839 | 14,235 | 14,235 |

## 5. RL + control taxonomy

Every **proposed** V24 method contains both a learning layer and a control layer:

| Method | RL / learning component | Control component |
|---|---|---|
| Hand value + LP | parametric fitted value (non-neural) | scenario LP + constraints |
| Learned critic + LP | concave critic trained by approximate DP | scenario LP + constraints |
| Continuous shield (hand) | policy search over shield parameters | scenario LP + shield |
| **RL-CPCIS** | learned critic + policy search | scenario LP + shield |

The fixed-threshold rule is a control-only baseline. It is not presented as an
RL method.

## 6. What this says

- A continuous monotone shield can be learned with a low-dimensional search and
  transfers to two new real stress events.
- The learned curve is not a stress-maximizing rule. It sacrifices some
  stress/mean relative to grid4 to preserve calm and worst-window revenue.
- The hand value is slightly better than the learned critic on the continuous
  curve, consistent with V22's tuned-hand result. The RL-CPCIS refinement
  (learned critic + policy search) is worse on the independent test set. The
  shield does not require the neural critic, and the learned value does not
  robustly improve the shield.
- The V23 decision is unchanged: do not train a larger per-state CRIC/Laya
  model. The useful action class is the structural shield, not a scalar
  reserve classifier.

## 7. Limits

**V25 qualification.** The V24 validation set included January 2026, and
January 2026 is also in the V24 test set. The continuous curve's strong
January 2026 result is therefore not a forward-time out-of-sample result. V25
re-tunes the entire pipeline strictly before 2025-11-01 and does not reproduce
the V24 dominance claim: the clean V25 ladders are slightly worse than the
tuned scalar on event mean and trade severe-stress revenue for calm-period
revenue. See `reports/v25_chronological/README.md`.

- The search is a stochastic policy-class search, not a differentiable
  end-to-end learner.
- The two new held-out stress events are real, but the five V21 windows were
  used in earlier development.
- The hand value was tuned on March/August/November 2025, outside these test
  events.
- The test set is still small; synthetic stress and more independent events
  remain necessary.
- The model is a price-taking proxy, not a NEMDE/market-compliance claim.

## 8. Literature boundary

The curve is a monotone, price-conditioned inventory shield. It is close in
spirit to layered bid curves and risk-aware SOC-reserve wrappers:
Yinjun-Wang & Udell (2026), Wu et al. (2026), Abudurexiti (2026), Tapia &
Dvorkin (2026), and Imannezhad et al. (2026/27). The contribution here is the
continuous monotone parameterization plus the independent-event evaluation,
not a claim that price-contingent reserve is new. See
`docs/v22_literature.md`.

## 9. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v24_continuous_pcis.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v24.py
```
