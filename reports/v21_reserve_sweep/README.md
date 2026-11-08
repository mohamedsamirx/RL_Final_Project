# V21 reserve-level sweep: does the learning premium survive away from R=6?

**Question.** Does the learned-critic premium over a hand-designed inventory
value survive when the reserve level changes, or is it an R=6 artifact?

**Design.** Same battery, six-band action space, dates, scenario LP and
physical execution as the V21 attribution. The sweep adds R=2, R=4 and R=8 to
the existing R=0 and R=6 rows. The hand-designed and fixed-threshold
controllers are deterministic; the learned critic is evaluated over five
seeds. All 105 new runs have zero infeasible intervals.

## 1. Controller outcomes

| Controller | R | Oct inc | Oct capture | June inc | June capture | Stress total | Calm total | Five-window mean | Worst window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed threshold | 0 | 66,110 | 100.0% | 48,895 | 12.0% | 115,005 | 27,071 | 28,415 | 646 |
| Hand value + LP | 0 | 19,292 | 23.2% | 6,435 | 0.0% | 25,727 | 44,571 | 14,060 | 2,517 |
| Learned critic + LP | 0 | 22,235 | 29.4% | 16,223 | 2.6% | 38,458 | 43,419 | 16,375 | 2,303 |
| Fixed threshold | 2 | 65,716 | 100.0% | 68,940 | 22.8% | 134,656 | 27,071 | 32,345 | 646 |
| Hand value + LP | 2 | 38,658 | 61.0% | 44,574 | 20.7% | 83,231 | 43,248 | 25,296 | 2,373 |
| Learned critic + LP | 2 | 44,776 | 69.8% | 49,569 | 21.3% | 94,345 | 42,664 | 27,402 | 2,231 |
| Fixed threshold | 4 | 65,279 | 100.0% | 89,076 | 33.6% | 154,355 | 27,071 | 36,285 | 646 |
| Hand value + LP | 4 | 53,953 | 88.5% | 68,040 | 33.6% | 121,992 | 40,626 | 32,524 | 2,036 |
| Learned critic + LP | 4 | 58,270 | 94.5% | 71,615 | 33.6% | 129,885 | 40,303 | 34,038 | 1,992 |
| Fixed threshold | 6 | 64,192 | 100.0% | 107,346 | 43.8% | 171,537 | 27,076 | 39,723 | 646 |
| Hand value + LP | 6 | 60,327 | 100.0% | 87,303 | 43.8% | 147,630 | 37,816 | 37,089 | 1,637 |
| Learned critic + LP | 6 | 60,946 | 100.0% | 90,379 | 43.8% | 151,325 | 37,911 | 37,847 | 1,701 |
| Fixed threshold | 8 | 62,029 | 100.0% | 121,682 | 53.5% | 183,711 | 26,804 | 42,103 | 646 |
| Hand value + LP | 8 | 59,911 | 100.0% | 105,328 | 53.5% | 165,240 | 35,053 | 40,058 | 1,218 |
| Learned critic + LP | 8 | 60,120 | 100.0% | 107,125 | 53.5% | 167,246 | 35,309 | 40,511 | 1,340 |

![Reserve sweep](fig_v21_reserve_sweep.png)

## 2. Paired learning premium

Learned-critic minus hand-designed value, paired by seed. Positive means the
learned critic is better. The 95% CI uses the five seed-level differences.

| R | Stress premium | 95% CI | seeds | Calm premium | 95% CI | seeds | Five-window mean premium | 95% CI | seeds |
|---:|---:|---|---:|---:|---|---:|---:|---|---:|
| 0 | 12,730 | [-11,310, 36,771] | 3/5 | -1,153 | [-2,575, 270] | 1/5 | 2,316 | [-2,328, 6,959] | 3/5 |
| 2 | 11,113 | [-2,186, 24,413] | 3/5 | -584 | [-1,740, 571] | 2/5 | 2,106 | [-495, 4,706] | 3/5 |
| 4 | 7,892 | [-287, 16,072] | 5/5 | -323 | [-1,061, 415] | 2/5 | 1,514 | [-26, 3,053] | 5/5 |
| 6 | 3,695 | [-414, 7,804] | 5/5 | 95 | [-234, 424] | 3/5 | 758 | [-21, 1,537] | 5/5 |
| 8 | 2,006 | [-239, 4,251] | 5/5 | 257 | [61, 453] | 5/5 | 453 | [10, 895] | 5/5 |

![Learning premium](fig_v21_learning_premium.png)

![Premium by window](fig_v21_premium_heatmap.png)

## 3. What the sweep says

**The learning premium declines as the reserve rises.** The stress premium
falls from **12,730 AUD at R=0** to
**2,006 AUD at R=8**, while the calm premium rises from
**-1,153 AUD** to **257 AUD** (5/5 seeds;
95% CI 61 to 453). This is consistent
with the reserve **substituting for learned inventory protection**: the
explicit floor captures most of the scarcity value, and the learned critic's
remaining advantage is in ordinary-period and aggregate balance.

The five-window mean premium is positive on 5/5 seeds at R=4, R=6 and R=8, but
the 95% CI includes zero at R=4 and R=6 and is positive at R=8
(10 to 895). The evidence
is a consistent sign pattern, not a large statistically precise effect.

The heatmap shows why an aggregate number is not enough: the premium is
positive in October and June and negative in December at every reserve level.
July and November turn positive only at higher reserves. The learned value is
a regime-dependent improvement, not a uniform gain.

**The fixed threshold remains the stress-specialized rule.** It has the
highest stress total at every reserve, reaching 183,711 AUD
at R=8, and the highest five-window mean (42,103 AUD).
But its calm total is 26,804 AUD and its worst window is
646 AUD, versus 35,309 calm and
1,340 worst for the learned critic at R=8. The learned
critic is the more balanced policy; the choice is a risk-return decision, not
a universal ranking.

At R=8, the hand-designed value earns 165,240 stress,
35,053 calm, 40,058 mean and
1,218 worst. The learned critic earns
167,246, 35,309,
40,511 and 1,340. The
remaining learning premium is small but positive.

## 4. Limits

- The five windows were selected for stress and calm context; they are not an
  annual sample.
- The hand-designed and fixed-threshold controllers are deterministic, so
  their comparison with the five learned seeds has no initialization variance.
- The fixed threshold is a deliberately simple rule, not a tuned baseline.
- The sweep adds no new market data and does not estimate an optimal long-run
  reserve.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v21_reserve_sweep.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v21_reserve_sweep.py
```
