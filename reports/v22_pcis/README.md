# V22: price-contingent inventory shielding (PCIS)

**Question.** Can a ladder of price-conditioned inventory floors improve the
revenue–risk frontier relative to a single scalar reserve, without retraining
the critic?

**Answer (exploratory).** Yes, for the four-threshold grid-aligned ladder on
these five windows. The improvement is a frontier shift, not universal
dominance: it buys stress and mean revenue with some calm/worst-window cost.

## 1. Formulation

For thresholds

\[
0<\tau_1<\cdots<\tau_K
\]

and nonincreasing protected inventories

\[
R_1\ge\cdots\ge R_K\ge0,
\]

the scenario LP imposes one deterministic row per threshold:

\[
\frac{\Delta t}{\eta_d}
\sum_{b: p_b<\tau_k}q_{d,b}
\le
\max(0,E_t-R_k).
\]

The proof and scope are in `docs/v22_pcis_guarantee.md`. The rows are linear and
are added to the existing six-band scenario LP. No critic is retrained.

Three ladders were specified before evaluation:

- **audit**: (500, 8), (5000, 4), (15000, 1) MWh
- **grid3**: (350, 10), (1500, 6), (5000, 3) MWh
- **grid4**: (350, 12), (1500, 8), (5000, 4), (15000, 1) MWh

## 2. Results

All 90 new runs have zero infeasible intervals. Scalar rows are the V21
R=0/2/4/6/8 sweep for the same controllers.

| Controller | Configuration | Stress total | Calm total | Five-window mean | Worst window |
|---|---|---:|---:|---:|---:|
| Fixed threshold | scalar R=8 | 183,711 | 26,804 | 42,103 | 646 |
| Hand value + LP | scalar R=8 | 165,240 | 35,053 | 40,058 | 1,218 |
| Learned critic + LP | scalar R=8 | 167,246 | 35,309 | 40,511 | 1,340 |
| Fixed threshold | tuned R=6 | 130,626 | 38,631 | 33,852 | 1,940 |
| Hand value + LP | tuned R=6 | 154,011 | 37,619 | 38,326 | 1,558 |
| Learned critic + LP | pcis_grid4 | 187,284 | 31,982 | 43,853 | 621 |
| Hand value + LP | pcis_grid4 | 186,737 | 32,020 | 43,751 | 633 |
| Learned critic + LP | pcis_audit | 174,561 | 36,184 | 42,149 | 1,340 |
| Hand value + LP | pcis_audit | 172,677 | 35,928 | 41,721 | 1,218 |
| Learned critic + LP | pcis_grid3 | 160,094 | 34,531 | 38,925 | 881 |
| Hand value + LP | pcis_grid3 | 158,582 | 34,365 | 38,589 | 858 |

![Frontier](fig_v22_pcis_frontier.png)

### The useful comparison

The four-threshold **PCIS-grid4** learned controller:

- stress: **187,284 AUD** vs 167,246 for scalar learned R=8
- calm: **31,982 AUD** vs 35,309 for scalar learned R=8
- five-window mean: **43,853 AUD** vs 40,511
- worst window: 621 AUD vs 1,340

The hand-designed grid4 is within 0.3% of the learned version
(186,737 stress / 43,751 mean vs 187,284 / 43,853), so **the shield does not
require the neural critic**. This is consistent with the tuned-hand result
below.

It also beats the fixed-threshold R=8 stress-specialized rule on stress,
calm and mean, while being slightly worse on the worst window:

| | PCIS-grid4 learned | Fixed threshold R=8 |
|---|---:|---:|
| Stress total | 187,284 | 183,711 |
| Calm total | 31,982 | 26,804 |
| Five-window mean | 43,853 | 42,103 |
| Worst window | 621 | 646 |

The **audit ladder** is the more balanced point: it gives up stress relative
to grid4, but keeps a better worst window and more calm revenue. The **grid3**
ladder is dominated on the five-window mean.

## 3. Interpretation

The ladder is not simply “more reserve.” It changes *which price region can
consume which part of the inventory*. The grid-aligned ladder protects 12 MWh
below 350 AUD/MWh, 8 MWh below 1,500, 4 MWh below 5,000, and 1 MWh below
15,000. That preserves most of the calm-period inventory while releasing more
energy into the mid-price and spike bands.

The result is consistent with the V21 reserve-substitution finding: explicit
protection and learned valuation overlap, but a richer protection structure
can move the frontier. It does not establish a universal improvement or a
profitable trading strategy.

### Tuned hand-designed value

The non-neural hand value was tuned on the same March/August/November 2025
periods. The best cuts use base value 80 and scarcity value 40. At R=6 this
tuned hand value earns 154,011 stress,
37,619 calm and
38,326 mean, with a worst window of
1,558. It beats the learned critic at R=6 on
stress and mean, while losing a small amount of calm and worst-window value.
**The learned-critic advantage over the default hand value is therefore not
robust to tuning the non-neural baseline.** V21's +3,695 stress / +758 mean
premium is relative to the default 35/85 cuts, not to the best hand value found
on non-evaluation periods.

### Tuned fixed-threshold baseline

The fixed-threshold rule was tuned on March 2026, August 2026 and November
2025, which are outside the five evaluation windows. The best tuning
configuration was charge 20, ordinary 100 and spike 1500 AUD/MWh; the spike
price had no effect because the ordinary band was already priced below every
clearing price. On the five evaluation windows this tuned rule earns
130,626 stress,
38,631 calm and
33,852 mean,
with a worst window of
1,940. It is
calm-oriented and does **not** challenge the PCIS-grid4 frontier; the
untuned fixed R=8 rule remains the stronger stress-specialized baseline. This
confirms that the fixed-threshold result is sensitive to the tuning objective,
which is why both the untuned stress-specialized rule and the tuned calm-oriented
rule are reported.

## 4. Limits

- Ladders were specified ex ante but evaluated on the same five selected
  windows; this is an exploratory frontier comparison, not an independent
  held-out tuning result.
- The fixed-threshold baseline and the hand-designed value are tuned on separate
  March/August/November 2025 periods. The tuned hand value at R=6 is
  stress/mean-competitive with the learned critic, so the learning premium is
  not established as robust. The tuned fixed rule is calm-oriented and does not
  challenge PCIS-grid4.
- The scalar frontier is the V21 R=0/2/4/6/8 sweep; the PCIS ladders use the
  same learned and hand-designed value functions.
- The guarantee is conditional on inventory and the realized price region; it
  does not guarantee spike participation or revenue.
- The literature boundary is in `docs/v22_literature.md`. Layered bids and
  risk-aware reserves already exist; the distinctive claim here is the
  certified multi-threshold shield plus the empirical frontier comparison.

## 5. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v22_pcis_study.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v22_pcis.py
```
