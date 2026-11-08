# V21: conditional reserve guarantee and learning-versus-optimization attribution

**Predecessors:** V20 at commit `3c9623c`; V19 at `dcfe897`.

## 1. Correctness corrections

### Conditional inventory guarantee

The reserve constraint is now deterministic over every possible ordinary-band
clearing outcome:

\[
\frac{\Delta t}{\eta_d}
\sum_{b:\,p_b<5000} q_{d,b}
\le
\max(0,E_t-R).
\]

**Theorem.** If \(E_t\ge R\), every clearing ordinary band is covered by this
constraint, no spike band clears, and charging is nonnegative, then
\(E_{t+1}\ge R\). If \(E_t<R\), ordinary discharge is zero and
\(E_{t+1}\ge E_t\).

The guarantee protects **inventory**, not spike revenue. It does not require
any high-price band quantity and does not create energy. The full proof and
scope are in `docs/v21_reserve_guarantee.md`.

### Joint hybrid oracle

The hybrid benchmark is now a true joint battery + solar + connection
perfect-foresight LP, not a battery-only schedule replayed through the hybrid
model. The joint optimum is at least as high as the replay schedule on both
stress windows and chooses no simultaneous charge/discharge.

### 6 MWh wording

The 6 MWh policy earns **151,325 AUD total** across October + June. Its
**uplift over R=0 is 112,867 AUD**, not 151,000. The same distinction is in
the V20 report and the manuscript.

## 2. Learning-versus-optimization attribution

Same battery, six-band action space, dates and 6 MWh reserve where applicable.

| Controller | Oct inc | Oct capture | June inc | June capture | Stress total | Calm total | Five-window mean | Worst window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed threshold, R=0 | 66,110.1 | 100.0% | 48,894.9 | 12.0% | 115,005.0 | 27,071.0 | 28,415.2 | 646.4 |
| Fixed threshold, R=6 | 64,191.6 | 100.0% | 107,345.6 | 43.8% | 171,537.1 | 27,075.6 | 39,722.5 | 646.4 |
| Hand value + LP, R=0 | 19,292.5 | 23.2% | 6,435.0 | 0.0% | 25,727.5 | 44,571.1 | 14,059.7 | 2,516.9 |
| Hand value + LP, R=6 | 60,326.7 | 100.0% | 87,303.0 | 43.8% | 147,629.6 | 37,816.3 | 37,089.2 | 1,636.5 |
| Learned critic, R=0 | 22,235.0 | 29.4% | 16,222.7 | 2.6% | 38,457.7 | 43,418.5 | 16,375.3 | 2,302.9 |
| Learned critic, R=6 | 60,945.9 | 100.0% | 90,378.8 | 43.8% | 151,324.8 | 37,911.3 | 37,847.2 | 1,700.6 |

![Attribution](fig_v21_attribution.png)

![Risk-return](fig_v21_risk_return.png)

### What the attribution says

- **The reserve is the dominant mechanism.** At the fixed threshold, R=6 adds
  56,532 AUD of stress total over R=0. At the hand-designed value, it adds
  121,902 AUD. At the learned critic, it adds 112,867 AUD.
- **The learned critic adds a modest amount over the default hand-designed
  value under the same reserve.** Learned R=6 minus default hand-value R=6 is
  +3,695 AUD stress, +95 AUD calm, +758 AUD five-window mean. V22 later shows
  this is not robust to tuning the hand value on non-evaluation periods.
- **Among the six R=0/R=6 controllers, the simple fixed threshold + R=6 has
  the highest stress total and five-window mean** (171,537 and 39,723 AUD),
  but the lowest calm revenue
  (27,076 AUD) and the worst worst-window value (646 AUD). It is a
  high-stress, low-calm policy.
- **The learned critic + R=6 is the more balanced policy** (151,325 stress,
  37,911 calm, 37,847 mean, 1,701 worst window). The hand-designed value is
  close (147,630 stress, 37,816 calm, 37,089 mean).
- On these stress-heavy selected windows, the **fixed threshold + reserve
  wins the mean**, but the learned critic preserves ordinary-period revenue
  and a better worst case. The choice is a risk-return decision, not a
  universal ranking.

Paired by seed, learned R=6 beats hand-value R=6 by 619.3 AUD in October (95% CI 52.1 to 1,186.4; 5/5 seeds) and 3,075.8 AUD in June (95% CI -495.0 to 6,646.6; 5/5 seeds), but loses 326.2 AUD in December (95% CI -519.9 to -132.6; 0/5 seeds). The learned value is a real but regime-dependent improvement, not a uniform gain.

**Tuned non-neural baseline.** V22 later tuned the hand value on March/August/November 2025, outside these five windows. The tuned hand value at R=6 earns 154,011 stress / 37,619 calm / 38,326 mean / 1,558 worst, versus 151,325 / 37,911 / 37,847 / 1,701 for the learned critic. The learned-critic premium over the default 35/85 hand cuts is therefore **not robust to tuning the non-neural baseline**; the V21 +3,695 stress / +758 mean comparison is relative to the default hand value. See `reports/v22_pcis/README.md`.

**Reserve-level robustness.** Repeating the hand-versus-learned comparison at R=2, R=4 and R=8 shows the stress premium falling monotonically from +12,730 AUD at R=0 to +2,006 AUD at R=8. The calm premium rises from -1,153 to +257 AUD (5/5 seeds; 95% CI 61 to 453). This is consistent with the reserve substituting for learned inventory protection. Full sweep: `reports/v21_reserve_sweep/README.md`.

## 3. Fair adaptive selector

V20's MLP used 36-step differentiable-QP labels; V21's fairer selector uses
one-step labels from the same scenario LP and physical execution as evaluation.

| Selector | Validation accuracy | Label distribution | October capture | June capture | Stress total | Five-window mean |
|---|---:|---|---:|---:|---:|---:|
| V20 36-step | 27.1% | R=0: 95, R=2: 48, R=4: 34, R=6: 31, R=8: 32 | 42.9% | 5.9% | 51,663 | 19,048 |
| V21 one-step | 96.9% | R=0: 1,747, R=2: 1, R=4: 7, R=6: 10, R=8: 35 | 58.4% | 2.6% | 55,759.6 | 19,763.0 |

![Selector labels](fig_v21_selector_labels.png)

The one-step selector has high validation accuracy but **1,747 of 1,800 labels
are R=0**: the immediate reward plus terminal energy value is myopic and does
not pay for holding energy through a future spike. The 36-step labels are more
balanced but mismatch the deployment frequency and use a different QP. Both
selectors land between R=0 and R=2 and are far below fixed R=4/6/8.

The adaptive-reserve failure is therefore a **credit-assignment problem**, not
a shortage of MLP capacity. A credible adaptive reserve needs a value-aware
long-horizon label or a learned option value, not a one-step reward or a
mismatched rollout.

## 4. What V21 supports

- The conditional reserve guarantee is mathematically established.
- The joint hybrid oracle is a true joint perfect-foresight benchmark.
- The reserve dominates: fixed, hand-designed and learned policies all gain
  most of their stress performance from the reserve.
- The learned critic adds a modest value over the **default** hand-designed
  inventory value under the same reserve, mainly in calm periods and
  worst-case behavior; the premium is not robust to tuning the hand value.
- A reserve-level sweep shows the stress premium falling from +12,730 AUD at
  R=0 to +2,006 AUD at R=8, while the calm premium turns positive. The reserve
  substitutes for learned inventory protection; see
  `reports/v21_reserve_sweep/README.md`.
- A course-aligned dynamics lab makes the state/action/transition/reward model
  explicit and adds phase-portrait, value-slice and Bellman-contraction
  diagnostics; see `reports/v21_dynamics/README.md`.
- The fixed threshold + reserve is the stress-specialized rule: it has the
  highest stress total and five-window mean on these selected windows, but a
  much worse calm/worst-window profile. The reserve-level sweep shows the same
  pattern at R=8.
- Neither tested adaptive selector is competitive with fixed R=4/6/8; the
  one-step label collapse explains why.

## 5. What V21 does not claim

- That the fixed threshold is universally best; it is best on the selected
  stress-heavy windows and has a poor worst window.
- That the learned critic is the source of the reserve gain.
- That adaptive reserves are impossible; the tested label schemes failed.
- That the five-window mean is an annual expected return.

## 6. Data provenance

`reports/v20_data_provenance.json` and `scripts/verify_v20_data.py` cover the
October 2026, June 2025 and November 2026 windows. The verifier passes.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v21_attribution_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v21_train_selector_onestep.py
PYTHONPATH=src:scripts python scripts/v20_eval_mlp.py --checkpoint reports/v21_selector/selector_mlp_onestep.pt --prefix v21_mlp_onestep
PYTHONPATH=src:scripts python scripts/report_v21.py
```
