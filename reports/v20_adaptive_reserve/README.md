# V20: corrected stress accounting and adaptive reserve

> **V21 update:** the adaptive-reserve subsection is superseded by the fair
> one-step selector and the learning-versus-optimization attribution in
> `reports/v21_attribution/README.md`. The V20 corrected accounting, fixed
> reserve grid and fixed-vs-adaptive negative result remain valid.

**Predecessor:** V19 at commit `dcfe897`.

## 1. P0 accounting correction

V19 divided hybrid plant revenue (solar + battery) by a battery-only oracle.
V20 reports two separate quantities:

- **battery discharge capture** against the battery-only oracle;
- **hybrid incremental spike revenue** against the passive-solar baseline.
  V21 replaces the earlier battery-schedule replay oracle with a true joint
  battery + solar + connection perfect-foresight LP; the V20
  spike-incremental values are unchanged.

| Model | Oct battery capture | Oct hybrid capture | June battery capture | June hybrid capture | Infeasible intervals |
|---|---:|---:|---:|---:|---:|
| V17 C | 20.9% | 21.2% | 0.7% | 0.7% | 0 |
| V18 C1_B0 | 25.8% | 25.9% | 0.9% | 0.9% | 0 |
| Stress base | 31.0% | 30.9% | 3.2% | 3.2% | 0 |
| 6-band, R=0 | 29.4% | 29.4% | 2.6% | 2.6% | 0 |
| 6-band, R=4 | 93.1% | 93.0% | 33.6% | 33.6% | 0 |
| 6-band, R=6 | 100.0% | 100.0% | 43.8% | 43.8% | 0 |

Old V19 hybrid-ratio versus corrected battery capture:

| Window | Model | V19 reported | Corrected battery |
|---|---|---:|---:|
| October | V17 C | 32.7% | 20.9% |
| June | V17 C | 0.7% | 0.7% |
| October | V18 C1_B0 | 36.7% | 25.8% |
| June | V18 C1_B0 | 0.9% | 0.9% |
| October | Stress base | 41.0% | 31.0% |
| June | Stress base | n/a | 3.2% |
| October | 6-band, R=0 | 39.7% | 29.4% |
| June | 6-band, R=0 | 2.6% | 2.6% |
| October | 6-band, R=4 | 94.0% | 93.1% |
| June | 6-band, R=4 | 33.6% | 33.6% |
| October | 6-band, R=6 | 100.0% | 100.0% |
| June | 6-band, R=6 | 43.8% | 43.8% |

![Corrected capture](fig_v20_corrected_capture.png)

**Infeasibility audit:** 0 infeasible policy intervals across the
ten reserve policies plus the MLP selector, five seeds and five windows. No rejected execution was silently
converted into a zero-reward interval. The hybrid oracle also had no
infeasible intervals.

## 2. Fixed-reserve trade-off

All rows use the frozen six-band `qp_grid6` critic. Only the reserve changes.

| Policy | Oct inc | Oct capture | June inc | June capture | Dec | Jul | Nov fresh | Stress total | Uplift vs R=0 | Calm revenue | Calm cost vs R=0 | Five-window mean | Worst window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed 0 | 22,235.0 | 29.4% | 16,222.7 | 2.6% | 31,428.1 | 9,687.5 | 2,302.9 | 38,457.7 | 0.0 | 43,418.5 | 0.0 | 16,375.3 | 2,302.9 |
| Fixed 2 | 44,776.1 | 69.8% | 49,568.6 | 21.3% | 30,883.3 | 9,549.7 | 2,230.8 | 94,344.7 | 55,887.0 | 42,663.9 | 754.6 | 27,401.7 | 2,230.8 |
| Fixed 4 | 58,269.6 | 94.5% | 71,615.0 | 33.6% | 29,110.0 | 9,201.7 | 1,991.7 | 129,884.6 | 91,426.9 | 40,303.4 | 3,115.1 | 34,037.6 | 1,991.7 |
| Fixed 6 | 60,945.9 | 100.0% | 90,378.8 | 43.8% | 27,522.9 | 8,687.7 | 1,700.6 | 151,324.8 | 112,867.0 | 37,911.3 | 5,507.3 | 37,847.2 | 1,700.6 |
| Fixed 8 | 60,120.2 | 100.0% | 107,125.4 | 53.5% | 26,362.8 | 7,606.4 | 1,340.1 | 167,245.6 | 128,787.9 | 35,309.4 | 8,109.2 | 40,511.0 | 1,340.1 |

![Fixed reserve grid](fig_v20_fixed_grid.png)

The fixed grid traces an efficient frontier: stress total rises monotonically
with the reserve, from 38,458 AUD at R=0 to 167,246 AUD at R=8, while the calm
revenue sacrificed rises from 0 to 8,109 AUD. R=6 earns **151,325 AUD total
across the two stress windows**, an **uplift of 112,867 AUD over R=0**, for a
5,507 AUD calm cost. R=8 has the highest five-window mean (40,511 AUD) and the
highest stress total (167,246 AUD), with a 128,788 AUD uplift over R=0.

## 3. Causal adaptive reserve

| Policy | Oct inc | Oct capture | June inc | June capture | Stress total | Uplift vs R=0 | Calm revenue | Calm cost vs R=0 | Five-window mean | Worst window | Stress uplift vs fixed 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SOC-scaled | 60,945.9 | 100.0% | 90,378.8 | 43.8% | 151,324.8 | 112,867.0 | 37,911.3 | 5,507.3 | 37,847.2 | 1,700.6 | 21,440.1 |
| Risk score | 58,274.6 | 94.4% | 73,985.8 | 35.6% | 132,260.5 | 93,802.7 | 39,902.1 | 3,516.5 | 34,432.5 | 2,095.3 | 2,375.8 |
| Volatility | 47,859.8 | 75.0% | 71,221.4 | 33.6% | 119,081.1 | 80,623.4 | 42,366.4 | 1,052.1 | 32,289.5 | 2,302.9 | -10,803.5 |
| Evening | 22,393.3 | 29.4% | 34,189.6 | 14.2% | 56,582.9 | 18,125.2 | 42,076.2 | 1,342.3 | 19,731.8 | 2,277.6 | -73,301.7 |
| MLP selector | 29,630.9 | 42.9% | 22,032.3 | 5.9% | 51,663.2 | 13,205.5 | 43,577.0 | -158.5 | 19,048.0 | 2,278.4 | -78,221.4 |
| Spike Guard | 22,283.7 | 29.4% | 16,222.7 | 2.6% | 38,506.5 | 48.8 | 42,890.7 | 527.9 | 16,279.4 | 2,302.9 | -91,378.1 |

![Adaptive trade-off](fig_v20_adaptive_scatter.png)

![Policy means](fig_v20_policy_means.png)

**The adaptive-reserve hypothesis is not supported.** No causal adaptive rule
beats the fixed 6-8 MWh frontier. The best adaptive rule, `risk_score`, reaches
132,260 AUD stress gain at 3,516 AUD calm cost, which is close to fixed R=4
(129,885 AUD at 3,115 AUD) but far below fixed R=6 (151,325 AUD at 5,507 AUD)
and R=8 (167,246 AUD at 8,109 AUD). `soc_scaled` collapses to fixed R=6.
`volatility`, `evening` and the battery-matched Spike Guard are dominated by
the fixed frontier. The MLP selector improves over no reserve (51,663 AUD
stress gain, 19,048 AUD five-window mean) but under-reserves and is far below
fixed R=4/6/8; its validation accuracy was only 27%. The spike-guard rule
triggers after a recent high price, which is usually too late for the first
spike. The evidence favors a **robust fixed reserve**, not the tested adaptive
rules.

## 4. Paired contrasts

| Contrast | Window | Mean (AUD) | 95% CI | Positive seeds |
|---|---|---:|---:|---:|
| SOC-scaled - Fixed 0 | oct_stress_2026 | 38,711.0 | [29,131.1, 48,290.8] | 5/5 |
| SOC-scaled - Fixed 0 | jun_stress_2025 | 74,156.1 | [62,075.1, 86,237.0] | 5/5 |
| SOC-scaled - Fixed 0 | dec_2025 | -3,905.2 | [-4,698.6, -3,111.8] | 0/5 |
| SOC-scaled - Fixed 0 | jul_2025 | -999.8 | [-1,387.3, -612.3] | 0/5 |
| SOC-scaled - Fixed 0 | fresh_nov_2026 | -602.3 | [-1,027.4, -177.1] | 0/5 |
| SOC-scaled - Fixed 4 | oct_stress_2026 | 2,676.4 | [-1,596.1, 6,948.8] | 3/5 |
| SOC-scaled - Fixed 4 | jun_stress_2025 | 18,763.8 | [18,063.6, 19,464.0] | 5/5 |
| SOC-scaled - Fixed 4 | dec_2025 | -1,587.1 | [-1,838.0, -1,336.2] | 0/5 |
| SOC-scaled - Fixed 4 | jul_2025 | -514.0 | [-682.7, -345.3] | 0/5 |
| SOC-scaled - Fixed 4 | fresh_nov_2026 | -291.0 | [-538.5, -43.6] | 0/5 |
| SOC-scaled - Fixed 6 | oct_stress_2026 | 0.0 | [0.0, 0.0] | 0/5 |
| SOC-scaled - Fixed 6 | jun_stress_2025 | 0.0 | [0.0, 0.0] | 0/5 |
| SOC-scaled - Fixed 6 | dec_2025 | 0.0 | [0.0, 0.0] | 0/5 |
| SOC-scaled - Fixed 6 | jul_2025 | 0.0 | [0.0, 0.0] | 0/5 |
| SOC-scaled - Fixed 6 | fresh_nov_2026 | 0.0 | [0.0, 0.0] | 0/5 |
| Volatility - Fixed 0 | oct_stress_2026 | 25,624.8 | [16,781.7, 34,467.8] | 5/5 |
| Volatility - Fixed 0 | jun_stress_2025 | 54,998.6 | [42,956.8, 67,040.4] | 5/5 |
| Volatility - Fixed 0 | dec_2025 | -973.4 | [-1,640.0, -306.9] | 0/5 |
| Volatility - Fixed 0 | jul_2025 | -78.7 | [-153.5, -3.9] | 1/5 |
| Volatility - Fixed 0 | fresh_nov_2026 | 0.0 | [0.0, 0.0] | 0/5 |
| Volatility - Fixed 4 | oct_stress_2026 | -10,409.8 | [-14,258.4, -6,561.2] | 0/5 |
| Volatility - Fixed 4 | jun_stress_2025 | -393.7 | [-2,315.5, 1,528.1] | 2/5 |
| Volatility - Fixed 4 | dec_2025 | 1,344.7 | [673.1, 2,016.2] | 5/5 |
| Volatility - Fixed 4 | jul_2025 | 407.2 | [170.4, 643.9] | 5/5 |
| Volatility - Fixed 4 | fresh_nov_2026 | 311.2 | [75.6, 546.9] | 5/5 |
| Volatility - Fixed 6 | oct_stress_2026 | -13,086.2 | [-14,027.5, -12,144.9] | 0/5 |
| Volatility - Fixed 6 | jun_stress_2025 | -19,157.4 | [-20,942.5, -17,372.4] | 0/5 |
| Volatility - Fixed 6 | dec_2025 | 2,931.7 | [2,083.8, 3,779.7] | 5/5 |
| Volatility - Fixed 6 | jul_2025 | 921.1 | [573.9, 1,268.4] | 5/5 |
| Volatility - Fixed 6 | fresh_nov_2026 | 602.3 | [177.1, 1,027.4] | 5/5 |
| Evening - Fixed 0 | oct_stress_2026 | 158.4 | [9.7, 307.0] | 4/5 |
| Evening - Fixed 0 | jun_stress_2025 | 17,966.8 | [16,673.3, 19,260.4] | 5/5 |
| Evening - Fixed 0 | dec_2025 | -910.9 | [-1,092.9, -728.9] | 0/5 |
| Evening - Fixed 0 | jul_2025 | -406.1 | [-684.8, -127.5] | 0/5 |
| Evening - Fixed 0 | fresh_nov_2026 | -25.3 | [-108.5, 57.9] | 2/5 |
| Evening - Fixed 4 | oct_stress_2026 | -35,876.2 | [-41,814.1, -29,938.3] | 0/5 |
| Evening - Fixed 4 | jun_stress_2025 | -37,425.5 | [-48,555.8, -26,295.1] | 0/5 |
| Evening - Fixed 4 | dec_2025 | 1,407.2 | [903.1, 1,911.3] | 5/5 |
| Evening - Fixed 4 | jul_2025 | 79.7 | [3.3, 156.1] | 4/5 |
| Evening - Fixed 4 | fresh_nov_2026 | 285.9 | [74.4, 497.4] | 5/5 |
| Evening - Fixed 6 | oct_stress_2026 | -38,552.6 | [-48,017.8, -29,087.5] | 0/5 |
| Evening - Fixed 6 | jun_stress_2025 | -56,189.2 | [-67,046.4, -45,332.1] | 0/5 |
| Evening - Fixed 6 | dec_2025 | 2,994.3 | [2,334.7, 3,653.9] | 5/5 |
| Evening - Fixed 6 | jul_2025 | 593.7 | [435.7, 751.6] | 5/5 |
| Evening - Fixed 6 | fresh_nov_2026 | 577.0 | [142.0, 1,011.9] | 5/5 |
| Risk score - Fixed 0 | oct_stress_2026 | 36,039.6 | [29,977.3, 42,102.0] | 5/5 |
| Risk score - Fixed 0 | jun_stress_2025 | 57,763.1 | [44,709.0, 70,817.2] | 5/5 |
| Risk score - Fixed 0 | dec_2025 | -2,545.9 | [-3,068.0, -2,023.9] | 0/5 |
| Risk score - Fixed 0 | jul_2025 | -763.0 | [-1,190.3, -335.7] | 0/5 |
| Risk score - Fixed 0 | fresh_nov_2026 | -207.6 | [-435.1, 19.9] | 0/5 |
| Risk score - Fixed 4 | oct_stress_2026 | 5.1 | [-776.6, 786.7] | 1/5 |
| Risk score - Fixed 4 | jun_stress_2025 | 2,370.8 | [617.4, 4,124.1] | 5/5 |
| Risk score - Fixed 4 | dec_2025 | -227.8 | [-563.0, 107.4] | 1/5 |
| Risk score - Fixed 4 | jul_2025 | -277.1 | [-482.1, -72.2] | 0/5 |
| Risk score - Fixed 4 | fresh_nov_2026 | 103.6 | [67.2, 140.0] | 5/5 |
| Risk score - Fixed 6 | oct_stress_2026 | -2,671.3 | [-7,316.0, 1,973.3] | 2/5 |
| Risk score - Fixed 6 | jun_stress_2025 | -16,393.0 | [-18,285.4, -14,500.6] | 0/5 |
| Risk score - Fixed 6 | dec_2025 | 1,359.3 | [888.0, 1,830.6] | 5/5 |
| Risk score - Fixed 6 | jul_2025 | 236.8 | [189.7, 284.0] | 5/5 |
| Risk score - Fixed 6 | fresh_nov_2026 | 394.7 | [124.3, 665.0] | 5/5 |

## 5. Data provenance

The expanded market CSVs are intentionally gitignored. The committed
`reports/v20_data_provenance.json` records SHA256, row counts, timestamps,
source manifests and acquisition instructions for the October 2026, June 2025
and November 2026 windows. `scripts/verify_v20_data.py` passes.

## 6. What V20 supports

- The corrected battery capture is lower than the V19 hybrid ratio for the
  baseline policies, but the reserve effect remains large and consistent.
- The fixed-reserve grid exposes the stress-gain versus calm-cost trade-off.
- The causal adaptive rules are compared against the fixed reserve without
  future information. The tested adaptive rules do **not** beat the fixed
  6-8 MWh frontier; the fixed reserve remains the robust baseline.
- The MLP selector improves over no reserve but under-reserves and is not
  competitive with fixed R=4/6/8.
- The battery-matched Spike Guard isolates the earlier mechanism; the full SPI
  meta-selector uses a different battery and remains a separate reference.
- No hidden execution infeasibilities remain in the reported benchmark.

## 7. What V20 does not claim

- The five-window mean is not an annual expected return.
- October is a development stress event; June and synthetic seeds are the
  stress holdouts.
- The adaptive rules are hand-designed baselines, not a learned policy.
- Laya/FCAS are not started.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v20_accounting_audit.py --workers 3
PYTHONPATH=src:scripts python scripts/v20_reserve_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v20_train_reserve_selector.py
PYTHONPATH=src:scripts python scripts/v20_eval_mlp.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v20.py
```
