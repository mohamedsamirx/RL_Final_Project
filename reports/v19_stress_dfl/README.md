# V19 stress-aware bidding: spike-reserve carve-out and stress holdouts

> **V20 accounting correction:** the "capture" column in this V19 report
> divided hybrid plant revenue (solar + battery) by a battery-only oracle.
> V20 supersedes it with battery-only discharge capture and hybrid incremental
> spike revenue; see `reports/v20_adaptive_reserve/README.md`. The V19 revenue
> gains and the reserve conclusion are unchanged; the capture percentages are
> superseded.

**Predecessor:** V18 at commit `7fa9a4d`. No V17/V18 artifact is overwritten.

## Question

V18 found that the V17 Method C advantage did not replicate on a fresh calm
window. What happens when the market enters a rare spike regime? The real
October 2026 NEM event answers the diagnostic question: the frozen policies
entered the first spike with an empty battery and captured only a fraction of
the spike value.

V19 tests a simple operational innovation: **carve out a fraction of stored
energy as a spike reserve, offer it only in a high-price band, and train the
critic with that constraint.**

## Real stress event

`data/expanded/october_recent/market.csv`, 7-day window from 8 October 2026.
The window contains the 10 October AU$23,200/MWh interval and the 12 October
AU$23,107/MWh event (12 intervals above AU$5,000/MWh). This window was used to
develop the reserve size; it is a development stress event, not a holdout.

| Model | Incremental (AUD) | Spike revenue (AUD) | Capture | SOC before spike (MWh) | Missed spikes | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| V17 C | 17,060.5 | 22,339.6 | 32.7% | 0.0 | 9.6 | 2.22 |
| V18 C1_B0 | 20,185.6 | 25,100.8 | 36.7% | 0.0 | 9.2 | 2.22 |
| Stress base (5-band) | 23,157.7 | 28,053.7 | 41.0% | 0.0 | 8.4 | 2.22 |
| 6-band, no reserve | 22,235.0 | 27,136.4 | 39.7% | 0.0 | 8.6 | 2.22 |
| 6-band, 4 MWh reserve | 57,391.5 | 64,288.0 | 94.0% | 4.0 | 0.6 | 1.97 |
| 6-band, 6 MWh reserve | 60,849.8 | 68,405.7 | 100.0% | 6.0 | 0.0 | 1.84 |

![October stress](fig_v19_oct_stress.png)

### Interpretation

The reserve is the dominant mechanism. Without it, the policies enter the
first spike empty. With a 4 MWh (20% SOC) reserve, the battery holds charge and
captures most of the perfect-foresight spike value; 6 MWh (30% SOC) captures
essentially all of it. The reserve also reduces cycling, because energy is
held for the spike rather than sold in ordinary arbitrage.

## Calm-period cost and four-window aggregate

| Model | Dec 2025 | Jul 2025 | Nov 2026 fresh | Four-window total |
|---|---:|---:|---:|---:|
| V17 C | 32,300.8 | 10,555.8 | 2,724.1 | 62,641.2 |
| V18 C1_B0 | 31,641.3 | 9,696.1 | 2,295.7 | 63,818.6 |
| Stress base (5-band) | 31,458.8 | 9,532.8 | 2,310.6 | 66,459.9 |
| 6-band, no reserve | 31,428.1 | 9,687.5 | 2,302.9 | 65,653.5 |
| 6-band, 4 MWh reserve | 29,110.4 | 9,201.3 | 1,997.2 | 97,700.4 |
| 6-band, 6 MWh reserve | 27,477.3 | 8,716.7 | 1,719.2 | 98,763.0 |

![Calm cost](fig_v19_calm_cost.png)

![Four-window aggregate](fig_v19_four_window.png)

The reserve is a hedge, not a free lunch. It gives up some calm-period
arbitrage, but the October stress gain is much larger than the calm cost in
the four-window aggregate. The June 2025 and synthetic holdouts below show
the boundary condition: the hedge wins when the baseline would be empty, and
only costs opportunity when the battery already has charge.

## Paired contrasts

| Contrast | Window | Metric | Mean | 95% CI | Positive seeds |
|---|---|---|---:|---:|---:|
| qp_grid6 - stress_base | oct_stress_2026 | incremental_battery_aud | -922.7 | [-7,698.4, 5,853.1] | 2/5 |
| qp_grid6 - stress_base | oct_stress_2026 | spike_revenue_aud | -917.3 | [-7,668.8, 5,834.2] | 2/5 |
| qp_grid6 - stress_base | dec_2025 | incremental_battery_aud | -30.7 | [-87.7, 26.2] | 1/5 |
| qp_grid6 - stress_base | jul_2025 | incremental_battery_aud | 154.7 | [-325.8, 635.2] | 3/5 |
| qp_grid6 - stress_base | fresh_nov_2026 | incremental_battery_aud | -7.6 | [-49.3, 34.0] | 3/5 |
| qp_reserve4 - qp_grid6 | oct_stress_2026 | incremental_battery_aud | 35,156.5 | [28,962.4, 41,350.7] | 5/5 |
| qp_reserve4 - qp_grid6 | oct_stress_2026 | spike_revenue_aud | 37,151.6 | [30,530.9, 43,772.2] | 5/5 |
| qp_reserve4 - qp_grid6 | dec_2025 | incremental_battery_aud | -2,317.7 | [-2,971.7, -1,663.7] | 0/5 |
| qp_reserve4 - qp_grid6 | jul_2025 | incremental_battery_aud | -486.2 | [-718.9, -253.6] | 0/5 |
| qp_reserve4 - qp_grid6 | fresh_nov_2026 | incremental_battery_aud | -305.7 | [-537.8, -73.6] | 0/5 |
| qp_reserve6 - qp_grid6 | oct_stress_2026 | incremental_battery_aud | 38,614.8 | [29,005.4, 48,224.2] | 5/5 |
| qp_reserve6 - qp_grid6 | oct_stress_2026 | spike_revenue_aud | 41,269.3 | [31,176.0, 51,362.6] | 5/5 |
| qp_reserve6 - qp_grid6 | dec_2025 | incremental_battery_aud | -3,950.8 | [-4,676.6, -3,225.0] | 0/5 |
| qp_reserve6 - qp_grid6 | jul_2025 | incremental_battery_aud | -970.9 | [-1,351.2, -590.5] | 0/5 |
| qp_reserve6 - qp_grid6 | fresh_nov_2026 | incremental_battery_aud | -583.7 | [-1,027.7, -139.7] | 0/5 |
| qp_reserve4 - stress_base | oct_stress_2026 | incremental_battery_aud | 34,233.8 | [27,344.0, 41,123.7] | 5/5 |
| qp_reserve4 - stress_base | oct_stress_2026 | spike_revenue_aud | 36,234.2 | [29,225.6, 43,242.9] | 5/5 |
| qp_reserve4 - stress_base | dec_2025 | incremental_battery_aud | -2,348.4 | [-3,002.8, -1,694.1] | 0/5 |
| qp_reserve4 - stress_base | jul_2025 | incremental_battery_aud | -331.5 | [-836.1, 173.1] | 1/5 |
| qp_reserve4 - stress_base | fresh_nov_2026 | incremental_battery_aud | -313.3 | [-571.0, -55.6] | 0/5 |
| qp_reserve6 - stress_base | oct_stress_2026 | incremental_battery_aud | 37,692.1 | [28,231.3, 47,152.9] | 5/5 |
| qp_reserve6 - stress_base | oct_stress_2026 | spike_revenue_aud | 40,352.0 | [30,479.9, 50,224.0] | 5/5 |
| qp_reserve6 - stress_base | dec_2025 | incremental_battery_aud | -3,981.5 | [-4,719.8, -3,243.3] | 0/5 |
| qp_reserve6 - stress_base | jul_2025 | incremental_battery_aud | -816.2 | [-1,358.7, -273.6] | 0/5 |
| qp_reserve6 - stress_base | fresh_nov_2026 | incremental_battery_aud | -591.3 | [-1,046.3, -136.4] | 0/5 |
| qp_reserve4 - V18 C1_B0 | oct_stress_2026 | incremental_battery_aud | 37,205.9 | [30,449.8, 43,962.0] | 5/5 |
| qp_reserve4 - V18 C1_B0 | oct_stress_2026 | spike_revenue_aud | 39,187.2 | [32,849.9, 45,524.5] | 5/5 |
| qp_reserve4 - V18 C1_B0 | dec_2025 | incremental_battery_aud | -2,530.9 | [-3,062.0, -1,999.8] | 0/5 |
| qp_reserve4 - V18 C1_B0 | jul_2025 | incremental_battery_aud | -494.7 | [-911.8, -77.7] | 0/5 |
| qp_reserve4 - V18 C1_B0 | fresh_nov_2026 | incremental_battery_aud | -298.5 | [-562.7, -34.3] | 0/5 |
| qp_reserve6 - V18 C1_B0 | oct_stress_2026 | incremental_battery_aud | 40,664.2 | [35,909.9, 45,418.4] | 5/5 |
| qp_reserve6 - V18 C1_B0 | oct_stress_2026 | spike_revenue_aud | 43,304.9 | [38,500.7, 48,109.1] | 5/5 |
| qp_reserve6 - V18 C1_B0 | dec_2025 | incremental_battery_aud | -4,164.0 | [-4,647.8, -3,680.2] | 0/5 |
| qp_reserve6 - V18 C1_B0 | jul_2025 | incremental_battery_aud | -979.4 | [-1,293.7, -665.0] | 0/5 |
| qp_reserve6 - V18 C1_B0 | fresh_nov_2026 | incremental_battery_aud | -576.5 | [-1,036.8, -116.2] | 0/5 |
| qp_reserve4 - V17 C | oct_stress_2026 | incremental_battery_aud | 40,331.0 | [35,643.3, 45,018.7] | 5/5 |
| qp_reserve4 - V17 C | oct_stress_2026 | spike_revenue_aud | 41,948.4 | [37,604.7, 46,292.0] | 5/5 |
| qp_reserve4 - V17 C | dec_2025 | incremental_battery_aud | -3,190.5 | [-3,518.3, -2,862.7] | 0/5 |
| qp_reserve4 - V17 C | jul_2025 | incremental_battery_aud | -1,354.4 | [-1,789.4, -919.4] | 0/5 |
| qp_reserve4 - V17 C | fresh_nov_2026 | incremental_battery_aud | -726.9 | [-1,067.1, -386.7] | 0/5 |
| qp_reserve6 - V17 C | oct_stress_2026 | incremental_battery_aud | 43,789.3 | [38,413.8, 49,164.8] | 5/5 |
| qp_reserve6 - V17 C | oct_stress_2026 | spike_revenue_aud | 46,066.1 | [40,655.4, 51,476.9] | 5/5 |
| qp_reserve6 - V17 C | dec_2025 | incremental_battery_aud | -4,823.6 | [-5,120.6, -4,526.5] | 0/5 |
| qp_reserve6 - V17 C | jul_2025 | incremental_battery_aud | -1,839.1 | [-2,140.2, -1,537.9] | 0/5 |
| qp_reserve6 - V17 C | fresh_nov_2026 | incremental_battery_aud | -1,004.9 | [-1,126.4, -883.5] | 0/5 |

## Stress holdouts

The October event was used for development. The June 2025 NEM event and the
held-out synthetic scenarios (seeds 999-1001, disjoint from the training
simulator seed) were not used to choose the reserve.

| Stress set | Model | Incremental (AUD) | Capture | SOC before spike (MWh) | Missed spikes |
|---|---|---:|---:|---:|---:|
| June 2025 | V17 C | 10,687.5 | 0.7% | 0.1 | 41.4 |
| June 2025 | V18 C1_B0 | 11,988.3 | 0.9% | 0.2 | 41.2 |
| June 2025 | 6-band, no reserve | 16,222.7 | 2.6% | 0.8 | 40.4 |
| June 2025 | 6-band, 4 MWh reserve | 71,540.7 | 33.6% | 4.3 | 26.0 |
| June 2025 | 6-band, 6 MWh reserve | 90,753.9 | 43.8% | 6.1 | 22.0 |
| Synthetic | V17 C | 35,149.8 | 88.9% | 8.7 | 0.3 |
| Synthetic | V18 C1_B0 | 44,473.6 | 97.8% | 9.5 | 0.1 |
| Synthetic | 6-band, no reserve | 43,070.6 | 95.6% | 10.0 | 0.1 |
| Synthetic | 6-band, 4 MWh reserve | 32,038.1 | 100.0% | 10.1 | 0.0 |
| Synthetic | 6-band, 6 MWh reserve | 28,767.6 | 100.0% | 10.6 | 0.0 |

![Stress holdouts](fig_v19_holdout.png)

The real June 2025 holdout is a strong confirmation: the 4 MWh reserve adds
+59,552 AUD over V18 C1_B0 (5/5 seeds; 95% CI 54,771 to 64,334) and the 6 MWh
reserve adds +78,766 AUD (5/5; 95% CI 74,344 to 83,187). The reserve raises
pre-spike SOC to 4.3-6.1 MWh and capture from 0.7-0.9% to 33.6-43.8%.

The severe synthetic holdout is the opposite boundary: the synthetic events
already leave the baseline with 3-16 MWh of pre-spike charge, and the baseline
captures 67-100% of the spike revenue. The reserve then only pays its
opportunity cost. Summed over the three held-out scenarios and paired by seed,
the 4 MWh reserve is -37,307 AUD relative to V18 C1_B0 (0/5 seeds) and the
6 MWh reserve is -47,118 AUD (0/5); the table above reports the per-scenario
mean. The reserve is insurance for low-SOC severe events, not a universal
improvement.

## Stress-data validation

The simulator is a block bootstrap of historical days with generalized-Pareto
tail injection. It is a stress-test tool, not a calibrated forecast. The
historical/synthetic distributional summary is in
`stress_data_summary.json`; the simulator is `src/solar_bidding/stress.py`.

## What V19 supports

- A spike-reserve carve-out is a simple, effective stress hedge on the real
  October 2026 NEM event.
- The reserve generalizes strongly to the June 2025 real stress event.
- The synthetic holdout identifies the boundary condition: when the baseline
  already has charge, the reserve only costs opportunity. It is a stress
  hedge, not a universal improvement.
- The extra AU$5,000 band alone is not sufficient; the reserve is the main
  mechanism.
- The 4 MWh reserve captures 94% of October and 34% of June; the 6 MWh reserve
  captures 100% of October and 44% of June. The June event is longer and
  depletes the one-time reserve.
- The training-only tail-weight/soft-reserve penalties tested in the V19
  screen did not fix the empty-battery behavior; the hard QP carve-out did.
- A causal spike-probability head can detect a spike at the last minute but
  does not anticipate a sudden 12 October jump; holding charge is more robust
  than forecasting the exact event.

## What V19 does not claim

- The reserve is not a learned Bellman object; it is an operational risk
  choice.
- The synthetic stress distribution is not a probabilistic forecast.
- One real stress event per period is not a complete stress universe.
- No FCAS or Laya/Jev extension is started.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v19_stress_dfl.py --seed 42 --epochs 30
PYTHONPATH=src:scripts python scripts/v19_benchmark.py --workers 3
PYTHONPATH=src:scripts python scripts/v19_stress_holdout.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v19.py
PYTHONPATH=src:scripts python -m pytest -q
```
