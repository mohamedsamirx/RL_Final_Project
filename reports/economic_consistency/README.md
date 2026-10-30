# Economic consistency and control-mechanism audit

## Material Passport

Post-outcome audit date: 2026-10-29. Scope: existing saved trajectories only.
No policy, forecast, seed, path, activation path, market date or frozen
eight-block result was changed. The eight-block replication remains **1/8**.
This audit was motivated by the V6 review and is explicitly descriptive; it is
not a new policy experiment or a promotion decision. August 2025 remains
untouched.

**Reporting correction (V7).** The original V6 README said the 82
forecast-negative intervals averaged AUD 10.98 forecast and AUD 61.80 realized.
Those values belong to the 129-interval *extra-curtailment* subset, not the
82-interval forecast-negative subset. The underlying audit values are unchanged.
Corrected values are in
[forecast_conditional_correction.json](forecast_conditional_correction.json);
the pre-correction README is preserved as
[README_v6_pre_v7.md](README_v6_pre_v7.md).

**Seasonal mark correction (V7.1).** The first V6 panel used the 14-day
first-4032 median for the expanded 2026 seasonal weeks. Those studies report the
21-day train+validation median (`report_value_aud_mwh`). January changes by
AUD 0.00011/MWh, April by +AUD 2.35/MWh and July by +AUD 3.11/MWh. Block 1,
July 2025 and the reserve-validation weeks are unchanged. Pre-mark-fix outputs
are preserved in git history at `9dbf854`; corrected values are in
[seasonal_mark_correction.json](seasonal_mark_correction.json).

## Answer

**The block-1 joint controller earned AUD 37,879.88 versus AUD 55,205.62 for a
passive-solar reference, a gap of −AUD 17,325.74. The gap is dominated by
curtailment, and the additional planned curtailment occurs when the issued price
forecast is negative while actual prices are positive. The October block is the
only evaluated period/method mean with a negative passive gap; July 2025 and the
seasonal reserve/energy studies beat passive solar.**

This does not establish that the passive strategy is deployable or that the gap
is recoverable by a simple controller change. It does identify a concrete
forecast/scheduling mechanism that is much larger than the differences between
the learned selectors.

## Block-1 waterfall (joint MPC, path 1701)

| Component | AUD |
|---|---:|
| Passive solar reference | 55,205.62 |
| Battery charging/discharging energy cash | −5,725.91 |
| Curtailment effect relative to passive | −11,280.60 |
| Reserve activation energy cash | +126.11 |
| Reserve capacity payments | +8.19 |
| Modeled wear | −957.27 |
| Terminal inventory adjustment | +503.73 |
| **Joint marked value** | **37,879.88** |
| **Difference from passive** | **−17,325.74** |

The components reconcile to the saved trajectory within 1e-7 AUD. The same
waterfall for learned families gives block-1 deltas:

| Family | Mean difference vs passive (AUD) |
|---|---:|
| adv_fqi | -17,355.43 |
| fqi | -17,346.43 |
| joint | -17,325.76 |
| q24_gap | -17,394.63 |

The fixed joint controller is the best of the four on this block; the Q24 ranker
is the worst. That ordering is separate from the larger passive gap.

![Block-1 waterfall](waterfall_block1_joint.png)

## Curtailment diagnosis

The joint trajectory curtails **221.09 MWh** over the test week. Of this,
**132.93 MWh** is required by the realized connection headroom and
**88.16 MWh** is additional planned curtailment beyond headroom. Passive solar
would have curtailed **45.96 MWh**. The additional curtailment is worth
**AUD 4,948.70** at actual prices; this is a counterfactual solar-revenue loss,
not guaranteed recoverable profit.

The additional curtailment is concentrated where the issued current price
forecast is negative:

- **84.95 MWh** and **AUD 4,716.67** at forecast-negative intervals.
- **3.21 MWh** and **AUD 232.03** at forecast-nonnegative intervals.
- The **82 forecast-negative intervals** have a mean issued price of
  **−AUD 12.90/MWh** and a mean realized price of
  **AUD 55.38/MWh** (bias −AUD 68.28/MWh).
- The **129 intervals with additional curtailment** have a mean issued
  forecast of **AUD 10.98/MWh** and a mean realized
  price of **AUD 61.80/MWh**; 82 of the
  129 are forecast-negative.
- The test week has **no energy price above AUD 1,000/MWh** (maximum 202.37;
  R6 maximum 0.20). Actual prices are all positive.

Price-forecast errors are much larger than solar-forecast errors:
**MAE 28.18 / RMSE 35.87 AUD/MWh** for energy price versus
**MAE 0.82 / RMSE 1.68 MW** for solar. The controller is behaving consistently
with its forecast—curtailing solar and charging when it expects negative
prices—but the forecast is wrong about realized prices. This points to a
forecasting/scheduling mismatch, not an executor-curtailment clipping bug.

![Curtailment split](curtailment_split.png)

![Forecast price and curtailment](forecast_price_and_curtailment.png)

## Is October unusual?

Period mean across included methods of marked value minus passive solar:

| Period | Mean delta (AUD) |
|---|---:|
| calendar_01_2026_10 | -17,355.56 |
| expanded_2026_april | 7,479.05 |
| expanded_2026_january | 8,119.07 |
| expanded_2026_july | 5,783.77 |
| july_2025_development | 12,534.76 |
| july_2025_fixed | 12,260.72 |
| reserve_validation_2025_01 | 46,817.26 |
| reserve_validation_2025_04 | 6,694.88 |

Only `calendar_01_2026_10` has a negative period/method mean. July 2025 beats
passive by roughly AUD 12.5k for joint and learned families; January and April
2025 reserve-validation means are positive; the 2026 seasonal energy-only
controllers are positive. October is therefore an unusual week under this
benchmark, not a universal property of the controller library.

The panel includes overlapping July periods and different controller classes;
the period means are descriptive and not independent market blocks.

Representative component waterfalls across periods (AUD):

| Period/controller | Passive | Battery | Curtail | Activation | Capacity | Wear | Terminal | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct 2026 fresh | 55,206 | -5,726 | -11,281 | 126 | 8 | -957 | 504 | -17,326 |
| July 2025 joint | 12,958 | 11,028 | 379 | 190 | 395 | -394 | 969 | 12,568 |
| Jan 2025 joint | 40,301 | 42,230 | 4,002 | 79 | 35 | -386 | 791 | 46,751 |
| Apr 2025 joint | 23,353 | 7,420 | 143 | 256 | 149 | -367 | -897 | 6,704 |
| Jan 2026 ridge | 16,026 | 9,062 | 1,119 | 0 | 0 | -399 | -571 | 9,211 |
| Apr 2026 ridge | 14,383 | 10,453 | 11 | 0 | 0 | -290 | -679 | 9,496 |
| Jul 2026 ridge | 28,603 | 4,779 | 554 | 0 | 0 | -318 | 810 | 5,825 |

The block-1 joint row is the anomaly; the other representative rows have
positive passive gaps. The component columns are signed contributions to
marked-minus-passive.

![Delta versus passive by period](panel_delta_vs_passive.png)

## Cycling and wear sensitivity

The block-1 joint trajectory has **957.27 MWh** of charge, discharge and
activation throughput, or **23.93 equivalent full cycles per week**
(957.27 / (2 × 20 MWh)). Modeled wear at AUD 1/MWh is AUD 957.27.

Accounting-only wear sensitivity on fixed actions:

| Wear rate (AUD/MWh) | Block-1 joint delta vs passive (AUD) |
|---:|---:|
| 1 | -17,325.76 |
| 5 | -21,157.21 |
| 10 | -25,946.53 |
| 20 | -35,525.16 |
| 50 | -64,261.05 |

The block-1 gap exists at the original AUD 1/MWh wear rate and widens at higher
rates. Wear is not the cause of the gap; it is a secondary sensitivity. This
calculation changes accounting only, not actions or SOC.

![Wear sensitivity](wear_sensitivity.png)

## Strict control validation

The independent validator checks finite controls, nonnegative charge/discharge/
reserve, binary mode, power/energy/reserve headroom, connection limits and
curtailment-fraction bounds. All **8 periods /
111 saved trajectories** pass. The production
executor still clips curtailment fractions; the audit test documents this latent
risk without changing the frozen executor or any prior source hash. A strict
wrapper or a future executor version must be introduced as a new source-locked
change, not retrofitted into old results.

## Verification and provenance

- 121 frozen source hashes checked.
- Maximum panel reconstruction error: **0 AUD** for passive, marked, delta,
  curtailment, extra curtailment, wear and throughput.
- Maximum forecast-diagnostic error: **0 AUD/MW**.
- Maximum wear sensitivity error: **1.46e−11 AUD**.
- All 111 trajectories reconcile; all strict
  control checks pass. The full suite passes **162 tests**, including five new
  economic-consistency tests.
- [Specification](spec.json), [execution lock](execution_lock.json),
  [verification](verification.json), [panel](panel.csv),
  [period summary](summary.csv), [curtailment panel](curtailment_panel.csv),
  [forecast diagnostic](forecast_diagnostic.csv),
  [wear sensitivity](wear_sensitivity.csv).

## Preservation and next step

The eight-block calendar study remains frozen at **1/8** completed. This audit
does not change its runner, verifier, dates, policies or primary analysis, and
does not acquire future blocks early. A feedback-curtailment model or a
reoptimization under different wear would be a **new control-information
experiment**, not a harmless code refactor. The next confirmatory data step is
still block 2 after November 4, 2026.

The immediate paper implication is to add the economic-consistency audit as a
post-hoc diagnostic: the largest block-1 loss is a price-forecast/scheduling
gap relative to passive solar, not a selector difference. That qualifies the
algorithm comparison and prevents over-reading the −AUD 20/−AUD 69 selector
deltas as the main economic problem.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/audit_economic_consistency.py
PYTHONPATH=src:scripts python scripts/verify_economic_consistency.py
PYTHONPATH=src:scripts python scripts/report_economic_consistency.py
PYTHONPATH=src:scripts pytest -q
```

Use an isolated copy with an empty `reports/economic_consistency` directory.
The audit reads frozen trajectories and markets; it fits and selects nothing.
