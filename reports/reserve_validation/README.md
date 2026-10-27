# Disjoint-date validation of reserve-price persistence

## Material Passport

- Status: all eligible comparisons completed and audited; **one of four planned blocks unavailable**.
- Date: 2026-10-26 (Toronto; execution timestamps are UTC).
- Question: does the simple causal reserve forecast retain its exploratory advantage on disjoint dates and under matched synthetic activation?
- Design: four locally locked historical windows, no tuning or model selection; 14 training / 7 context / 7 test days each.
- Scope: NSW1, hypothetical solar/battery, accepted R6 capacity, engineering request paths, retrospective evaluation.

## Answer and decision

**No consistent advantage was confirmed. Do not promote reserve-price persistence as the final replacement for the original joint controller.**

Mean over three matched IID request paths within each week:

| New test week | Original joint value | Persistence value | Persistence − joint | Persistence − energy-only | Persistence − energy-first filter |
|---|---:|---:|---:|---:|---:|
| Jan 20–26, 2025 | 87,081.86 | 87,100.96 | **+19.10** | −27.24 | −61.72 |
| Apr 21–27, 2025 | 30,033.94 | 30,111.13 | **+77.19** | −9.26 | +183.83 |
| Jul 21–27, 2025 | 25,496.83 | 25,283.86 | **−212.97** | +272.37 | +203.09 |
| Equal-week mean difference | — | — | **−38.89** | **+78.62** | **+108.40** |

All figures are AUD marked operating value under the same asset/accounting assumptions. Two positive weeks do not compensate for July's larger negative difference on the primary mean comparison. The median primary difference is +19.10; report both summaries rather than selecting whichever supports a favorable story. The sum of the three weekly seed-mean differences is −116.68. These are **three market weeks**, not nine independent observations from the request seeds.

The zero-request persistence-minus-joint differences are +18.24, +68.92 and −187.71, mean −33.52. The primary reversal therefore occurs even without activation. Each of July's three paired IID differences is negative (−197.13, −228.88, −212.89).

The energy-first filter leads the four controls in January, energy-only leads in April, and original joint leads in July. Persistence beats energy-only in only one week, despite a positive mean secondary difference driven by July. No controller wins every week; no new learner was trained in this experiment.

![Paired validation contrasts](primary_contrasts.png)

## Downside does not rescue the persistence result

Persistence minus original joint in empirical **daily CVaR loss at 0.75** is +15.23 / +13.42 / +7.65 for January / April / July, respectively. Higher loss scores are worse. Thus the average within-week downside score is worse in all three blocks, including the two with higher total value. The worst daily incremental-value difference is −13.91 / +0.04 / −3.27. These descriptive scores use only seven days per path; they are not tail-risk guarantees, and a negative CVaR loss can simply mean positive income in its empirical lower-value tail.

## What was fixed before outcomes

The [original protocol](../../docs/reserve_validation_protocol.md), [config](../../configs/reserve_validation.json) and `design_lock.json` fix the sampling rule, methods, request seeds, primary contrast and stop condition. Every new-window timestamp was checked against 19 existing processed datasets, whose hashes are preserved. The model fits only the first 14 days; context and test observations never refit it. The methods share issued energy and solar forecasts, battery, six-hour horizon and training-median terminal mark.

- `energy_only`: original MPC with reserve limit zero.
- `joint_nominal`: original ridge energy/reserve/solar forecasts and nominal zero-activation joint planner.
- `q_persistence`: same joint planner, but every reserve forecast lead uses observed reserve price at t−1.
- `fixed_mark`: existing energy-only first action plus exact reserve filter using original issued current prices, pi=1/96 and the linear training-median inventory mark. No learned curve or extra hyperparameter search.

All methods face the same zero-request and three IID full-five-minute request streams. SeedSequence is `[20261026, seed, original_window_id]`, seeds 1701/1702/1703; failed September retains its index, so the successful window IDs remain 1/2/3. Full-request counts are January 22/16/17, April 18/20/32 and July 27/30/29. The probability 1/96 is an engineering assumption, not an estimated real FCAS contingency frequency. Every policy replans from actual SOC; none sees future requests.

Capacity is assumed accepted/enabled, reserve is idle/discharging only, full-interval energy delivery is conservatively guarded and ideal response is assumed. This is not NEMDE, actual plant bidding, detailed degradation or an emissions model. Marked value is actual cash plus the common linear final-inventory adjustment; planned value is never added to revenue.

## Planned source failure, retained rather than replaced

Four test weeks were selected by the first Monday on or after the 20th in September 2024, January 2025, April 2025 and July 2025, before acquiring these derived windows. **September 2024 failed the complete-data requirement**: the monthly archive omits NYNGAN1 SCADA for nine intervals on Sep 5, 13:30–14:10 UTC+10. The known official daily archive URL returned 404. No interpolation, zero-fill, different asset or replacement dates were used.

The [source-failure addendum](../../docs/reserve_validation_data_addendum.md) was written and all window eligibility classified before model fitting or controller outcomes. The original config/protocol/design lock remain unchanged. September's 16 planned logical cells are retained as unavailable. This is a documented reduction from four planned seasonal weeks to three evaluated weeks; spring coverage and a complete four-season validation were **not achieved**. Data availability itself can limit representativeness.

Some monthly raw archives were already present, including January and June 2025 data used for other windows. The new derived windows do not overlap previously processed timestamps, and their controller outcomes were unseen when locked. They are not pristine raw-data-blind or prospective holdouts, nor statistically independent random market samples.

## Signals and a post-outcome diagnostic

January includes five energy-price intervals at or above 1,000/MWh, max 15,592.53 and min −999.99. April and July contain no such intervals, with maxima 479.77 and 300.99. These observations did not change eligibility or methods; five potentially clustered intervals are not five independent spike events.

The auxiliary reserve forecast error diagnostic was added after all controller outcomes, without fitting or selection. Persistence has lower **current-price MAE** in all three weeks, but its current MSE is worse in April and July, and its complete six-hour-path MSE is worse in January and July. July's horizon MSE is 22.72 versus original 11.65. The score depends on both horizon and loss; lower current MAE alone would not have selected the more valuable joint forecast in July. This is descriptive evidence about the two fixed pipelines, not proof that improving MAE causes revenue loss.

The all-signal plot and synthetic request raster are retained as `input_signals.png/pdf` and `activation_paths.png/pdf`. `method_values.png/pdf` uses local vertical scales to display within-week differences; use the table for absolute cross-week values.

## Computational evidence

- **39 actual controller runs / 78,624 intervals**.
- **9 explicit energy-only aliases**, giving **48 evaluated logical cells**, plus **16 unavailable planned cells**.
- **21,380 original planning certificates / exact distinct cache keys**; 57,244 cache hits, with no SOC rounding or cross-window reuse. All relative gaps meet the 1e−6 target; maximum 9.9756e−7, maximum absolute gap AUD 0.01687. Eleven records exceed 95% of the relative-gap target. These are per-plan objective certificates, not bounds on closed-loop weekly regret.
- **24,192 independently enumerated first-step fixed-mark reserve choices**.
- Independent checks of source/data locks, exact coverage, raw gap evidence, archive hashes, training forecasts, causal reserve lags, request streams, cache first-use/control identity, every physical/cash transition, daily scores and summaries.
- Separate report audit checks all 36 paired contrasts, nine IID window contrasts, 36 activation effects, aliases and forecast-error calculations.
- **105 tests pass**; numerical PNG and vector PDF figures inspected visually.

`verification.json`, `certificate_verification.json`, `report_verification.json` and their logs define the verified scope. This is a separate audit implementation sharing the frozen modeling contract, not external replication or a new clean-environment reproduction. The initial acquisition failure is retained. Two audit-development notes describe a timezone-object equality fix and an interrupted slow breakpoint check; they are explicitly notes, not invented raw tracebacks. A report-generation ordering error was corrected before the final report, without altering frozen runs; its actual traceback is retained.

## Reproduce and navigate

```bash
PYTHONPATH=src python scripts/download_reserve_validation.py
PYTHONPATH=src python scripts/run_reserve_validation.py
PYTHONPATH=src python scripts/verify_reserve_validation.py
PYTHONPATH=src python scripts/verify_reserve_validation_certificates.py
PYTHONPATH=src python scripts/report_reserve_validation.py
PYTHONPATH=src python scripts/verify_reserve_validation_report.py
PYTHONPATH=src pytest -q
```

The downloader refuses to reclassify after execution starts, and the runner refuses to overwrite or silently resume existing outputs. For a new execution, use an isolated copy with empty new derived-data/output folders and the same saved design lock; preserve prior data caches required for the exclusion/hash audit. Source archive retention or corrections can change future acquisition, so preserve the exact ZIPs locally. Raw ZIPs and market CSVs remain ignored; committed manifests provide hashes, URLs and missing-data evidence. Complete unfiltered AEMO archives are not redistributed here.

Key files: `run_spec.json`, `execution_lock.json`, `eligibility.json`, `planned_cells.csv`, `all_cells.csv`, `contrasts.csv`, `iid_window_contrasts.csv`, `primary_summary.json`, `activation_effects.csv`, `forecast_error_diagnostic.csv`; per-block model NPZ, request paths, planning records, trajectories, queries, filter choices, daily scores and metrics. The prior [exploratory persistence result](../reserve_persistence_control/README.md) and [June mechanism diagnosis](../spike_forensics/README.md) remain preserved.

## Next question

**Can a causal, state-aware decision rule choose when to trust the joint reserve forecast, persistence or the energy-first allocation, while controlling the energy opportunity cost?**

That is a proposed follow-up, not an implemented winning method. It should first use the existing weeks as development data, retain all four simple controls, select only on training/validation and reserve another locked test. Neither the large exploratory June gain nor the small January/April validation gains justify presenting a universal persistence solution or a learning breakthrough.
