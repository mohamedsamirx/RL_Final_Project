# Why reserve co-optimization lost during the June spike

## Material Passport

- Status: completed, computational audit passed; scientific interpretation is exploratory.
- Date: 2026-10-26.
- Question: which forecast/planning effects caused the June nominal joint policy's zero-activation loss?
- Sources: previously evaluated June 23–29, 2025 NSW1 market week and its frozen issued forecasts.
- Boundary: hypothetical plant, accepted R6 capacity, zero activation, exogenous prices; no new independent test or real bidding claim.

## Answer

**The loss reflects interacting energy and reserve forecast errors propagated through battery inventory. Reserve-price inflation explains specific bad allocations, but correcting reserve prices alone does not recover the closed-loop loss.**

Three June 26 intervals (18:25, 18:30, 18:45, NEM UTC+10) lose AUD 7,872.05 in joint-minus-energy-only cash, before other intervals offset part of that loss. Joint nominal discharges 6 MW and reserves 4 MW at each; energy-only discharges 10, 10 and 8 MW. Earlier, at 16:45, both have 20 MWh, but joint nominal discharges 6 MW while energy-only waits, opening a 0.5263 MWh inventory gap. The full original week loses AUD 6,502.56 including the common terminal mark. No reserve activation occurs, so activation depletion cannot explain this loss.

At 18:25 the issued current energy price is AUD 8,561.49/MWh versus actual 9,409.49; issued reserve price is 238.69 versus actual 19.90 in capacity-price units. At the **same joint-policy SOC**, replacing only current reserve price changes the joint first action from 6 MW discharge / 4 MW reserve to 10 / 0. Replacing only future reserve prices leaves that first action at 6 / 4. At 18:45 neither current-only nor future-only substitution changes the action, but replacing both does. The effects are not additive threshold-independent responses.

The linear model provides an exact descriptive decomposition: at 18:25, standardized energy-price lag terms contribute 218.02 to the raw reserve prediction of 238.69. This explains its numerical construction, not a real-market causal relationship. Training already contains energy prices above 17,000, so this is not evidence that the test price simply exceeded every training price.

## Closed-loop channel interventions

All four cells share initial SOC, asset, six-hour horizon, terminal mark, and the **same solar forecasts**. Each replans every interval. Actual price replacements include future observations and are diagnostic oracles. Every cell scores the common first **1,945 intervals**, June 23 00:05 through June 29 18:05; the final 71 intervals are omitted because their complete 72-step actual future prices are unavailable. These values must not be mixed with full-week totals.

| Price input | Energy-only value (AUD) | Joint value (AUD) | Joint minus energy-only (AUD) |
|---|---:|---:|---:|
| Issued energy, issued reserve | 219,293.34 | 212,678.11 | **−6,615.23** |
| Actual energy, issued reserve | 377,896.67 | 378,123.89 | **+227.22** |
| Issued energy, actual reserve | 219,293.34 | 212,448.80 | **−6,844.54** |
| Actual energy, actual reserve | 377,896.67 | 378,197.71 | **+301.04** |

Perfect reserve-price knowledge alone **worsens joint value by AUD 229.31**. At 16:45 it discharges 10 MW rather than the original joint policy's 6 MW, leaving still less inventory for later spikes. By 18:30 it has 1.579 MWh versus energy-only's 2.456 MWh; losses move between intervals rather than disappear. At a fixed state, local action repair therefore does not imply an improved feedback trajectory.

Correct energy-price paths remove the negative joint-versus-energy comparison in this window. They also improve energy-only's value by about AUD 158,603, indicating a large common energy-timing problem. This does not mean energy-price error is the unique cause, nor that an accurate deployable energy model can achieve the oracle value. Six-hour hindsight, fixed terminal valuation, inaccurate solar and partial forecast replacement remain distinct limitations.

The deterministic factorial changes in the joint-minus-energy gap are +6,842.45 for energy truth, −229.31 for reserve truth and +303.13 interaction. These are simulator interventions, not a unique real-world additive error attribution.

![Forecast-channel interventions](channel_interventions.png)

## One causal correction was also tried

A separate, explicitly **post-hoc** control uses the last observed reserve price at t−1 for every future reserve forecast, retaining the original energy and solar models and joint optimizer. It is a simple baseline, not a new learned algorithm. Both original weeks are retained; no parameter or winner was selected.

On full-week zero-call replays it earns AUD 10,542.28 in February and 221,670.98 in June: +84.96 / +7,249.12 versus original joint and +205.56 / +746.56 versus energy-only. See [all control results and limitations](../reserve_persistence_control/README.md).

This answers the practical question **within these reused zero-call weeks**: reserve income can be retained without the original joint policy's negative total value effect. It does not establish reliability under activation, independent dates, or actual market acceptance.

## Why this is not a breakthrough claim

The recent [Ebrahimi et al. 2026 workshop paper](https://research.chalmers.se/publication/554147/file/554147_Fulltext.pdf) already studies cross-market forecast errors, allocation thresholds and concentrated losses. Our full-text review and differences are in [the research note](../../docs/research/spike_forensics_review.md). The useful result here is a verified AEMO case, the distinction between local repair and feedback performance, and a stronger simple baseline. It does not establish a new general mechanism or a superior learning method.

A two-step regression example confirms why partial price correction need not improve actual profit: the battery holds one discharge interval. Forecast energy prices are 10 then 9, actual prices 10 then 100. A wrong reserve price of 2 then 0 makes waiting optimal under the forecast (2+9>10). Correcting reserve prices to 0 then 0 makes early discharge optimal (10>9), reducing actual value from 100/12 to 10/12. Correcting energy too restores waiting. This elementary counterexample is explanatory, not a novel theorem.

## Verification and reproduction

- 6 new oracle feedback trajectories, 11,670 intervals; 2 preserved baseline prefixes add 3,890 referenced intervals.
- 43 post-outcome probe origins, both reference SOC states, 7 interventions, both reserve limits: **1,204 matched-state solves**, 86,688 plan steps, 602 paired objectives.
- **12,874** new solver certificates checked, including primal/dual bounds. Joint forecast objectives always weakly exceed matched energy-only objectives, as feasible-set containment requires.
- Independent code checks hashes, intervention inputs, all executed physics/cash, probe nominal constraints and objective constants. The q-truth energy-only trajectory exactly reproduces the original physical/cash baseline.
- Separate persistence control: 4,032 further intervals/solves, independently checked.
- **101 tests pass**, including the partial-correction counterexample; numeric PNG and vector PDF figures visually inspected.
- Initial audit script failed on a Pandas Series-to-scalar assertion. It was corrected without changing results or tolerances; the traceback is retained in `initial_audit_failure.log`.

```bash
PYTHONPATH=src python scripts/run_spike_forensics.py
PYTHONPATH=src python scripts/verify_spike_forensics.py
PYTHONPATH=src python scripts/report_spike_forensics.py
PYTHONPATH=src python scripts/run_reserve_persistence_control.py
PYTHONPATH=src python scripts/verify_reserve_persistence_control.py
PYTHONPATH=src pytest -q
```

Runners refuse to overwrite existing outputs. Use an isolated copy with empty new output directories for a new execution. Existing inventory-value market CSV and model caches are required; follow that study's acquisition/build instructions. Original numerical sources, results and selectors remain unchanged. The spec discloses that four preliminary probes had already been examined; it is an execution manifest, not preregistration. Probe origin selection deliberately oversamples observed losses and cannot estimate population frequency.

## Next scientific question

**Does the simple causal reserve baseline remain beneficial on independently locked market blocks and under reserve activation, and can a learned cross-market decision rule beat it?**

First compare it with the original joint policy, energy-only, and energy-first reserve filters. Require independent dates, fixed model selection and identical request paths. A learner must demonstrate an advantage over this simpler control before it earns selection as the final approach.
