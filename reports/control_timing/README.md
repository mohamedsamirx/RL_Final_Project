# V7 — Controlled curtailment timing and the solar signal

## Material Passport

Post-outcome diagnostic date: 2026-10-29. Scope: fixed saved trajectories from
the V6 panel only. Battery actions, reserve, SOC, prices, terminal marks, seeds,
paths, dates and the eight-block replication are unchanged. This is a new,
separately versioned control-information counterfactual, not a retrained policy
or a promotion decision. August 2025 remains untouched.

## Answer

**On block 1, replacing saved planned curtailment with the minimum required by
realized connection headroom (contract B) recovers AUD 4,948.70 and removes
88.16 MWh of additional curtailment. That is 28.6% of the joint controller's
−AUD 17,325.74 passive-solar gap, leaving −AUD 12,377.07. A forecast-sign rule
(C) recovers only AUD 232.03, and the hindsight actual-price rule (D) equals B
on this all-positive-price week. Timing/feedback is material but does not
explain the whole gap.**

The block-1 joint values are:

| Contract | Mean marked value (AUD) | Change vs A | Removed curtailment (MWh) |
|---|---:|---:|---:|
| A: saved | 37,879.86 | — | — |
| B: solar feedback / minimum headroom | 42,828.55 | +4,948.70 | 88.16 |
| C: forecast-sign rule | 38,111.89 | +232.03 | 3.21 |
| D: actual-price sign (hindsight) | 42,828.55 | +4,948.70 | 88.16 |

The key distinction is that B uses **realized solar/headroom feedback** and
removes all extra curtailment, including 4,716.67 AUD at intervals where the
issued price forecast was negative. C still curtails at those intervals because
its forecast is negative; it removes only the 232.03 AUD of extra curtailment at
forecast-nonnegative intervals. A price-sign forecast alone therefore does not
solve the problem: the sign is wrong relative to realized prices.

All block-1 methods under the four contracts:

| Method | Contract | Marked mean (AUD) | Change vs A | Removed MWh |
|---|---|---:|---:|---:|
| adv_fqi | A | 37,850.19 | 0.00 | 0.00 |
| adv_fqi | B | 42,858.16 | 5,007.97 | 89.20 |
| adv_fqi | C | 38,105.55 | 255.35 | 3.69 |
| adv_fqi | D | 42,858.16 | 5,007.97 | 89.20 |
| fqi | A | 37,859.19 | 0.00 | 0.00 |
| fqi | B | 42,867.16 | 5,007.97 | 89.20 |
| fqi | C | 38,114.54 | 255.35 | 3.69 |
| fqi | D | 42,867.16 | 5,007.97 | 89.20 |
| joint | A | 37,879.86 | 0.00 | 0.00 |
| joint | B | 42,828.55 | 4,948.70 | 88.16 |
| joint | C | 38,111.89 | 232.03 | 3.21 |
| joint | D | 42,828.55 | 4,948.70 | 88.16 |
| q24_gap | A | 37,811.00 | 0.00 | 0.00 |
| q24_gap | B | 42,825.56 | 5,014.56 | 89.23 |
| q24_gap | C | 38,075.12 | 264.13 | 3.78 |
| q24_gap | D | 42,825.56 | 5,014.56 | 89.23 |

![Block-1 contract values](block1_contract_values.png)

![Block-1 gap versus passive](block1_gap_contracts.png)

## Cross-period caution

The same contracts are not uniformly beneficial. In weeks with negative
realized prices, minimum-headroom B can curtail at negative prices and lose
value; D, which uses the realized sign, can recover some of it. The figure shows
representative periods; every seed/path result is in `panel.csv` and
`summary.csv`.

![Cross-period contracts](cross_period_contracts.png)

C is reported only for block 1, where the issued origin forecast is frozen and
available. D is a hindsight diagnostic and is never a deployable baseline. B is
a different information/control contract, not a bug fix.

## Solar signal: regional UIGF is not plant availability

The AEMO DispatchIS `REGIONSUM` table provides NSW1 `SS_SOLAR_UIGF`,
`SS_SOLAR_AVAILABILITY` and `SS_SOLAR_CLEAREDMW`. For the block-1 week:

- Mean NSW1 solar UIGF: **1,541.37 MW**.
- Mean scaled NYNGAN1 proxy: **4.46 MW**.
- Correlation: **0.850**.
- Plant/UIGF ratio: mean 0.00258, range
  0.00000 to 0.01361;
  the ratio is not constant.

These fields are **regional aggregates**, not unit-level NYNGAN1 availability.
The current experiment remains a dispatched-output-profile model. A defensible
per-plant availability experiment needs a unit-level UIGF/availability feed or
an explicit nameplate/share model; no UIGF-based controller is run here.

![Solar availability probe](solar_availability_probe.png)

## Verification and provenance

- **363** contract rows across 111 trajectories and
  8 periods.
- Maximum arithmetic error: **0.000e+00 AUD**.
- All 111 A ledgers and all B/C/D identities reconcile.
- Solar probe: 2,016 exact five-minute regional observations; source hashes in
  `solar_availability_probe.json`.
- Seasonal marked values in `panel.csv` use the original studies' 21-day
  reporting marks; the block-1 contract table and headline are unchanged.
- Full suite: **166 tests pass**, including four V7 contract tests.
- [Specification](spec.json), [execution lock](execution_lock.json),
  [verification](verification.json), [panel](panel.csv),
  [summary](summary.csv), [block-1 table](block1_summary.csv).

## What this changes

The V6 gap is not entirely a price-forecast-sign story. Contract B shows that a
within-interval solar-feedback rule would recover **28.6%** of the joint gap
under the current simulator, but the remaining **−AUD 12,377.07** comes from
battery trade, headroom-related curtailment, wear and inventory. C shows that a
simple forecast-sign rule captures only **1.3%** of the gap. The largest single
economic issue remains the shared forecast/scheduling path, not a selector
difference.

These are accounting counterfactuals on fixed actions. They do not establish
that a deployable feedback controller would realize the gains, that the plant is
allowed to adjust curtailment after observing output, or that the remaining gap
is recoverable.

## Preservation

The eight-block calendar study remains frozen at **1/8**; no future block was
acquired. The V6 audit and its corrected report remain separate. A feedback-
curtailment controller or reoptimization under alternative wear is a new
control-information/optimization study, not part of this diagnostic.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/probe_solar_availability.py
PYTHONPATH=src:scripts python scripts/run_control_timing.py
PYTHONPATH=src:scripts python scripts/verify_control_timing.py
PYTHONPATH=src:scripts python scripts/report_control_timing.py
PYTHONPATH=src:scripts pytest -q
```
