> **Superseded after implementation review (2026-10-30).** This historical report has confirmed day/week forecast-index and accounting errors. Its numerical comparison and conclusion must not be used. See the [corrected audit](../review_2026_10_30/information_corrected/README.md). Original outputs and frozen code remain preserved below for provenance.

# V8 information-timing audit

## Material Passport

Date: **2026-10-30**. Scope: **single-day** informational audit on the block1
fresh-week 2026-10-26. Inputs are the frozen **block1 market/forecast points**,
block1 `joint_1701_trajectory.csv`, and the **AEMO public P5MIN 5-minute
pre-dispatch** archive for the same day. Outside inputs are downloaded once and
stored in the local raw cache; no other market data is used and no block1 or
eight-block numerical result is changed.

## Answer

**On the block1 day 2026-10-26, our issued ridge forecast has MAE 39.54
AUD/MWh and RMSE 49.31 AUD/MWh, versus 7.01 and 12.81 AUD/MWh for the official
AEMO P5MIN forecast and 8.95 and 13.11 AUD/MWh for a persistence baseline.
Neither the AEMO issued forecast nor the persistence baseline has any
negative-price interval, and the realized price also has no negative interval.
This is a data-information quality gap, not a control design failure.**

| Forecast | MAE | RMSE | Bias | Same-sign count |
|---|---:|---:|---:|---:|
| persistence_r_rp | 8.95 | 13.11 | -0.11 | 286.0 |
| ridge_r_rp | 39.54 | 49.31 | +30.57 | 286.0 |
| aemo_r_rp | 7.01 | 12.81 | -5.20 | 286.0 |

The AEMO P5MIN forecast is a **published issued 5-minute baseline** from an
official pre-dispatch run. It is not a controller and it is not deployable
advice. The issued `forecast.npz` ridge path is our issued model path, not an
optimized trading rule.

![Forecast comparison](forecast_comparison.png)

## Baseline accounting

| Reference | Market value (AUD) |
|---|---:|
| passive_solar | 7,308 |
| joint_marked | 37,376 |
| joint_zero_activation | 37,251 |

- `passive_solar` is the simple constrained reference already used in the V6 audit.
- `joint_marked` is the current joint MPC outcome used by the existing block1 study.
- `joint_zero_activation` is the same controller with the synthetic activation
  branch removed, i.e., no reserve activation energy, and it is not a separate
  deployable policy.

## Design

We used the **last published AEMO P5MIN run for each 5-minute market interval**,
where the official run time is the same as the interval start. The **AEMO
information baseline is not reconciled against a separate external availability
timestamp**; the audit reports informational quality only. We also use the
**block1 `forecast.npz` ridge path at lead 0** for the same market interval.

Persistence is the previous realized market price, and previous-day is the same
minute yesterday. Both are causal data baselines, not controllers.

The audit is *information-level* and not *policy-level*. We do not claim that
either forecast is ultimately optimal, deployable, or a controller.

## Verification and provenance

- Source hashes are frozen in `spec.json` and `execution_lock.json`.
- independent verification: `report_verification.json`
- The panel is built from `forecast.npz`, `market.csv`, and the AEMO P5 archive.
- The AEMO P5MIN forecast is a published 5-minute baseline; we do not verify
  publication-time real-time availability.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/run_v8_information_timing.py
PYTHONPATH=src:scripts python scripts/verify_v8_information_timing.py
PYTHONPATH=src:scripts python scripts/report_v8_information_timing.py
PYTHONPATH=src:scripts pytest -q
```

## Boundary

- This is an information-level audit, not a policy result.
- The AEMO 5-minute P5MIN forecast is a public issued forecast, not a controller.
- The audit is a day-level diagnostic and does not inspect other calendar weeks.
- The result is not a selection or a promotion decision.

---
No block-1 numerical result and no eight-block replication output changed.
