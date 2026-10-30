# Corrected V8 information comparison

Supersedes the original V8 panel/report, which used the wrong ridge origins and mixed accounting periods. Original artifacts are preserved. This is a post-outcome correction, not a policy experiment or new holdout. Calendar replication remains 1/8.

## Forecast comparison

All models are evaluated on the same eligible timestamps within the activity day October 26 00:05 through October 27 00:00 (NEM time, UTC+10). Global market indices are mapped to the frozen weekly cube as `global_index−6048`; they are never replaced by reset day indices.

The P5MIN run identifier is an interval-ending label, not an external publication/receipt timestamp. We extract each report's generation timestamp from its filename and independently cross-check the CSV header. Choose the latest non-intervention NSW1 forecast for the target interval whose report generation time, plus the stated delay, is no later than the target interval start. This is a reproducible availability proxy; actual arrival time is unverified. Do not describe it as a verified deployable information set.

| Assumed generation-to-availability delay (seconds) | Forecast | Common intervals | MAE | RMSE | Negative forecasts |
|---|---|---:|---:|---:|---:|
| 0 | ridge | 287 | 31.58 | 37.19 | 39 |
| 0 | persistence | 287 | 9.13 | 13.32 | 0 |
| 0 | previous_day | 287 | 24.07 | 30.40 | 0 |
| 0 | aemo | 287 | 11.32 | 16.67 | 0 |
| 60 | ridge | 287 | 31.58 | 37.19 | 39 |
| 60 | persistence | 287 | 9.13 | 13.32 | 0 |
| 60 | previous_day | 287 | 24.07 | 30.40 | 0 |
| 60 | aemo | 287 | 11.32 | 16.67 | 0 |
| 300 | ridge | 286 | 31.67 | 37.25 | 39 |
| 300 | persistence | 286 | 9.14 | 13.34 | 0 |
| 300 | previous_day | 286 | 24.09 | 30.43 | 0 |
| 300 | aemo | 286 | 12.54 | 17.96 | 0 |

At delay 0, persistence has lower MAE/RMSE than P5MIN; both outperform ridge on these matched intervals. Correct ridge forecasts include 39 negative values while realized prices remain positive. The old comparison's zero-negative-ridge count, 39.54 MAE and claim of a particularly strong official baseline relative to persistence do not survive correction.

The missing first interval at delays 0/60 needs a prior-day report outside this archive. Delay 300 loses one additional interval. No missing row is silently replaced by a later report and no other archive is acquired. All 288 requested intervals and their missingness remain in `panel.csv`. Delays are sensitivity assumptions, not measured network latencies. Persistence also assumes the previous interval price is observable at the decision, as in the existing simulator; its actual release/receipt latency has not been verified. A single post-selected day cannot exclude control-design problems or explain the whole weekly loss.

![Correctly aligned forecasts](corrected_forecasts.png)

## Matched activity-day accounting

Every entry below covers the same 288 intervals, independently matched by timestamp to the trajectory:

- Passive solar cash: **7,307.57 AUD**.
- Joint MPC cash: **1,306.09 AUD**.
- Inventory mark change: **2,159.66 AUD**.
- Joint MPC marked value: **3,465.75 AUD**.
- Fixed-trace no-activation cash ledger: **1,264.56 AUD**.

The last item removes activation energy cash and its wear on the fixed saved trace. It does not recompute the battery's subsequent SOC, action decisions or terminal inventory, and is not a re-simulated zero-activation policy. The original V8 “joint_marked” value was full-week cash without the inventory mark, compared to one calendar day's passive cash; it is invalid as a comparison.

## Verification and reproduction

The producer is frozen in `spec.json`/`execution_lock.json`. A separate implementation reparses the original archive, selects every report, checks global origin offsets, recomputes metrics and reconstructs matched cash/marks. `verification.json` passes. The initial verifier mistook a short CSV footer for its header; its original source and a narrow amendment are preserved. No producer output changed during that repair.

```bash
PYTHONPATH=src:scripts python scripts/verify_information_revisit.py
PYTHONPATH=src:scripts python scripts/report_information_revisit.py
```

The producer refuses to overwrite this corrected report. No previous numerical artifact, selector, reserve contract, August 2025 data or remaining calendar block changed.
