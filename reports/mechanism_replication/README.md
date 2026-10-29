# Locked calendar-panel mechanism replication

**Status: protocol and tooling complete; 0/8 real market blocks evaluated.** The first acquisition attempt stopped because the official October 28,2026 daily price archive returned HTTP404. No fresh policy result exists. The week was not shortened or replaced, and no forecaster or selector was fitted during this real-data attempt.

## What was completed

- Outcome-blind exposure audit across **733 repository records**: daily/monthly raw archive names, all quality metadata and all data CSV timestamp ranges. No market outcome columns were read by this audit. Acquired months count as exposed even if only part was previously analyzed. [Pre-acquisition inventory](exposure_before_acquisition.json).
- Exactly one eligible available seven-day window was found under the conservative rule: activity days **2026-10-22 through 2026-10-28**. The first interval is October 22 00:05 +10; the last is October 29 00:00 +10. Earlier periods overlap acquisition/exposure or reserved August 2025. This claim is bounded to recorded repository evidence, not external human knowledge.
- An eight-block calendar panel, all nine selector artifacts, fixed forecasting procedure, paths/seeds, accounting, budgets and analysis were frozen before new acquisition. [Protocol](../../docs/mechanism_replication_protocol.md), [config](../../configs/mechanism_replication.json), [execution lock](lock.json). This is a private execution lock, not external preregistration. The first block is unseen historical data at locking; the later seven are future calendar periods.
- A separate verifier checks raw-formula physics, causal forecast reproduction, all frozen model predictions and greedy expert choices, planning keys/issued signals, graph edges, Bellman values, short prefixes and weekly identities. It can run only after a real block completes.
- A complete **synthetic control-flow fixture** exercised acquisition assembly, forecast interface, all 30 trajectories, 54,432 learned-policy intervals, suffix accounting and verification. It uses constant signals, a stub forecaster and an idle planner/predictor: it validates plumbing/accounting, **not real MPC optimization, real forecast fitting or market performance**. The existing components have their prior numerical audits. Full suite: **157 tests pass**.

## Frozen panel and current availability

| Block | Activity days, inclusive | Status as of the locked October 29 cutoff |
|---|---|---|
| 1 | October 22–28,2026 | Acquisition failed: October 28 price archive HTTP404; no evaluation |
| 2 | October 29–November 4 | Future block |
| 3 | November 5–11 | Future block |
| 4 | November 12–18 | Future block |
| 5 | November 19–25 | Future block |
| 6 | November 26–December 2 | Future block |
| 7 | December 3–9 | Future block |
| 8 | December 10–16 | Future block |

All dates were fixed without examining their policy outcomes. No outcome-dependent replacements, extra weeks or interim superiority decisions. This short contiguous panel does not establish all-season or all-NEM generalization. The earlier failed learner promotion gate remains unchanged.

## Acquisition evidence and verification boundary

The first attempt processed 54 archives: 42 cached warm-up archives and 12 archives for the six available new days. Every recorded archive hash was checked. The next price request, [the exact official October 28 archive](https://www.nemweb.com.au/Reports/ARCHIVE/DispatchIS_Reports/PUBLIC_DISPATCHIS_20261028.zip), returned404 after the existing downloader's retries. This records what the endpoint returned; it does not establish why the archive was absent or promise when it will appear. The October 28 solar request was not reached. A final [metadata-only availability recheck](availability_recheck.json) also returned 404 at 2026-10-29 11:30UTC.

- [Attempt metadata](calendar_01/execution.json), [raw manifest](calendar_01/raw_manifest.json), [preserved failure](calendar_01/data_failure.json).
- [Current status](status.json) and [readiness checks](readiness_verification.json): all 144 frozen sources unchanged, partial raw hashes valid, no forecast fit, zero policy evaluations, August 2025 unacquired.
- [Reporting lock](reporting_lock.json) freezes descriptive reporting code before any new block summary was inspected. [Interim summary](interim_summary.json) correctly contains no completed block or result rows.

No partial-week profit or synthetic-fixture outcome is reported as a scientific result. The failed acquisition remains an explicit panel entry. The same dates may be retried when the exact required archives become available, retaining the failed attempt; no monthly fallback or date substitution is allowed.

## Resuming when data are available

The guarded helper probes the exact missing daily archives, verifies the original source lock, and preserves the failed pre-fit attempt under `attempts/` before retrying the same block. It refuses to restart an evaluated block. It has **not** been invoked here; no monitor or scheduled acquisition was created.

```bash
PYTHONPATH=src python scripts/resume_mechanism_replication.py --block 0 --closed-through 2026-10-28
# After successful complete-block execution:
PYTHONPATH=src python scripts/verify_mechanism_replication.py --block 0
PYTHONPATH=src python scripts/report_mechanism_replication.py
```

Later blocks can execute only after their final activity day closes, using the same locked source and settings. Record the actual closed-through date; do not retrieve a future block early. Root reporting remains descriptive until all eight blocks have been evaluated or accounted for as unavailable. Seeds, activation paths and five-minute intervals are not independent market weeks.

The previous [July signed-advantage result](../signed_advantage/README.md) remains the latest completed empirical finding. This milestone makes the independent replication concrete and auditable; it adds no new evidence of learner superiority.
