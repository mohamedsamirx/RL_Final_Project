# Locked calendar-panel mechanism replication

**Status: block 1 complete; 1/8 real market blocks evaluated.** All three frozen
selectors underperform the fixed joint-MPC baseline on the first fresh week
(October 22–28, 2026). This is one descriptive market block, not panel-level
confirmation, a promotion decision, or a significance test. August 2025 remains
untouched.

## Block 1 answer

Equal mean over three seeds and three synthetic activation paths, in AUD versus
the fixed joint-MPC baseline on the same path:

| Family | Net value (AUD) | Mean difference vs joint | Seed-mean range | H=1 signed proxy | H=12 signed proxy | H=24 signed proxy | Full-week signed sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint MPC | **37,879.86** | — | — | — | — | — | — |
| Old FQI | 37,859.19 | **−20.67** | [−20.88, −20.42] | −297.59 | −102.89 | −43.31 | −20.67 |
| Advantage FQI | 37,850.19 | **−29.67** | [−29.67, −29.66] | −301.86 | −107.04 | −46.87 | −29.67 |
| Q24 gap ranker | 37,811.00 | **−68.86** | [−95.21, −30.77] | −307.06 | −117.82 | −73.95 | −68.86 |

The Q24 ranker had a small July development advantage over joint MPC
(+AUD 3.05 marginal median) but failed its paired promotion gate. On this fresh
week it is the worst of the three learned families, at −AUD 68.86. Its training
weight was concentrated on June 26 (76.25% of primary pair training weight), so
the ordinary-week failure is consistent with episode overfitting; one block
cannot identify the cause. That development-to-replication reversal is the main
new result.

The H=1 and H=12 signed proxies are much more negative than the full-week
difference. H=24 is closer, but still not a reliable magnitude: it overstates
old-FQI by AUD 22.64 and advantage-FQI by AUD 17.21, while overstating the Q24
ranker by only AUD 5.09. A shorter proxy being directionally negative does not
identify the weekly loss magnitude.

| Family | H24 material intervals | H24 opposite-sign | Gross positive | Gross negative | Net |
|---|---:|---:|---:|---:|---:|
| Old FQI | 268 | 0 | +318.58 | −339.25 | −20.67 |
| Advantage FQI | 291 | 3 (1.03%) | +318.64 | −348.31 | −29.67 |
| Q24 ranker | 189 | 0 | +199.24 | −268.10 | −68.86 |

The large gross positive and negative contributions nearly cancel. These are
signed accounting diagnostics on realized paths, not recoverable profit;
neither gross column is a deployable strategy return.

The selected expert sequence is identical across the three activation paths for
every family and seed in this block. Path variation changes realized activation,
SOC and cash, but not the selected experts. Seeds and paths are therefore not
independent policy replications.

## Post-hoc concentration (descriptive, not a selection rule)

The block-level loss is not uniform across the week. Equal seed/path daily
differences versus joint MPC are positive on days 1–6 for old FQI and advantage
FQI, and strongly negative on the final day, October 28:

| Day | Old FQI | Advantage FQI | Q24 ranker |
|---|---:|---:|---:|
| Oct 22 | +22.34 | +34.62 | +7.46 |
| Oct 23 | +26.16 | +29.25 | +4.64 |
| Oct 24 | +5.62 | +4.48 | +5.26 |
| Oct 25 | +25.27 | +20.15 | +33.83 |
| Oct 26 | +3.89 | +3.83 | −4.05 |
| Oct 27 | +4.30 | +4.33 | +4.79 |
| Oct 28 | **−108.24** | **−126.32** | **−120.78** |
| Week | **−20.67** | **−29.67** | **−68.86** |

The final day dominates every family's weekly result. The week contains no
energy-price interval above AUD 1,000/MWh (maximum 202.37; R6 maximum 0.20,
below AUD 100), so this is an ordinary-price failure, not a spike event. The
concentration is a post-hoc description on one week, not a day-selection rule,
a causal attribution, or evidence that the final-day pattern will recur. It
does explain why a one-week aggregate can look stable across two families while
hiding a single-day reversal.

Post-hoc source: [diagnose_mechanism_replication.py](../../scripts/diagnose_mechanism_replication.py);
outputs [posthoc_daily.json](calendar_01/posthoc_daily.json) and
[posthoc_daily_differences.csv](calendar_01/posthoc_daily_differences.csv).
This diagnostic is separate from the frozen reporting lock and changes no
policy, seed, path, day or horizon.

![Interim block 1](interim_block1.png)

## What was completed

- Outcome-blind exposure audit across **733 repository records**; exactly one
  eligible window was available under the conservative rule: October 22–28,
  2026. [Pre-acquisition inventory](exposure_before_acquisition.json).
- Eight-block calendar panel, model inventory, forecasting procedure, paths,
  seeds, accounting, budgets and analysis frozen before new acquisition.
  [Protocol](../../docs/mechanism_replication_protocol.md),
  [config](../../configs/mechanism_replication.json),
  [execution lock](lock.json). This is a private execution lock, not external
  preregistration.
- **Block 1 acquisition retry succeeded on 2026-10-29** after the official
  October 28 price and SCADA archives returned HTTP 200. The original failed
  attempt remains under
  `attempts/calendar_01_1793315949889890851_data_failure/`.
- 56 raw archives (28 price + 28 SCADA) processed; every hash recorded; 8,064
  exact five-minute rows; no missing, duplicate, nonfinite or interpolated
  signals. [Raw manifest](calendar_01/raw_manifest.json),
  [quality](calendar_01/quality.json).
- 30 trajectories / 54,432 learned-policy intervals and 6,985 unique planner
  solves; 10,277 suffix-graph nodes. No selector was refit; no checkpoint was
  selected. [Completion](calendar_01/COMPLETE.json).
- Independent [verification](calendar_01/verification.json) passed: raw-formula
  physics, causal forecast refit, all frozen model predictions and greedy
  choices, planning keys and issued signals, graph Bellman edges, prefixes and
  weekly identities. Maximum weekly identity error: **1.74e−11 AUD**.
- Full suite: **157 tests pass**, including the replication pipeline, exposure
  and retry tests. The synthetic control-flow fixture remains plumbing-only,
  not real-policy validation.

## Frozen panel and availability

| Block | Activity days, inclusive | Status as of 2026-10-29 |
|---|---|---|
| 1 | October 22–28, 2026 | **Complete; 30 trajectories verified** |
| 2 | October 29–November 4 | Future block; do not acquire before November 4 closes |
| 3 | November 5–11 | Future block |
| 4 | November 12–18 | Future block |
| 5 | November 19–25 | Future block |
| 6 | November 26–December 2 | Future block |
| 7 | December 3–9 | Future block |
| 8 | December 10–16 | Future block |

All dates were fixed without examining their policy outcomes. No
outcome-dependent replacement, extra week or interim superiority decision. The
panel remains 1/8; no panel-level conclusion is available.

## Acquisition evidence and boundary

The first attempt processed 54 archives: 42 cached warm-up archives and 12
archives for the six available new days. The next price request,
[the exact official October 28 archive](https://www.nemweb.com.au/Reports/ARCHIVE/DispatchIS_Reports/PUBLIC_DISPATCHIS_20261028.zip),
returned HTTP 404. The failed attempt was preserved without fitting or policy
evaluation. On 2026-10-29 the exact price and SCADA archives returned HTTP 200;
the guarded helper moved the failure to `attempts/`, retained the original
evidence, and reran the same dates. See [status](status.json),
[readiness verification](readiness_verification.json),
[availability success](availability_recheck_success.json), and the
[original failure](attempts/calendar_01_1793315949889890851_data_failure/data_failure.json).
No monthly fallback, date substitution or partial-week result was used.

The prior [readiness artifact manifest](artifact_manifest.json) records the
failed-attempt state. The completed-state snapshot is
[block1_artifact_manifest.json](block1_artifact_manifest.json).

## Design

Each block uses 21 preceding activity days: the first 14 fit the fixed ridge
three-channel forecaster (alpha 100, horizon 72), the next 7 provide causal
context. The selectors are frozen saved FQI, advantage-FQI and Q24 gap-rankers,
seeds 42/43/44; no selector is trained or chosen. Test activity is the final 7
days, with the last interval ending at the next midnight. The plant, battery,
connection, reserve limit, efficiencies, wear, terminal mark, expert
implementations and tie rule are the existing frozen components.

Dispatch SCADA is scaled 20/102 and negative measurements are clipped; the
report records counts and does not claim available solar. Synthetic IID requests
use probability 1/96 and `SeedSequence([20261029, block_index, path_seed])` for
paths 1701/1702/1703. Every method shares those paths. Seeds and activation
paths are not independent market weeks.

For every learned-policy visited state, the audit computes
`A_full = u + V_joint(next) − V_joint(current)` with complete remaining-week
joint continuation on the same realized path and zero terminal shaped value.
H=1,12,24 use the corresponding prefixes. These are hindsight diagnostic
values, not causal learning labels or a deployable oracle.

## Verification and provenance

- 144 frozen source hashes checked; no source changed.
- 56 raw archive hashes recorded; 8,064 exact five-minute rows.
- 30 trajectories, 54,432 learned-policy intervals, 6,985 solver rows,
  10,277 graph nodes.
- Maximum weekly identity error 1.74e−11 AUD; maximum relative solver gap
  **9.9928e−7**, within the 1e−6 limit.
- No forecast refit on context/test; no selector refit; August 2025 untouched.
- [Block 1 verification](calendar_01/verification.json),
  [interim summary](interim_summary.json),
  [reporting lock](reporting_lock.json), [status](status.json).

The earlier readiness manifest and the preserved failed attempt are part of the
provenance. The successful retry did not overwrite the failed record.

## Reproduction

```bash
# Block 1 already completed; this command refuses to rerun an evaluated block.
PYTHONPATH=src python scripts/resume_mechanism_replication.py --block 0 --closed-through 2026-10-28
PYTHONPATH=src python scripts/verify_mechanism_replication.py --block 0
PYTHONPATH=src python scripts/report_mechanism_replication.py
PYTHONPATH=src python scripts/diagnose_mechanism_replication.py --block 0
```

For later blocks, wait until all activity days close, then pass the actual
closed-through date. Never retrieve a future block early. The runner refuses
overwrite; preserve the frozen lock and failed attempts.

## Scientific decision

**Do not promote or replace the fixed joint controller from block 1.** The
first fresh week reverses the July development ordering: the Q24 ranker that
looked marginally better in development is the worst learned family here. The
old FQI and advantage families also lose to joint MPC. This is exactly the kind
of out-of-sample check the earlier studies lacked, but one week and three
synthetic paths cannot establish a stable ranking, a mechanism, or a
statistically reliable effect.

Keep the panel descriptive. Complete blocks 2–8 as they close, then report the
predeclared equal-block summary with all seed/path results and dependence
caveats. Do not open August 2025 or train another selector on this block.
