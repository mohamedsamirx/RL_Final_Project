# Implementation and scientific-claim review — October 30, 2026

**Verdict: the completed block-1 replication and the V6/V7 numerical accounting survive rechecking. V8 does not: its original forecast comparison and baseline table contain confirmed alignment/accounting errors.** A separately versioned correction is complete. No selector was retrained, no next calendar block was acquired, and August 2025 remains sealed.

Review scope: eight commits after `2a17dde`, through `18b5467`. The initial checkout was clean. The review inspected implementations, frozen inputs, arithmetic, source joins, verification coverage, tests and paper claims; it did not rely on previous “passed” flags alone.

## Confirmed issues and fixes

| ID | Severity | Finding and evidence | Repair | Difficulty / phase |
|---|---|---|---|---|
| 1 | P1 | V8 resets the target day and indexes `points[origin,0,0]` using the reset day row. October 26 prices are compared to first-week-day ridge forecasts. | Map every row through its full-market index minus 6048; verify every mapped timestamp/forecast independently. | Direct repair; complete |
| 2 | P1 | Original P5 selection allows `run<=interval_end`, with no pre-start report-generation check. The first run label 00:05 belongs to a file generated 00:00:34, after a 00:00 interval-start decision. Run labels are not external availability timestamps. | Require report generation plus assumed delay<=interval start; independently check file timestamps against CSV headers. Show 0/60/300-second sensitivities and missing intervals. | Direct repair of comparison; actual receipt-time availability remains unknown |
| 3 | P1 | V8 compares one calendar day's passive cash (~7,308AUD) with full-week joint cash (~37,376AUD), labeled `joint_marked` without a terminal mark. | Use identical 288 activity-day intervals for every ledger and include the day's SOC mark explicitly. | Direct repair; complete |
| 4 | P1 | V8's “independent” verifier repeats the wrong point index, does not reparse/select AEMO rows, does not validate the baseline values, and does not verify frozen input hashes. | New separate parser reconstructs all joins from original archives, checks all hashes, recomputes metrics and same-window accounting. Add regression fixtures for day offsets, pre-start cutoffs and inventory marks. | Direct repair; complete |
| 5 | P2 | The V8 fixed-trace no-activation cash ledger is described as a zero-activation controller. Removing interval activation cash/wear does not replay changed SOC or future decisions. | Rename it as a fixed-trace accounting counterfactual; withdraw policy interpretation. | Documentation correction; complete |
| 6 | P2 | The V8 report excludes control-design failure on the basis of one misaligned day. The paper abstract also attributes the dominant weekly passive gap to *extra* curtailment although the extra-curtailment counterfactual accounts for only 28.6%. | Replace V8 claims in the paper with the corrected comparison and timing caveats. Distinguish total curtailment's accounting contribution from the smaller extra-curtailment component. | Direct wording correction; complete |

P1 denotes a material result/verification defect, P2 a material interpretation defect. These are focused repairs, not a large architecture workaround. Previous numerical artifacts and frozen scripts remain intact for provenance; the historical V8 README is prominently marked superseded. Its legacy producers/verifier should not be used for new inference. Use the corrected versions linked below.

## Corrected result

[Corrected information audit](information_corrected/README.md), including figure, full requested grid, selected raw report IDs, delay sensitivity, ledger and independent verification.

On 287 common intervals from the October 26 activity day, using report generation before interval start:

| Forecast | MAE (AUD/MWh) | RMSE (AUD/MWh) | Negative predictions |
|---|---:|---:|---:|
| Ridge |31.58|37.19|39|
| Persistence |9.13|13.32|0|
| AEMO P5MIN |11.32|16.67|0|

**Persistence outperforms P5MIN on this matched comparison; both outperform ridge.** The old zero-negative-ridge result and 39.54 MAE do not survive. Generation-time cutoffs are an availability proxy, not proof of actual publication/network receipt. Adding 300 seconds of delay preserves this qualitative ordering on 286 intervals. The unmatched first interval is explicitly retained as missing, not filled with a later report.

Matched 288-interval accounting is 7,307.57 AUD passive cash versus 1,306.09 AUD joint cash plus 2,159.66 AUD inventory marking, yielding 3,465.75 AUD joint marked value. This day-level result does not replace the original full-week replication value.

AEMO's [data-model specification](https://tech-specs.docs.public.aemo.com.au/Content/TSP_EMMSDM56_Nov2025/Electricity_Data_Model_v.htm) describes run datetimes as interval-ending labels. The observed filename and CSV header creation times provide the additional timing evidence used here. Actual receipt time is not established by either label. Persistence retains the simulator assumption that the previous interval price is observable at the decision; its release/receipt latency is also unverified.

## What was verified as correct

- **Calendar block 1:** reran its full verifier against shadow outputs. All 30 trajectories / 54,432 learned intervals, causal forecast reproduction, frozen predictor choices, solver certificates and signed weekly identities pass. Family means relative to joint remain −20.67 AUD (FQI), −29.67 (advantage FQI), −68.86 (ranker). These are one-block findings; the panel remains 1/8.
- **V6 economic accounting:** independent numerical verifier and report checker pass for 111 trajectories over 8 labeled periods, including the corrected original seasonal reporting marks. Curtailment/cash/wear/inventory waterfalls reconcile. No new executor defect was reproduced.
- **V7 contracts:** independent numerical verifier and report checker pass for 363 contract rows. The mean joint fixed-action B gain remains 4,948.70 AUD and 88.16 MWh. This is a different realized-solar feedback contract, not guaranteed deployable revenue or a controller optimization result.
- **Daily concentration:** independently reconcile all 27 learned seed/path sums of daily differences to their weekly differences. No new day or seed selection was introduced.
- **Regional solar:** independently reparse all seven original daily DispatchIS archives, filter NSW1 non-intervention rows and verify all 2,016 regional solar observations and the reported plant/UIGF correlation. The regional signals do not establish NYNGAN1 plant availability. The old parser's silent duplicate handling is not ideal, but this raw recheck found no duplicate non-intervention rows in these archives; no current numerical defect is claimed.
- **Tests:** 168 existing tests passed before repair, showing that their coverage missed V8's integration defects. Two targeted regression tests were added; the final full suite passes 170 tests.

Machine-readable evidence: [prior numerical/report checks](prior_checks.json), [additional raw-solar/daily checks](additional_checks.json), and [corrected V8 verification](information_corrected/verification.json). Checks ran on copied report directories so existing evidence was not overwritten. Initial report-check adapters used a temporary path outside the repository and failed a path-format assertion; moving only those shadows under the repository resolved it. Those adapter attempts are retained separately and are not research defects. Likewise, the corrected verifier's initial CSV-footer handling fix is explicitly preserved with a narrow source amendment.

## Scientific position and next step

The useful conclusion remains that the fixed ridge forecast/scheduling combination deserves attention before another selector architecture. The corrected one-day comparison does not establish an AEMO-powered policy gain, rule out control-design problems, or justify changing the frozen calendar panel. The first independent block still shows negative transfer of all three saved learned families. V6/V7 provide a plausible accounting/control-information mechanism, not unique causal attribution of the full weekly loss.

The paper remains a working draft, not submission-ready evidence of generalization. Continue the locked calendar panel only when its next week closes; any new forecasting/control intervention should be a separate, explicitly post-outcome study with causal input timing. Do not retrain on block 1 and then call the same block independent confirmation. No new policy fitting or market acquisition was performed during this review.

## Reproduce the review

```bash
PYTHONPATH=src:scripts python scripts/review_oct30_existing_checks.py
PYTHONPATH=src:scripts python scripts/audit_oct30_additional.py
PYTHONPATH=src:scripts python scripts/verify_information_revisit.py
PYTHONPATH=src:scripts python scripts/report_information_revisit.py
PYTHONPATH=src:scripts python -m pytest -q
```

The first command writes checker outputs only into copied temporary report
directories; it leaves the original studies' evidence unchanged. The corrected
producer refuses to overwrite its existing results.
