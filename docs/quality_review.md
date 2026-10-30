> **Later correction:** the previous 54–59% coverage interpretation below is superseded by the [finite-ensemble measurement audit](../reports/calibration/coverage_correction.md). Old trading values are unchanged.

# Pilot delivery quality review — 2026-10-24

Overall: 4.0/5. This review covers the completed starting pilot, not a finished
course submission. It follows the ECC agent-self-evaluation skill.

| Axis | Score | Evidence and improvement |
|---|---:|---|
| Accuracy | 4 | Thirteen passing tests; separate optimizer/simulator cross-checks and independent trajectory accounting. Remaining gap: reserve delivery and solar availability have not been operationally validated. |
| Completeness | 4 | All four work areas have executable pilot artifacts: research/data, baseline, solar/reserve, held-out learned-model comparison. Multi-season experiments, direct RL and risk-aware scenarios remain explicitly next phase. |
| Clarity | 4 | README routes to formulation, research, results and issue table. Remaining improvement: a glossary of NEM-specific terminology would help a new reader. |
| Actionability | 4 | Download, run, summarize and audit commands exist; exact archives have SHA256 manifests. Archive retention and a fresh isolated dependency install were not tested. |
| Conciseness | 4 | Detailed evidence is in project files, with a short results entry point. Some assumptions are repeated across the README and results so each can be understood independently. |

No critical score of 2 or below. The highest-value next improvement is a larger,
pre-registered chronological evaluation with validated solar/reserve assumptions,
followed by an explicit learning-method comparison agreed with the course scope.

Self-check: the user should find this useful as an organized, running foundation;
it should not be presented as completion of the full final-project research.

Verdict: deliver the verified pilot and report its limitations alongside its results.


## Expanded-study delivery review

Overall 4.0/5 across five axes; this is an evidence review, not a quality guarantee.

| Axis | Score | Evidence and remaining improvement |
|---|---:|---|
| Accuracy | 4 | Separate physics/accounting audit, explicit oracle bounds, causal-feature tests and an equal-objective tie reproduction. Operational bid clearing and solar availability remain unvalidated, so the main expanded benchmark excludes reserve revenue. |
| Completeness | 4 | Completed spike diagnosis, validation-only horizon/terminal selection, three seasonal weeks and a separately frozen two-full-month extension. The next scientific step needs new blocks and uncertainty-aware or direct-RL control, beyond this milestone. |
| Clarity | 4 | Latest combined report, preserved pilot, exact protocol and a glossary. The adaptive coverage extension is disclosed rather than presented as initially predeclared. |
| Actionability | 4 | Reproduction commands, resumable controller checkpoints, raw hashes and source fingerprints. A fresh cross-platform dependency installation was not tested. |
| Conciseness | 4 | Main interpretation has one entry point with detailed event and phase reports linked underneath. Some assumptions are repeated so each report is understandable on its own. |

Highest-value next improvement: uncertainty/scenario forecasts tested against the
stronger tie-controlled classical baseline and the rule, on new held-out blocks.
Self-check: the user should see both what works in these samples and why the
October failure still matters. Deliver the completed evidence, not a claim of
universal learning superiority or actual plant profitability.


## Research-first uncertainty milestone

Overall 4.0/5. Accuracy 4: 28 passing tests plus separate calibration, cash,
continuity, daily CVaR and hindsight audits; no claim of population risk protection.
Completeness 4: primary-source review, matched ablations, validation-tuned baseline,
frozen risk selection and 28 new held-out days completed; these new days contain
no major price spike. Clarity 4: the report separates mean correction, joint
scenarios and the risk penalty, with pooled and per-window downside tables.
Actionability 4: exact download/run/audit/report commands, source fingerprints and
residual libraries are retained; a fresh cross-platform install is untested.
Conciseness 4: one latest report links the research/protocol/evidence; technical
limitations are repeated where needed to interpret results independently.

The observed aggregate improvement is modest and does not make the eight-path
bootstrap well calibrated: nominal 75% price coverage is only about 59%/54%.
The CVaR penalty contributes much less than the full scenario-versus-point gap,
and the worst single day worsens despite better pooled worst-quarter average.
Highest-value next improvement: calibrate joint forecasts using only causally
available errors and evaluate new spike periods before stronger risk claims.
Self-check: the user should see a completed research-backed experiment and its
limits, not a claim that risk-aware planning now solves market spikes.


## Causal-calibration and stress milestone

Overall 4.0/5. Accuracy 4: the finite-ensemble quantile effect is analytically and
numerically reproduced; original diagnostics and new physical/accounting results
are independently audited. Completeness 4: rolling/ECC calibration, validation-only
selection, two calendar holdouts and an externally selected fresh spike week are
complete; a negative financial result is preserved. Clarity 4: measurement changes,
forecast gains and financial losses are separated with explicit stress sampling.
Actionability 4: scripts, raw hashes, source specs and access traces reproduce the
study; cross-platform installation is untested. Conciseness 4: one latest report
links the detailed correction, research and logs.

All 36 tests pass. Independent audit checks 48,384 executed intervals and 34,776
mature-error records. Latest target index always precedes decision index. The
calibration method selected by validation CRPS loses to point MPC on the stress
week and the calendar aggregate. No claim of safer or superior bidding follows
from improved interval coverage alone. Next priority: decision-focused forecasts,
market-consistent support and bounded feedback recourse on new holdouts.

## V2 decision-focused milestone review — 2026-10-24

Overall 4/5 for this bounded milestone, following the previously used ECC
agent-self-evaluation skill. Accuracy: 4/5, with 41 passing tests, finite-difference
SPO+ gradient checks, future-target mutation tests and independent audit of 21
runs/70,560 intervals/240 archive hashes. Completeness: 4/5, with actual weight
training, matched A/B/C comparisons and two selection ablations completed; FCAS
and direct RL remain separate future work. Clarity: 4/5, with a single latest
report, a frozen protocol and preserved V1 entry documents. Actionability: 4/5,
with resumable training, download/repair provenance and executable audit/report
scripts. Conciseness: 4/5, with the result table separate from detailed evidence.

The main finding is negative: decision-selected SPO+ underperforms point MPC on
the 28 calendar days and November stress. Its forecast-selected checkpoint is
exactly the ridge initialization, so that ablation is not an independent model.
No annual profitability, statistical significance, real-time data vintage,
commercial bid-clearing, FCAS delivery or direct RL claim is supported.
The next useful improvement is the limited FCAS model described in the readiness
contract, not additional test-guided tuning of these same holdouts.

Delivery checks: repository Ruff lint, formatting of the six new Python files and
Python compilation pass. Staged whitespace checks pass excluding the preserved
user note `GPT_Notes/v2.md`, whose existing two-space Markdown line break is
intentional and whose original SHA256 remains unchanged. Raw/processed market
data and credentials are excluded from the commit.

## Conditional FCAS and paper-scoping review — 2026-10-25

ECC agent-self-evaluation, overall 4.0/5 for this bounded milestone:

| Axis | Score | Evidence and remaining improvement |
|---|---:|---|
| Accuracy | 4 | Fifty-five tests; independent audit of 24 runs/72,576 intervals/74 archive hashes. Actual registration, enablement and response dynamics remain unvalidated. |
| Completeness | 4 | New calendar test, November regression, A/B/C plus rule/value-ridge/energy baselines, explicit delivery and research agenda completed. A confirmatory paper study and direct RL remain future work. |
| Clarity | 4 | Latest report, one-page narrative, frozen protocol and primary-source review distinguish assumptions, results and proposals. The repository still contains several historical studies to navigate. |
| Actionability | 4 | Executable acquisition, resumable runner, solver diagnosis, independent verifier and report scripts exist. Raw data are excluded; a fresh isolated dependency installation was not tested. |
| Conciseness | 4 | Summary tables route to trajectories and detailed evidence. Longer rule/research documents remain necessary for assumptions and novelty boundaries. |

Highest-impact remaining improvements: measured/quality-checked frequency response
and acceptance assumptions; broader locked calendar evaluation with multiple
seeds/stronger forecasters; a controlled planner/activation/terminal-value ablation.
These require a new study rather than test-guided tuning of the completed blocks.

Two relative MIP-gap flags were investigated, not suppressed: exact diagnostic
replays match saved actions and show near-zero primal/dual objectives. The source
run did not log original absolute bounds. Diagnostic replays and original records
are labeled separately. No financial output was changed to resolve this flag.

Self-check: this is a verified research extension and a concrete path toward a
potential paper; it is not a finished manuscript, an external peer review, a new
DFL theorem, a real FCAS bidder or a validated commercial-profit model. The user
should receive both the useful empirical results and these practical boundaries.

## V3 controlled-verification review — 2026-10-25

ECC agent-self-evaluation, overall 4.0/5 for the requested research-check phase:

| Axis | Score | Evidence and remaining improvement |
|---|---:|---|
| Accuracy | 4 | Clean replay reproduces 24 runs/72,576 physical/financial intervals exactly; matched intervention and three-seed diagnostic independently audited. Market realism and broad generalization remain unvalidated. |
| Completeness | 4 | P0 replay, method-matched reserve ablation, 1/3/12-epoch three-seed diagnostic and confirmatory date lock completed. Locked test execution, website and poster are subsequent stages. |
| Clarity | 4 | One V3 synthesis links all supporting reports; reserve contribution is separated from cross-controller total value. Historical studies still require careful navigation. |
| Actionability | 4 | Actual isolated installation/retraining/reselection/replay logs and package versions exist. This is the same cached dataset and base interpreter, not a fresh OS or independent data acquisition. |
| Conciseness | 4 | Main findings are consolidated; detailed protocols, logs and CSVs remain separate so the summary is readable. |

Highest-impact next work: execute the locked chronological evaluation, preserve
all outcomes without tuning, and then deliver the interactive course website and
poster. Do not add a larger algorithm simply to pursue a favorable result.

The original frozen suite passes 55 tests in the isolated environment; the current
suite passes 57. Equivalent initialization and reserve-disabled activation cells
are explicitly reused rather than counted as independent new policies or solves.
No saved financial result was overwritten. The optimization diagnostic contains
zero controller test evaluations and does not identify a unique cause of failure.

## Locked-evaluation review — 2026-10-25

ECC agent-self-evaluation, overall 4.0/5 for this completed execution stage:

| Axis | Score | Evidence and remaining improvement |
|---|---:|---|
| Accuracy | 4 | Independent physical/financial/chronology/selection audit passes 24 runs, 72,576 intervals and 54,432 original solver records; 59 tests pass. Real market acceptance/response remains assumed. |
| Completeness | 4 | Exact locked dates, fixed selectors, paired reserve conditions, all outcomes, forecast scores and original bounds delivered. No claim to trained C superiority or extreme-event coverage. |
| Clarity | 4 | Latest report and narrative show ranking reversal, matched contributions and fallback equivalence. Three inherited config descriptions needed explicit non-operative metadata notes. |
| Actionability | 4 | Acquisition, resumable execution, independent verification and reporting scripts exist. Source/raw-data hashes are provided; publication vintages and actual plant delivery remain unverified. |
| Conciseness | 4 | Main tables and figures summarize the outcomes; complete traces, solver certificates and qualifications remain in supporting artifacts. |

The useful next step is the course website and poster, not test-guided tuning of
these now-used periods. A broader paper study still requires additional evidence.
The frozen config and prior reports were preserved; metadata clarification did
not change any executed numerical setting or outcome. Equivalent cells are not
counted as independent policies or extra runs.

## V4 mechanism and paper-foundation milestone

Overall 4.0/5 across accuracy, completeness, clarity, actionability and conciseness,
with evidence and specific limitations in
`reports/mechanism/interpretation_review.md`. Seventy-four tests pass; every new
trajectory and original primal/dual record is checked; the original confirmatory
audit still passes unchanged. The 48 objective-equivalence probes are numerical
comparisons, not a new independently replicated whole study. All cells are retained.
The paper scope remains exploratory mechanisms and a proposed next learning study,
not established superiority, real market acceptance or a repaired trained policy.

## Matched SPO+ coordinate/gradient intervention

Overall 4.0/5 with the five-axis evidence in
`reports/spo_intervention/interpretation_review.md`. Eighty-two tests pass; the
separate audit replays every one of 3,744 updates, checks 72 original-oracle
re-solves and 100,800 validation intervals, and verifies all 104,700 solver
records. All grid cells and three seeds remain visible, with common-init aliases
explicit. The 0.174% selected validation gain is marginal and mostly available
with the exact-gradient small-step control. No independent generalization,
substantive new controller or dominant clipping-failure cause is claimed.

## Inventory-value held-out study

Overall internal score 4.0/5 across the five axes, with evidence in
`reports/inventory_value/interpretation_review.md`. Ninety-six tests pass; all
66 trajectories and 133,056 intervals, 112,896 scalar reserve optima and 12,518
original solver records are checked. Previously processed inputs remain unchanged.
The source/target restoration and exact cache audit preserve physical and financial
meaning. Contextual value prediction improves without a consistent matched value
gain. A large joint-baseline gap is explicitly separated from learning, including
its zero-call energy-scheduling loss. No breakthrough, prospective deployment,
real activation or publication-readiness claim follows.

## Spike forecast-channel milestone — 2026-10-26

Independent audits passed 12,874 forensic solver records, 1,204 matched-state plans,
11,670 new oracle feedback intervals and 4,032 causal persistence-control intervals.
101 unit/regression tests pass. Source preservation rechecked against the inventory
study. The local reserve-price fix did not improve closed-loop value; all outcomes
are retained. The simple causal correction improves two reused zero-call weeks but
has no independent or activation confirmation. Full interpretation, the 11-item
fallacy scan and scoped 4/5 internal review are in
[the forensic review](../reports/spike_forensics/interpretation_review.md).

## Locked reserve validation — 2026-10-26

39 actual trajectories / 78,624 intervals, nine aliases, 21,380 original planning
certificates and 24,192 reserve-filter choices passed the independent audit.
105 tests pass. One of four planned seasonal blocks failed source completeness
before outcomes; no replacement or imputation was used, so the four-season target
remains incomplete. Primary persistence-minus-joint mean is −38.89 AUD/week;
all three weekly empirical downside scores are worse for persistence. This is
retained as a failure to confirm a general replacement. See the
[interpretation review](../reports/reserve_validation/interpretation_review.md)
for the 11-item fallacy scan, audit-development notes and scoped self-review.

## Fitted-Q expert selection — 2026-10-27

The first state-aware RL prototype is executed. Separate audit checks 6,957 training
states / 55,656 branch outcomes, 144 independently refitted Bellman updates,
72,576 new development replay intervals and 30,809 original solver certificates.
The full suite has 112 passing tests. A separate report audit verifies paired
contrasts and medians. All seeds are retained; the median is 19.55 AUD below
original joint, so the fixed gate fails and August remains unacquired. SOC helps
in all three paired development seeds, while continuation gains are seed-sensitive.
Downside improvement is descriptive and does not change selection after outcomes.
See [the interpretation review](../reports/expert_selector/interpretation_review.md)
for all 11 fallacy checks, exact audit-development failure notes and scope limits.

## Value/advantage refinement — 2026-10-27

A fixed-budget test reuses prior data and compares 32+32 value/advantage trees,
an absolute-split control and myopic/no-SOC ablations. Separate audit independently
refits 216 update models and checks 96,768 replay intervals and 5,974 planning bounds.
118 tests pass. Seed agreement improves but primary value falls (paired median
−41.94 AUD versus old FQI), so the seven-condition gate fails and August remains
unacquired. All outcomes, controls and actual audit failure are retained. See the
[interpretation review](../reports/advantage_selector/interpretation_review.md)
for 11 fallacy checks and the numerical roundoff bound.


## V5 expert opportunity and continuation diagnostics — 2026-10-28

The locked producer uses only observed July and frozen selectors. Audit tracks
verify all 6,048 proposal rows and branch physics/cash/model scores; 18,144
pairwise records; local-score, strata, concentration and aggregate identities;
24,192 greedy candidate actions, 6,048 selected transitions and 15 replay-summary
rows. Solver certificate maximum relative gap is 9.97607e−7. All 84 original
source hashes remain unchanged. The separately declared post-outcome SOC probe
replays all 9,072 frozen-model predictions at 504 seed/context combinations.
These are within-project independent reconstructions, not external replication.

Both numerical audit files and the report-table audit pass; all four PNG/vector
PDF pairs are visually checked. The full suite passes 127 tests, nine new. The
frozen runner retains exactly three unused import/local Ruff warnings; no
numerical source was silently cleaned after its lock. Other new report/probe
scripts pass lint; the exact executed accounting verifier retains six
style/unused-local findings in its separate source-lint log. Actual verifier
implementation interruptions are retained in
audit-failure logs and are not experiment/model failures. Original outputs and
model artifacts remain preserved.

Interpretation checks: no current-request hindsight policy is called deployable,
no greedy selector is called a weekly upper bound, no local-gap sum is called
recoverable profit, and no independent-market claim is made from seeds/paths.
No threshold-level spikes occur in July, so actual sampling is stride-only and
empty extreme-price strata supply no spike evidence. SOC flatness is a measured
residual-continuation limitation, not causal proof of the return gap. No learner
is promoted, and the conditional August 2025 data remains unacquired.


## Fixed-joint-MPC continuation — 2026-10-28

[Report](../reports/policy_tail/README.md). The full audit independently checks
all 1,503 retained state occurrences, 6,012 first proposals, 12,024 current
activation branches, 16,545 suffix nodes and 11,923 solver records. Exact suffix
reuse includes time, SOC hex, path and endpoint; 11,039 root plus 345 child
cache hits reconcile with 11,384 producer hits. The two-hour scores contain
24 intervals and the one-hour scores are exact prefixes of the same traces.
All 47 input hashes and the prior 9,088-row solver prefix are preserved.
Maximum relative solver gap is 9.97607e−7.

The full suite passes 136 tests (nine new), all new scripts pass Ruff, and four
PNG/vector-PDF pairs are visually inspected. The separate report audit
reconstructs all 3,006 horizon/state rank comparisons and case endpoints. The
post-outcome canonical case probe uses two origins, eight expert/origin pairs,
384 branch-prefix rows and 192 branch-averaged prefix rows; intervals 1, 12,
24 match the main candidate scores. It adds no optimizer queries.

An initial producer attempt was interrupted during its first solve after a
summary field mismatch was noticed; no score tables existed. Its exact
compressed source snapshot/spec/sampling are preserved. Column names and empty
strata handling were fixed and smoke-tested before the completed locked run.
The verifier's initial zero-versus-missing expectation for empty strata is
preserved as an audit-development traceback; fixing that expectation did not
modify producer inputs, cash, or ranking outputs. Final verifier source SHA and
output hashes are saved in verification.json. These checks are within-project
reconstruction, not external replication.

Interpretation review: current branches alone are probability-weighted; future
requests follow saved historical paths. Scores are conditional fixed-policy
references, not true expected Q or a weekly bound. Best sets account for ties;
material means the prespecified AUD1 threshold. The 18 material occurrences
are two origins. One-hour/two-hour results are reported together without
horizon selection. No new policy is trained or promoted; no August 2025 data
is acquired. Root documentation changes do not alter earlier numerical locks.


## Full implementation review and rollout-label selector — 2026-10-29

The preceding training-tail work was rechecked beyond reported numbers. All
62 original locks, explicit dynamic advantage predictions, 134,201 suffix nodes,
55,368 activation branches and 135,737 solver records reconcile. A missing
dynamic-code dependency in the original lock is retrospectively anchored to
its prior lock and Git content, without pretending it was originally covered.
Range wording is corrected; a separate within-stratum origin statistic prevents
a low/high-SOC interpretation error. A meaningful regression test covers that
distinction and cross-week index collisions. Original numerical outputs/models
and historical records are preserved. The audit shadow-write metadata incident
is documented with exact restoration; no computational data or model changed.

The new selector freezes 210 sources, row/pair data and twelve models before
48 July replays. Its independent audit passes first attempt: all 6,921 joins,
3,868/3,868/3,892/3,281 pair rows, twelve exact forest refits (every tree node
and value), full parameter metadata, 96,768 choices and physical/cash intervals,
9,675 solver records, and all seven conditions. Maximum relative gap is
9.93468e−7. The final source hashes match. No fitted model or numerical result
was changed to satisfy the audit.

The report checker independently re-predicts 176,904 diagnostic rows on the
training grid and common July reference states, checks action gaps/weights,
reconstructs pair cycles with a separate matrix test, and verifies matched
comparisons, support concentration and gate arithmetic. Four PNG/vector-PDF
pairs are visually inspected. Full suite:150 tests pass; new sources pass Ruff.

Interpretation: conditional historical labels are not optimal expected Q;
classifier scores are dimensionless and uncalibrated; equal tree counts are not
equal capacity. Seeds/paths are not independent markets, June-date exclusion is
not information purging, and corrected target fit does not establish a weekly
policy improvement. The paired old-FQI condition fails despite a favorable
marginal median; no aggregation/seed/control is selected after outcomes.
The primary is not promoted and August remains unacquired.


## Signed-advantage accounting audit (2026-10-29)

[Evidence](../reports/signed_advantage/README.md). Frozen retrospective protocol,
56 source hashes, all 27 trajectories / 54,432 intervals; independent arithmetic
implementation replays physics/cash, checks graph edges/Bellman values, prefix
advantages and weekly identities. Maximum identity error 4.94e−11 AUD.
All 4,813 new MPC solves succeeded and match frozen issued forecasts; solver
optimality gaps remain explicitly recorded. Full suite: 152 tests passed.
Original verifier preserved after a documented equality-tolerance amendment
for a 3.55e−15 MW saved solar difference. No experimental result was changed.
This is computational verification, not independent scientific replication or
proof of generalization; no old gate or August restriction was changed.


## Calendar-panel readiness and unavailable-data audit (2026-10-29)

[Evidence](../reports/mechanism_replication/README.md). Exposure inventory reads
only archive names, quality metadata and CSV timestamp columns. The execution
lock covers 144 files and precedes acquisition. All source hashes and 54 processed
archive hashes still match after the recorded HTTP404 failure. No forecaster
fit, selector fit or policy evaluation occurred.157 tests pass; the new full
pipeline smoke uses synthetic signals/stubs and is not optimizer or market
validation. No partial-week results, alternate dates or automatic monitor.


## October 30 implementation review and V8 correction

[Full review](../reports/review_2026_10_30/README.md). Block 1, V6 and V7 numerical
and report verifiers pass against shadow outputs. Independent raw extraction
confirms all 2,016 regional solar records; 27 daily-to-weekly comparisons reconcile.
V8 has confirmed day/week forecast-index, pre-start timing, mixed-period and
inventory-mark defects; its verifier repeated the mapping and omitted raw AEMO
join/source/accounting checks. Preserve those artifacts as superseded.
The separately locked correction uses global market offsets and report-generation
deadlines, independently reparses the archive and recomputes matched accounting.
Persistence MAE 9.13 beats P5MIN 11.32; ridge 31.58 on 287 common intervals.
Two integration regressions cover mapping/deadlines and matched ledger/marks;
170 tests pass. Actual receipt latency and controller gains remain unverified.
No frozen panel, selector or August 2025 data changed.
