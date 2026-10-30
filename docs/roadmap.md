# Work log and phase plan

## Latest research status (2026-10-29)

The chronological sections below are retained as the work log. The current next
action is eligible multi-block mechanism confirmation preparation, before more
selector training. A targeted review examined method/evaluation sections in
20 primary full texts and led to [full-week signed advantage accounting](../reports/signed_advantage/README.md)
on all 27 saved July learned-policy trajectories. Short proxies differ in sign
and magnitude from weekly value; the full identity reconciles all 54,432 intervals.
No learner promotion or August acquisition occurred. See the
[research synthesis and confirmation requirements](research/deep_review_2026_10_29/README.md).

## Current phase: reproducible pilot

- Read both supplied papers' formulations and evaluations; screen newer literature.
- Validate two days before expanding to fourteen.
- Preserve raw archives and hash manifests; plot every modeled signal.
- Implement independent physics/accounting and rolling MILP.
- Compare fixed classical forecasts and learned ridge forecasts on held-out days.
- Add solar telemetry replay and explicitly hypothetical reserve capacity allocation.

See reports for actual execution status; implementation is not a scientific result.

## Next phase: research-quality evaluation

1. Obtain multiple seasons and at least two years with frozen chronological splits.
   Choose dates before examining controller results; archive the extraction manifests.
2. Distinguish solar availability from dispatched SCADA; acquire availability or
   state explicitly that curtailment-recovery claims are unavailable.
3. Validate reserve enablement/activation/trapezium assumptions against AEMO guides;
   run activation and reserve-price-collapse stress tests.
4. Add a solar-only counterfactual and calculate incremental battery value.
5. Implement calibrated joint residual scenarios and non-anticipative risk-aware MPC.
   Tune risk only on validation; evaluate daily/weekly downside across enough blocks.
6. Check course expectations for a direct RL contribution; implement compact SAC
   against frozen shared environment if needed, with multiple seeds and equal budgets.
7. Analyze forecast accuracy versus downstream value, including ablations and failures.

## Later

SDP baseline, decision-focused learning, realistic dispatch replay (e.g. Nempy),
additional FCAS services, an interactive research demo, customer interviews.

## Not now

Live market bidding, production compliance claims, guaranteed financial returns,
emissions-reduction claims without marginal-emissions data, large transformer training,
or an LLM agent layer before the small model and market assumptions are validated.

## Issues and priorities

| ID | Priority | Status | Evidence / impact |
|---|---|---|---|
| 1 | P1 | Next phase | SCADA is realized dispatched power, not unconstrained available solar; curtailment recovery cannot be inferred. |
| 2 | P1 | Next phase | Reserve enablement and zero activation are explicit simplifying assumptions; capacity revenue is hypothetical. |
| 3 | P1 | Next phase | Four test days cannot establish generalization across seasons or market shifts. |
| 4 | P2 | Current phase | Independent simulator tests cover physics, negative prices, reserve feasibility and leakage. |
| 5 | P2 | Next phase | Fixed terminal valuation and two-hour horizon need sensitivity analysis. |
| 6 | P2 | Next phase | Learned forecast MPC is not direct RL; final method must match course expectations. |

## Executed milestone — 2026-10-24

- Downloaded 14 days of prices and solar telemetry after validating the two-day sample.
- Executed 15 controller/configuration comparisons over the same four held-out days.
- Repeated the full pilot after feasibility fixes; reported financial results agreed.
- Thirteen tests and Ruff lint/format checks passed; source compilation passed.
- Independent audit checked 17,280 executed intervals and 28 raw archive hashes.
- The simple price-threshold rule beat all forecast MPC methods in this window.
  Ridge beat the two classical forecast MPC baselines. A few spike intervals dominate
  value, so this is evidence for further event-aware analysis, not learning superiority.

## Second milestone: diagnosis and expanded evaluation

- Preserved the first pilot's reports and matching source under reports/archive/pilot_v1.
- Reconstructed the October event with issued forecasts, pre-action inventory,
  charging/discharging and cash. The learned battery was empty for 10/12 spike
  intervals; persistence had energy but deferred equally valued actions.
- Added an economic-optimum-preserving early-export tie comparator. The original
  baseline remains available; its financial results are not silently replaced.
- Tested a 3x3 horizon/terminal grid on October validation for diagnosis and a
  separate 3x3 January validation grid for frozen new-study controller selection.
- Ran the original predeclared January/April/July held-out weeks. The absence of
  spikes in those three weeks motivated a separately frozen February/August
  full-month coverage extension. See configs/full_months.json for the disclosure.
- Primary expanded comparisons exclude hypothetical reserve earnings. The joint
  reserve model remains a clearly labelled pilot, not a compliant market simulator.
- See reports/study_results.md for completed-run figures, metrics, provenance,
  the combined independent audit and the interpretation of all blocks.

The next learning experiment is scenario-based uncertainty modeling under the
same physical and evaluation contract, with new holdouts. Direct SAC can be added
against this frozen benchmark if required by the final course method selection.

Final second-milestone verification: 19 unit/regression tests passed; Ruff
lint/format and source compilation passed. The expanded-study audits cover
35 controller/block replays, 161,280 executed intervals, and 298 unique raw
archive hashes. August's offline hindsight MILP required an explicitly recorded
120-second deadline after the ten-second attempt timed out; it finished optimal
with zero reported MIP gap. No online-controller settings were changed.

Keep a validation-tuned threshold-rule check in the next-phase baseline work:
the present rule's 25th/75th quantile levels were predefined, not optimized.

## Third milestone: uncertainty-aware research and control

Research-first review: docs/research/uncertainty_review.md. Frozen experiment:
docs/uncertainty_protocol.md and configs/uncertainty.json. New May 1–14 and
September 1–14 holdouts are disjoint from the earlier study.

Implemented a joint held-out residual-path bootstrap and an incremental-value
CVaR MILP with one shared future control sequence across all paths. A fractional
solar-curtailment actuator is matched across the new MPC comparisons. The original
rule, a sign-aware rule and a validation-tuned sign-aware rule are retained as
separate ablations. Scenario-mean, risk-neutral and risk-selected controls isolate
changes rather than crediting every difference to CVaR.

All dates, risk candidates, rule grids and selection scores were fixed before new
test evaluation. The forecast/calibration split is deliberately strict; the
forecast is not refit after error calibration. Results and final verification are
in reports/uncertainty/README.md. Prior study documents remain preserved under
reports/archive/study_v2 and are not overwritten with the new financial results.

Third-milestone completion: 28 tests, Ruff lint/format and compilation passed.
Independent audit passed 16 controller/block runs, 64,512 executed intervals and
168 raw archive hashes; calibration errors were reconstructed independently.
Scenario risk MPC totals AUD 92,215.27 versus point MPC AUD 90,234.53 on the new
28 days. The CVaR penalty contributes AUD 444.07 over risk-neutral scenarios.
No test spikes above AUD 1,000/MWh occurred. Weak price-interval coverage and a
worse single worst day prevent a general risk-protection claim. Next phase:
calibration and new spike-regime evaluation, followed by richer feedback recourse
or direct RL only when the evidence and final course scope justify it.


## Fourth milestone: coverage audit, causal calibration and fresh stress

The earlier numerical 54–59% price coverage was reproduced but its interpretation
as severe miscalibration was overstated. Default linear quantiles on eight members
have only 58.33% expected coverage in a perfectly calibrated uniform example.
On unchanged old paths, Weibull endpoints give 76.09%/69.91%. This measurement
correction is separate from model improvements; original financial results stand.

Implemented a rolling 14-day bank of fully matured six-hour errors and ECC-Q
marginal quantiles with historical joint ranks. All new methods use matched
coverage conventions and empirical CRPS. Validation selected rolling calibration;
its stress-week trading result was substantially worse than point MPC. Preserve
this counterexample to assuming forecast calibration or CVaR guarantees profit.

Completed 18 controller/block results over 28 new test days, including 12 spike
intervals in an externally documented December event week. Independent audit
passed 48,384 executed intervals, 224 archive hashes and 34,776 mature-error
access records. All 36 tests, lint/format and compilation passed. See
reports/calibration/README.md and coverage_correction.md for full evidence.

| ID | Priority | Phase/status | Evidence and implication |
|---|---|---|---|
| 7 | P1 | Current phase: corrected | Earlier small-ensemble interval interpretation overstated undercoverage; unchanged paths and uniform analytic check reproduce the effect. |
| 8 | P1 | Current phase: verified | Rolling errors are admitted only after origin+72<=decision; every recorded latest target is in the past, including replayed caches. |
| 9 | P1 | Next phase | Forecast-score winner loses substantial stress-week value; decision quality and market-consistent support need controlled follow-up. |
| 10 | P2 | Next phase: hypothesis | Shared open-loop all-path solar feasibility is conservative; its contribution to losses is not isolated by this experiment. |
| 11 | P2 | Next phase: observed limitation | Stress snapshots contain statistical price forecasts below the observed market floor; forecasts are not truncated to market support. Accounting still uses actual historical prices. |

## Fifth milestone: actual decision-focused training and matched comparison

Read and preserved `GPT_Notes/v2.md`. V1 is frozen at Git tag
`v1-research-baseline` (09b670c), with copies and hashes of its entry documents
under `reports/archive/v1_freeze`. New work is additive.

Implemented horizonwise SPO+ training of the price predictor through MILP-derived
subgradients, with a shared frozen solar predictor. All new controllers use the
same market price support. November validation freezes the checkpoint, ridge
regularization, scenario family and rule quantiles before test evaluation.
This is supervised decision-focused learning, not direct policy RL.

Completed 35 test days: seven known-price November stress regression days and
28 March/June calendar days. SPO+ earns AUD 107,704.33 over the calendar days,
below point MPC's AUD 123,592.65; decision-selected ridge earns AUD 132,228.25.
The SPO+ validation winner fails especially badly on November stress. Preserve
this negative result: optimizing the horizonwise surrogate and selecting by
validation profit did not produce a robust controller. All monetary results and
ablations are in `reports/decision_focus/README.md`.

Independent audit passes 21 controller/block runs, 70,560 executed intervals and
240 unique archive hashes. Forty-one tests pass. March archive gaps were filled
only with matching exact consolidated observations (21 prices, 20 solar values),
with no interpolation; real-time publication vintages remain unverified.

| ID | Priority | Phase/status | Evidence and implication |
|---|---|---|---|
| 9 | P1 | Current phase: evaluated | Actual SPO+ plus value selection loses on the calendar total and November stress; no claimed DFL gain. |
| 11 | P2 | Current phase: corrected for new comparison | Complete online scenario/point price forecasts share FY2025–26 support; old V1 outputs remain unchanged. |
| 12 | P1 | Current phase: verified | Training labels end before calibration, matured errors precede decisions, dispatch and inventory accounting independently checked. |
| 13 | P1 | Next phase | Implement a period-appropriate, sourced FCAS activation/enablement/settlement contract before claiming joint-market bidding. See `docs/fcas_next_milestone.md`. |
| 14 | P2 | Later | Direct RL requires an explicit policy/environment study and matched budgets; current SPO+ is not direct RL. |
| 15 | P2 | Later | Website/presentation should follow a settled joint-market scope and scientific narrative. |

## Sixth milestone: conditional joint energy/R6 delivery and paper scoping

Completed a bounded joint-market extension after reviewing period-appropriate
AEMO MASS/registration documents and close DFL/reserve literature. Previous V2 is
frozen under `v2-decision-focus-baseline` (1c962ba), with entry-document copies and
hashes in `reports/archive/v2_freeze`. All old financial results remain unchanged.

The new model jointly allocates energy and assumed enabled R6 MW, reserves
inverter/grid headroom and full-interval deliverable energy, and explicitly
accounts for activation energy, efficiency and wear. It rejects undeliverable
commitments rather than clipping paid reserve. Capacity acceptance, an illustrative
4 MW eligibility ceiling and ideal response remain assumptions; no NEMDE,
registration or metered FCAS-compliance claim is made.

A new October 1–14, 2025 calendar test and a seven-day November regression replay
compare six labeled controllers under no activation and identical synthetic daily
requests. September validation freezes all global choices before test evaluation.
Actual joint price SPO+ training ran, but validation chose its unchanged ridge
initialization; C therefore equals A. On the new calendar block with synthetic
activation, scenario MPC earns AUD 56,988.98, point joint MPC AUD 53,692.81,
value-selected ridge AUD 54,691.28 and energy-only point MPC AUD 53,304.90.
The November quantile rule still beats learned controllers. No general winner is
established.

Independent audit passes 24 controller/block/case runs, 72,576 executed intervals,
74 archive hashes and 12,096 mature-error access records. Fifty-five tests pass,
including joint SPO+ finite differences, chronology mutation, repeated activation,
and two mechanistic counterexamples. Two relative MIP-gap flags of 1.0 replay
with the same idle action and an absolute gap of 7.31e-17 AUD; original absolute
bounds were not logged, and that distinction is preserved in diagnostics.

The [latest report](../reports/fcas/README.md), [one-page narrative](research_narrative.md),
[protocol](fcas_protocol.md) and [paper agenda](paper/research_agenda.md) separate
executed evidence from proposed research. Reserve DFL and joint-market RL already
exist, so a credible paper needs stronger confirmation or a justified mechanism,
not a first-application claim.

| ID | Priority | Phase/status | Evidence and next action |
|---|---|---|---|
| 13 | P1 | Current phase: bounded physics/accounting complete | Synthetic conditional-delivery model verified. Actual registration, frequency-derived response and acceptance remain unvalidated. |
| 16 | P1 | Next phase: confirmatory research | Lock broader months/regions, train multiple seeds and stronger matched-capacity baselines. Current one-seed short blocks cannot support general superiority. |
| 17 | P1 | Next phase: mechanism isolation | Compare matched forecasts under nonanticipative feedback recourse and activation-aware energy valuation. Toy identities demonstrate possibilities, not historical causal attribution. |
| 18 | P2 | Current phase: characterized | Relative solver gaps can be misleading at effectively zero objective. Preserve flags and replay diagnostics; log primal/dual absolute bounds directly in a future numerical version. |
| 14 | P2 | Later: proposed learning direction | A learned terminal value inside MPC or direct-RL comparison needs a separate frozen protocol and equal data/compute budgets. Neither is implemented here. |
| 15 | P2 | Later | Build the interactive project website around the settled narrative and actual replay artifacts; no website deployment occurred in this milestone. |

## Seventh milestone: V3 reproduction, matched FCAS and optimization diagnosis

Preserved reviewed commit `15ae127` under tag `v3-reviewed-baseline` and a full
FCAS source/result hash manifest in `reports/archive/v3_freeze`. V3 protocols and
confirmatory dates were committed separately from the final results.

The frozen milestone was retrained and replayed in an isolated environment with
no copied checkpoints, selections or controller outputs. All 24 runs / 72,576
physical and financial intervals match exactly (maximum observed field difference
0). The original 55 tests and independent audit pass there. The current suite has
57 tests, including a guard against accidentally disabling CVaR when disabling
reserve. Raw archives were reused for checksum auditing; this is not independent
data reacquisition or independent scientific replication.

Matched reserve off/on intervention adds six new runs / 18,144 intervals and audits
20 method/activation pairs. Under October synthetic stress, point MPC gains AUD
387.91 from allowing FCAS while scenario MPC loses AUD 161.91 and value-selected
ridge loses AUD 270.79. Scenario MPC's higher total value is not attributable to
positive incremental FCAS value. Forecast traces match, original training and
selection stay fixed, and exact cash-component differences explain every pair.
Both blocks are known regression periods at this stage.

Three seeds and budgets through twelve epochs do not rescue the joint SPO+
pipeline under the predeclared median validation-value selector: initialization
wins all aggregate comparisons. Median low-rate validation value falls from AUD
19,775.75 at epoch 1 to AUD 13,580.13 at epoch 12, versus AUD 21,656.04 at init.
This diagnoses finite optimization sensitivity, not global convergence, universal
DFL failure or a single proven cause. No test rows are supplied to this probe.

December 25–31, 2025 and March 15–28, 2026 controller test dates are locked with an
exposure inventory and selection rule. They are not evaluated in this milestone.
The [V3 synthesis](../reports/v3_results.md) now provides the central narrative and
links the full reproducibility, matched-ablation and optimization reports.

| ID | Priority | Phase/status | Evidence and next action |
|---|---|---|---|
| 19 | P0 | Current phase: complete | Clean-source/venv replay reproduces the frozen latest experiment; cached data reuse and excluded timing/gap comparisons are explicit. |
| 20 | P1 | Current phase: complete | Matched reserve interventions isolate method-specific incremental FCAS value. Scenario-versus-point interaction compares bundled pipelines, not probabilistic information alone. |
| 21 | P1 | Current phase: diagnosed, not universally resolved | Three seeds and 1/3/12-epoch checkpoints retain init. Other rates, channel scaling/clipping, capacity/data and surrogate mismatch remain alternatives. |
| 22 | P1 | Next phase: locked | Execute the untouched-controller December/March periods with fixed selection rules and no test tuning. Raw monthly archives may already contain some observations. |
| 15 | P2 | Next presentation phase | Build the interactive project website and poster around the consolidated narrative, after the locked evaluation. |
| 13 | Later | Market validation remains open | Actual acceptance, registration and historical activation/delivery have not been established by these synthetic conditional replays. |

## Eighth milestone: execute the locked December/March periods

Completed the exact V3 lock: December 25–31, 2025 and March 15–28, 2026, with
unchanged September A/B/D settings and the V3 median-seed C selector. No new
selector was fitted. C selected initialization, so local seed equality was checked
and equivalent A cells reused; there are zero new SPO+ gradient updates.

| Enabled / synthetic-stress value | December, 7 days | March, 14 days |
|---|---:|---:|
| Point MPC | AUD 11,850.56 | AUD 72,337.11 |
| Scenario MPC | AUD 10,627.89 | AUD 77,346.34 |
| Value-selected ridge | AUD 10,815.66 | AUD 73,353.54 |

Point/scenario rankings reverse by period. Matched reserve effects are negative
for all four tested pipelines in both blocks, with and without activation. In
December, D has lower price MSE than A but lower value under the same point MPC;
March's B improves both scores and value. Neither new period contains an energy
price at or above AUD 1,000/MWh, so no new spike-protection claim follows.

Independent audit passes 24 executed cases / 72,576 intervals, 8 unique archive
hashes, 54,432 original solver records and 18,144 mature-error accesses. All solves
satisfy the relative/absolute tolerance criteria; no high-relative-gap flags occur.
The 56 logical cells / 28 pairs explicitly include equivalent seeds and disabled
activation cases rather than independent executions. Fifty-nine tests pass.

The frozen execution config inherited three stale descriptive strings from the
older October study. They did not affect structured dates, selectors or actions;
`reports/confirmatory/metadata_notes.json` documents the overrides while preserving
the actual frozen snapshot. No numerical settings or test dates were changed.

| ID | Priority | Phase/status | Evidence and next action |
|---|---|---|---|
| 22 | P1 | Current phase: complete | Both locked blocks executed, all outcomes retained, no test-driven reselection. |
| 23 | P1 | Current phase: verified | Original primal/dual bounds captured for every numerical solve; future diagnostics need not infer them from replays. |
| 24 | P1 | Current phase: bounded conclusion | Ordinary-regime ranking reversal and negative matched reserve effects; no new extreme-event, actual-activation or commercial claim. |
| 15 | P2 | Complete: presentation draft | Interactive website with 24 audited dispatch replays, exact comparisons, provenance downloads and a vector A1 poster; see `website/README.md`. Private sharing and course-template review remain explicit. |
| 16 | Paper stage | Broader confirmation remains open | More seasons/regions, stronger models and targeted mechanism ablations are required for a general paper claim. |
| 13 | Later | Market validation remains open | Acceptance, registration, hardware and historical activation remain unvalidated. |

## V4: scientific mechanism milestone — 25 October 2026

The [controlled mechanism study](../reports/mechanism/README.md) completes all
24 prescribed runs / 72,576 intervals on already observed December/March periods.
It shares the exact causal ECC bank and separates mean replacement, cross-moment,
solar envelope, interaction and CVaR. No prior controller result or presentation
artifact was changed. All new original solver bounds and separate physics/cash
checks pass; 48 original neutral-solver probes differ by at most AUD 4.6e-13.
Seventy-four tests pass. This is exploratory, not a new holdout claim.

The main enabled/stress A/B gap is mostly explained by ensemble-mean replacement.
CVaR lowers total value versus neutral S but improves the observed worst daily
incremental value and empirical daily CVaR loss in both blocks. The new
training-only SPO+ probe confirms clipping masks some informative reserve gradients;
it does not establish saturation as the sole cause or demonstrate a repair.

| ID | Priority | Phase/status | Evidence and next action |
|---|---|---|---|
| 25 | P1 | Complete: mechanism isolation | Identical-bank coefficient/envelope factorial plus separate CVaR contrast; all signs and cases retained. |
| 26 | P1 | Diagnosed; intervention next | Fixed training-only checkpoint probe identifies lower-bound masking. Next: equal-budget output-scaling/parameterization ablation with correct chain rule and validation-only selection. |
| 27 | P1 | Complete: paper foundation | Primary-source review, model-specific proposition/proof, paper outline and defense notes. No full submission-ready manuscript or new algorithm claim. |
| 28 | P0 for submission | Later than current science phase | Official brief checked: poster still needs system diagram and QR; reviewer access remains private. No prescribed physical poster size found. See `course_requirements_check.md`. |
| 16 | Paper stage | Independent confirmation next | Lock additional regions/seasons before outcomes and compare a stronger recourse baseline with justified information timing. |
| 29 | Not now | Customer/product work deferred | User explicitly prioritized science, method and paper; no customer validation or product features added. |

## Matched SPO+ intervention — 25 October 2026

All four coordinate/derivative cells, two fixed rates, three seeds and equal
three-epoch budgets completed. [Full report](../reports/spo_intervention/README.md):
24 fits, 3,744 adversary updates, 156 common teacher contexts, 50 canonical
validation runs / 100,800 intervals. The audit checks 104,700 original solver
records and replays every update; 82 tests pass. No test evaluations occurred.

Selected physical/STE/.001 gains AUD 37.68 (0.174%) over initialization on reused
validation. Physical/exact/.001 already gains AUD 33.96. The paired STE effect
has mixed seed signs, and training-scaled candidates underperform at both rates.
This narrows the explanation; it does not demonstrate clipping as the primary
failure cause, a generally harmful normalization, or a new successful controller.

| ID | Priority | Phase/status | Evidence and next action |
|---|---|---|---|
| 26 | P1 | Complete: matched coordinate/gradient intervention | Full grid retained; only marginal validation gain, most available without STE. Smooth-head substitution was deliberately deferred to preserve the forward model. |
| 30 | P1 | Complete: mathematical explanation | Correct physical-anchor chain rule; coordinate Adam equals output-wise rate/epsilon preconditioning; changing only prices inside the MILP is not neutral normalization. |
| 31 | Next science | Proposed, not implemented | Separate price forecasts from inventory-dependent reserve opportunity cost / terminal value; maintain delivered-energy accounting and compare under fixed forecasts. |
| 16 | Paper stage | Independent confirmation remains open | Do not promote the selected validation model as a new holdout success; lock regions/dates before any future confirmation. |
| 29 | Not now | Customer/product work still deferred | No site, audience, market submission or customer feature changes. |

## Inventory-dependent reserve value — 26 October 2026

The [held-out study](../reports/inventory_value/README.md) completes all 66 actual
runs / 133,056 intervals. Nine fixed methods isolate context conditioning and
inventory shape, with fixed/mean/cash controls and a joint-MPC baseline. Dates
were unprocessed before acquisition; global design is retrospective and local
fitting chronological. Six raw archives, every exact-state cache query, 112,896
reserve optima and 12,518 original solver records are checked. Ninety-six tests pass.

No consistent economic learning gain appears: contextual curve minus mean curve
is +AUD 0.76 in February and −AUD 27.59 in June despite improved value-target MSE.
The large June gap versus joint nominal MPC is mostly captured by energy-only.
A zero-call ledger shows a −AUD 6,502.56 joint-versus-energy-only loss dominated
by battery-scheduling cash on spike intervals. Activation depletion cannot
explain that no-call effect. All negative outcomes remain retained.

| ID | Priority | Phase/status | Evidence and next action |
|---|---|---|---|
| 31 | P1 | Complete: first inventory-value filter test | Context/shape controls and untouched forecasts show no consistent learning advantage. A learned terminal inside full joint MPC is still a different, unimplemented method. |
| 32 | P1 | Complete: held-out historical regimes | New ordinary and spike-containing weeks with locked methods/dates; retrospective limits explicit, no test-driven selector. |
| 33 | P1 | Complete: exploratory spike diagnosis | Matched-state and feedback interventions separate local reserve forecast effects from energy timing and SOC feedback. A single causal reserve-price persistence control improves both reused zero-call weeks; independent confirmation remains required. |
| 34 | Paper stage | Strengthen planning/information controls | A joint activation-aware or learned-continuation planner remains a proposal. Do not claim a reserve-filter gain over a weaker policy class is a learning gain. |
| 28 | Deferred by user | Course deliverables ignored | A poster can follow the eventual chosen solution; no current course checklist, site-sharing or customer work was performed. |


## Spike-channel diagnosis — 2026-10-26

See [forensics](../reports/spike_forensics/README.md) and
[causal persistence control](../reports/reserve_persistence_control/README.md).
The original full June zero-call joint loss is AUD 6,502.56. On the common
1,945-interval oracle horizon-safe prefix, actual reserve prices alone worsen
the joint-minus-energy gap from -6,615.23 to -6,844.54; actual energy prices
change it to +227.22, both actual price channels to +301.04. Local reserve
action repair therefore does not establish feedback improvement.

One post-hoc causal control (last observed reserve price, original energy/solar
forecasts and joint planner) gains +84.96 / +7,249.12 versus original joint
on the full February / June weeks, and +205.56 / +746.56 versus energy-only.
No activation is modeled in this control test. All these dates were already
observed, so the result cannot justify a final winner or a new method claim.

| ID | Priority | Status | Next evidence |
|---|---|---|---|
| 35 | P1 | Completed for 3 eligible blocks; 1 unavailable | Locked January/April/July tests and matched activation reject an average persistence improvement over original joint (−38.89/week); September 2024 failed source completeness before outcomes, with no replacement. |
| 36 | Research method | Proposed after simple controls | A learned cross-market allocation/regret rule must outperform the persistence baseline; generic value-MSE gains alone have not earned selection. |

Course deliverables and customers remain deferred by user direction.


## Disjoint reserve validation — 2026-10-26

[Full report](../reports/reserve_validation/README.md). Of four planned seasonal
blocks, September 2024 is unavailable because nine SCADA observations are absent.
The source-failure addendum and eligibility classification precede model fits;
no dates, method or missing observations were replaced. The three eligible weeks
complete 39 actual trajectories / 78,624 intervals, nine explicit aliases and
21,380 original solver certificates. The four-season target remains incomplete.

Primary persistence-minus-original-joint IID seed means: January +19.10, April
+77.19, July −212.97 AUD; equal-week mean −38.89. Zero-request mean is also
negative (−33.52). Empirical within-week daily CVaR loss is worse for persistence
in all three blocks. The exploratory June gain did not establish a general
replacement. Retain persistence as a baseline, not the chosen final method.

| ID | Priority | Status | Next question |
|---|---|---|---|
| 37 | P1 | Complete: first fitted-Q selector development | 24-update SOC-aware FQI improves on the training-selected constant and paired no-SOC controls, but median value is 19.55 AUD below original joint on reused July validation; the prespecified gate fails and August remains unacquired. |

Course/poster and customers remain deferred. No learning breakthrough is claimed.


## State-aware RL prototype — 2026-10-27

[Full development report](../reports/expert_selector/README.md). Meta-training
uses the observed January/February/April/June 2025 weeks; July is explicitly
reused development validation. Nine fixed models compare FQI24, myopic1 and
no-SOC FQI24 across three forest seeds. All use the same four feasible experts
and matched activation paths. This is model-based batch RL, not a new price
forecast or a model-free live-market agent.

Median FQI value 25,477.29 AUD versus 25,283.86 for the training-selected
persistence constant and 25,496.83 for original joint. Median paired advantages:
+27.93 over no-SOC, +4.46 over myopic, the latter with strong seed variation.
Empirical daily CVaR loss is lower for FQI than original joint in this week,
but the fixed return gate fails. No best seed was promoted and no August test
signals were acquired. Known component ideas are acknowledged in the review.

| ID | Priority | Status | Next scientific question |
|---|---|---|---|
| 38 | P1 | Complete: controlled value/advantage refinement | Same data, 32+32-tree streams and absolute-split budget control. Seed agreement improves, but paired median value is −41.94 AUD versus old FQI; both primary value conditions fail and August remains unopened. |

Original numerical sources/selectors and prior results are preserved. Course
poster and customer work remain deferred.


## Controlled value/advantage refinement — 2026-10-27

[Full report](../reports/advantage_selector/README.md). No new teacher data or
market signals: all existing transitions, observations, requests and experts are
fixed. A 32-tree common-value forest plus a 32-tree advantage forest is compared
with a two-by-32 absolute-Q average, its own myopic/no-SOC controls and old FQI.
All 48 new replays and all seeds are retained.

Advantage FQI median value 25,431.04 versus old FQI 25,477.29 and original
joint 25,496.83 AUD. The paired median versus old FQI is −41.94; subtracting
marginal medians gives −46.25. Return seed range narrows 249.85→158.98, but
shared first-update gap fit error and observed downside are worse than old FQI.
The seven-condition gate fails; the conditional August test remains unacquired.

| ID | Priority | Status | Next question |
|---|---|---|---|
| 39 | Next science | Proposed, not implemented | Quantify decision/action-library coverage and the value of distinct alternatives at important states, including common energy-forecast limitations, before another learner change. Any oracle is a diagnostic, not a deployable controller or an automatic upper bound. |


## V5 expert opportunity diagnostic — 2026-10-28

[Full report](../reports/expert_opportunity/README.md). Same-state July comparisons
complete without another learner: 1,512 state occurrences, 6,048 expert proposals
and three full hindsight greedy replays. Physical alternatives exist at 68.32%
of states, but median marked one-step library span is only 0.0364 AUD. Top 5%
of sampled old-FQI shortfalls account for 95.47% of their summed local gaps;
these are not recoverable weekly profit. The realized sample is hourly stride
only because July contains no configured extreme-price events.

Hindsight greedy loses to joint MPC on all three request paths, mean −102.83 AUD.
Old FQI's maximum successor residual continuation is flat across every sampled
candidate SOC; a separate post-outcome grid probe is flat across all nine SOC
values in 386/504 old-FQI seed/context combinations. This is a measured
limitation of these frozen predictions, not causal proof of a tree defect or
that the library cannot support a better weekly selector.

| ID | Priority | Status | Next question |
|---|---|---|---|
| 39 | Science | Complete: V5 opportunity diagnostic | Same-state alternatives, local gaps, hindsight replay and inventory sensitivity are recorded; no learner promoted and August untouched. |
| 40 | Next science | Proposed, not implemented | Does a short fixed-joint-policy continuation rollout change valuable expert rankings, relative to the linear mark and frozen FQI continuation? Freeze the diagnostic states, horizon and comparisons before new labels. |

V5's proposed weighted ranking remains conditional on this continuation question.
Course/poster and customer work remain deferred; venue dates are not adopted
without a separate official-source check.


## Fixed-policy continuation diagnostic — 2026-10-28

[Full report](../reports/policy_tail/README.md). At 1,503 eligible existing July
state occurrences, each first expert action is followed by the same 23-step
joint-MPC policy. Only current activation branches are probability weighted;
future requests follow each saved path. One-hour scores reuse the two-hour
trace prefixes. No learner or full-week switching policy was added.

One-step/two-hour winner sets are disjoint in 415 occurrences (27.61%), but
material shortfalls above AUD 1 occur in only 18 occurrences at two unique
origins. Candidate-dependent tail corrections exist in 875 occurrences. The
continuation reference reverses the model comparison: mean local old-FQI
shortfall 0.1495 versus advantage 0.1812 AUD, whereas the one-step reference
favors advantage. These conditional scores are not true Q or weekly profit.

| ID | Priority | Status | Next question |
|---|---|---|---|
| 40 | Science | Complete: independent fixed-joint-policy continuation | Continuation changes rankings and supplies inventory sensitivity, but costly reversals are concentrated at two July origins. |
| 41 | Next science | Proposed, not implemented | Do material continuation-sensitive expert opportunities recur across the already-observed training weeks, including volatile periods, sufficiently to justify training-only rollout labels? |

Do not infer independent generalization, spike behavior, or learner superiority
from this reused July sample. August 2025 remains unacquired.

## Latest milestone — training-grid continuation (2026-10-28)

Repeated the fixed joint-MPC continuation on 769 eligible training origins ×
nine SOC values (6,921 states). Material one-step winner-set losses occur at
95 origins (12.35% raw, 7.36% inverse-probability weighted) in all four blocks;
June 2025 supplies 63, including 47/64 rare origins and a maximum local
shortfall of AUD 3,732.59. The June count is clustered: 50 of the 63 origins are
on June 26. The nine SOC values are a design grid, not policy-visited states.

Decision: a **bounded** continuation-aware ranking experiment is now justified,
not a selector promotion. Train on corrected training labels, keep July as
development evaluation, compare against old FQI, the advantage refinement, the
myopic rule and every fixed expert, and leave August 2025 untouched until a
frozen gate passes. If the experiment fails or overfits the June cluster, keep
the diagnostic-paper framing rather than adding another architecture.

See the [training-tail report](../reports/training_tail/README.md),
[project review](research/project_review_2026-10-28.md), and updated
[paper outline](paper/outline.md).


## Rollout-label selector and implementation re-audit — 2026-10-29

[Implementation review](../reports/training_tail_reaudit_2026_10_29/README.md)
completes the requested code/provenance check: all 134,201 previous suffix nodes
and 135,737 solver records replay correctly. The omitted dynamic-code dependency
was anchored to its prior lock/Git content, range wording corrected, and SOC
stratum origin semantics clarified with a separate within-stratum statistic.
No previous numerical score or model needed correction.

[New controlled experiment](../reports/rollout_ranker/README.md): four pairwise
classifier families × three seeds, 48 actual-SOC July replays. Primary median
25,499.89 AUD is 3.05 above joint MPC, but the frozen seed-ID-paired comparison
with old FQI has median −8.13. Six of seven conditions pass; promotion fails.
Neither the better marginal median nor observed CVaR loss 6.36 replaces that
failed condition. August remains unacquired.

| ID | Priority | Status | Next question |
|---|---|---|---|
| 41 | Science | Complete: training-week tail labels | Material opportunities recur, heavily clustered around June26; in-sample labels justify one bounded learner trial. |
| 42 | Science | Complete: gap-weighted pairwise selector | Revised labels/weighting improve in-sample fit and matched controls, but do not clear every development condition. |
| 43 | Next science | Proposed, not executed | Consolidate empirical diagnostic claims and freeze an independent multi-block confirmation design before another model is attempted. No fresh data acquisition or failed-selector promotion is authorized by this result. |

Keep empirical-diagnostics paper framing; pairwise cost-sensitive classification
is established prior art. The new method is supervised rollout-policy improvement,
not a new FQI/RL algorithm or proof of market superiority.


## Calendar replication lock and first acquisition (2026-10-29)

[Panel status](../reports/mechanism_replication/README.md). A 733-record
outcome-blind inventory finds one eligible available week, October 22–28,2026.
Eight consecutive blocks are now fixed, with144 source/model hashes and no
selector fitting. Block1 acquisition stopped at the October 28 price archive's
HTTP404; no policy or forecast fitting ran. Keep the dates and failed attempt.
Resume only when the same required archives are available. Remaining blocks
are future periods, not completed confirmation.157 tests pass, including a
clearly synthetic complete-pipeline fixture; August 2025 remains untouched.

## Calendar replication block 1 — 2026-10-29

The locked eight-block panel completed block 1 (October 22–28, 2026) after the
exact October 28 archives were retried successfully. The failed first attempt
remains preserved under `reports/mechanism_replication/attempts/`; no date was
replaced.

All three frozen selectors underperform fixed joint MPC: old FQI −AUD 20.67,
advantage FQI −AUD 29.67, Q24 gap ranker −AUD 68.86; joint net value is
AUD 37,879.86. The Q24 ranker's small July development advantage did not
transfer. H=1/H=12 signed proxies are much more negative than the full-week
differences; H=24 is closer but still not a reliable magnitude.

This is 1/8 blocks, one market week with synthetic activation paths. Keep the
panel descriptive, complete blocks 2–8 only as their activity days close, do not
promote a selector from this block, and keep August 2025 sealed. See the
[replication report](../reports/mechanism_replication/README.md).

## V6 economic-consistency audit — 2026-10-29

Reconstructed a passive-solar benchmark and waterfall for 111 existing
trajectories. Block-1 joint MPC earned AUD 37,879.88 versus AUD 55,205.62
passive, a −AUD 17,325.74 gap. The waterfall is battery trade −AUD 5,725.91,
curtailment −AUD 11,280.60, reserve activation +AUD 126.11, capacity +AUD 8.19,
wear −AUD 957.27 and terminal +AUD 503.73.

Of 221.09 MWh curtailed, 132.93 MWh is connection headroom and 88.16 MWh is
additional planned curtailment worth AUD 4,948.70 at actual prices. 84.95 MWh
of the additional curtailment occurs at forecast-negative/actual-positive price
intervals; price-forecast MAE is 28.18 AUD/MWh versus solar 0.82 MW. October is
the only negative passive-gap period; July and seasonal weeks are positive.

This is a post-hoc diagnostic, not a policy result: passive solar is a
benchmark, extra-curtailment value is not guaranteed profit, and the forecast
association is not causal. The eight-block replication remains frozen at 1/8;
a feedback-curtailment model would be a new control-information experiment. See
the [audit report](../reports/economic_consistency/README.md).

## V7 control timing and solar availability — 2026-10-29

Added a separately versioned fixed-action counterfactual. Contract B (minimum
realized connection headroom) recovers AUD 4,948.70 and removes 88.16 MWh on
block 1, or 28.6% of the −AUD 17,325.74 passive gap, leaving −AUD 12,377.07.
Forecast-sign C recovers only AUD 232.03; hindsight actual-sign D equals B on the
all-positive week. B can lose in negative-price periods; C/D are not deployable.
The remaining gap is battery trade, headroom curtailment, wear and inventory.

The AEMO `REGIONSUM` probe finds NSW1 UIGF mean 1,541.37 MW versus a 4.46 MW
scaled plant proxy, correlation 0.850, variable plant/UIGF ratio. UIGF is
regional, not unit-level NYGAN1 availability; no UIGF-based controller was run.
A unit-level availability feed or explicit nameplate/share model is required for
a second solar experiment.

The eight-block replication remains frozen at 1/8; V6 correction and V7 artifacts
are separate. See the [control-timing report](../reports/control_timing/README.md).
