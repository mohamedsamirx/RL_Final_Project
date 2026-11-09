# V25.3: severe-validation shield, multi-seed critics, and DC-PCIS

**Question.** Does a price-contingent shield selected on a pre-cutoff
validation block that contains a severe >15,000 AUD/MWh spike generalize
better than the V25.2 shield selected on a moderate block? Does a multi-seed
critic ensemble improve the learned shield? And does a dual-calibrated
feedback rule, using the actual LP reserve-row dual and the ensemble
uncertainty, improve the frontier over a static shield?

**Status.** Reused-period chronological evaluation. All parameters are selected
before 2025-11-01. The test panel is the same 14 post-cutoff windows as V25.2.
No genuinely fresh post-2026-11-07 data is available: the AEMO archive returns
404 for 2026-11-08 and 2026-11-09, while 2026-11-07 exists. The failed
acquisition attempts are recorded in `fresh_acquisition.json`.

**Bottom line.** Selecting the hand shield on a severe pre-cutoff block fixes
the V25.2 null result: the continuous ladder earns +1,567 AUD per event over
the tuned scalar (exact p = 0.008; Holm-adjusted p = 0.133 across 18
controllers). The ten-critic ensemble still prefers the mild 2/2/1/0 ladder and
loses 1,637 AUD per event to the hand ladder. The dual-calibrated shield is
measurable but operationally inert: only 25 of 2,304 scheduled recalibrations
move the ladder, and the full rule is 49 AUD per event *worse* than the static
shield. The severe-validation gain comes from the hand-designed shield, not
from learning or from dual feedback.

**Causal correction (V26).** The V25.3 DC layer originally used the realized
current-interval price in the price-only reference and the no-relaxation
override. That signal is noncausal. V26 replaces it with the previous published
price plus a trailing one-hour scarcity signal and adds a future-price
invariance test. The V25.3 test panel was rerun with the causal signal: the full
rule remains 49 AUD per event below static, the dual-only arm is +20, and the
price-only arm is +19 with a better worst event. The V25.3 DC *tuning* artifact
is the original noncausal run; V26 retunes causally and is the authoritative DC
result.

## 1. Protocol

| Role | Windows | Use |
|---|---|---|
| Train | Jan, Apr 2025 | hand value, scalar, quantile, fixed; ladder ranking; critic training |
| Baseline validation | Jun, Jul 2025 | hand value, scalar, quantile, fixed |
| Shield validation | **Feb**, Oct 2025 | discrete, continuous, multi-seed learned, ensemble and DC-PCIS selection |
| Test | 14 windows from 2025-11-01 | frozen evaluation |

February 2025 contains multiple >15,000 AUD/MWh intervals and is the severe
shield-validation block. It is **excluded** from critic training and from
baseline hyperparameter selection. The V25.2 moderate shield validation
(Sep/Oct) selected a very mild ladder; V25.3 tests whether a severe validation
block closes the January/October stress gap.

### Fresh-data attempt

`fresh_acquisition.json` records the exact URLs and statuses. The latest
available archive is 2026-11-07. V25.3 does **not** claim a post-freeze blind
holdout.

### Exposure ledger

`v25_3_exposure_ledger.csv` records the V25.3 role and prior project exposure
for every event. The test windows are reused, not project-level blind.

## 2. Multi-seed critics

Ten critics are trained on real January/April 2025 data only, with different
seeds (42–51), 30 epochs, no synthetic stress days. Training-file hashes are in
`checkpoints/critic_seed_*_metadata.json`; checkpoint hashes, the split hash and
the candidate-pool hash are in `v25_3_manifest.json`.

- Five seeds (42–46) select and test per-seed learned shields.
- All ten form the ensemble critic and the ensemble uncertainty estimate
  \(\sigma_k\), used by DC-PCIS.
- The V19 checkpoint appears only as an exposed prior baseline.

All five per-seed selections choose the mild 2/2/1/0 ladder; their Feb/Oct
validation scores range from 14,409 to 14,859 AUD. The ten-critic ensemble also
chooses 2/2/1/0 (14,396 AUD). The hand continuous 6/4/2/0 ladder is not selected
by the learned critics, even though it is the hand-value shield-validation
winner. This is the central V25.3 multi-seed result: the severe validation
changes the hand-value ladder but not the learned critic's preference.

## 3. Tuning

The severe-validation protocol selected:

| Parameter | Value |
|---|---|
| Hand value | base 110, scarcity 40 |
| Scalar reserve | 16 MWh |
| Discrete ladder | 2 / 2 / 1 / 0 MWh |
| Continuous-parameter ladder | **6 / 4 / 2 / 0 MWh** |
| Quantile shield | trailing q95 → 9 MWh; otherwise 0 MWh |
| Fixed threshold | charge 50, ordinary 500, spike 1,500 AUD/MWh |

The continuous ladder is materially more protective than V25.2's
2.73/2.61/2.22/0.51 MWh. On the severe validation block it earns 7,586 AUD in
February and 17,921 in October; the V25.2 curve earned 4,910 in February and
18,398 in October. The severe block buys February protection at a small
October cost.

The learned critics do **not** follow the hand value to the protective ladder:
all five per-seed selections and the ten-critic ensemble select the mild
2/2/1/0 ladder. In the repaired ensemble pool, the mild ladder scores 14,396 on
Feb/Oct, the hand protective 6/4/2/0 ladder 13,831, and the candidate-pool
consensus 7.15/5.14/3.50/1.78 ladder 13,391. The severe block changes the
hand-value ladder but not the learned critic's preference. The test panel
decides whether that preference is a calm-period advantage or a stress-period
failure.

## 4. Controllers

| Controller | Learning/fitted layer | Control layer |
|---|---|---|
| Tuned scalar | hand value | scenario LP + one row |
| Discrete / continuous ladder | hand value | scenario LP + four rows |
| Quantile shield | causal trailing quantile | scenario LP + time-varying scalar row |
| Fixed-threshold rule | none | fixed price thresholds + carve-out |
| Learned seed 42–46 | one pre-cutoff critic per seed | scenario LP + selected four-row ladder |
| Learned ensemble | ten-critic mean | scenario LP + ensemble-validation ladder |
| Static ensemble shield | ten-critic mean | scenario LP + baseline ladder, no update |
| DC-PCIS full | ten-critic mean + ensemble std | scenario LP + dual/risk feedback + trust region |
| DC-PCIS dual-only | ten-critic mean | scenario LP + dual feedback, \(\kappa=0\) |
| DC-PCIS price-only | ten-critic mean + ensemble std | scenario LP + price-opportunity feedback |
| Prior V24 curve / prior critic | prior V19 or hand value | exposed prior baselines |

## 5. DC-PCIS rule

The DC baseline is the V25.3 continuous ladder with a 0.25 MWh floor at the
15,000 AUD/MWh threshold, so the highest reserve row exists and can be
calibrated. The static continuous controller remains at 0 MWh at that
threshold; the difference is negligible.

The full method uses the full-LP reserve-row dual \(\pi_k\) and the ensemble
risk premium only:

\[
g_k=\kappa\sigma_k-\pi_k-\gamma(R_k-R^0_k),
\qquad
R^{n+1}=P_C\!\left(R^n+\eta\,\Delta R\tanh(g_k/\varsigma)\right).
\]

The critic mean enters through the LP dual; comparing the full-LP dual with
\(\lambda+\kappa\sigma\) would double-count \(\lambda\). The price-only ablation
uses the mean and compares \(\lambda+\kappa\sigma\) with the current price
opportunity. The update is gated to binding, above-floor, power-unconstrained
reserve rows, recalibrates hourly (the predeclared operating cadence; the 24 h
arm is a frequency ablation), and never relaxes protection during a
>5,000 AUD/MWh interval. A trust region caps the deviation from the validated
baseline.

Full derivation: `docs/v25_3_dc_pcis.md`.

### DC-PCIS calibration result (Feb/Oct 2025 shield validation)

| Method | Cadence | Validation mean | Validation min | Validation score |
|---|---:|---:|---:|---:|
| Static ensemble shield | — | 12,058 | 7,091 | 13,831 |
| DC-PCIS full (κ=2, η=1, step 0.75, γ=20) | 1 h | 12,010 | 7,285 | 13,831 |
| DC-PCIS dual-only (κ=0) | 1 h | 12,104 | 7,068 | 13,871 |
| DC-PCIS price-only (κ=0) | 1 h | 12,207 | 7,326 | 14,039 |

The full dual-plus-risk method **ties** the static shield on the validation score
(13,830.96 vs 13,830.56 AUD) while improving the worst event by 194 AUD at a
48 AUD mean cost. That is a small frontier shift, not dominance. The dual-only
arm is approximately static, and the price-opportunity arm is the only one that
improves both mean and minimum.

The 24 h configurations are a no-op: every dual row ties the static score
exactly. Under the power-unconstrained gate no reserve row is active at the
daily sampling times, so the ladder never moves. This is the identification
failure the theory note predicts, and it is why hourly recalibration is the
predeclared operating cadence while the 24 h arm is a frequency ablation.

## 6. Results

### Main event-level result

| Controller | Stress total | Calm total | Event mean | Event min | Day mean | Infeasible |
|---|---:|---:|---:|---:|---:|---:|
| Tuned scalar (R=16) | 143,999 | 6,144 | 11,083 | 256 | 1,524 | 0 |
| V25.3 continuous ladder | **151,726** | 12,740 | **12,650** | 256 | 1,770 | 0 |
| V25.3 discrete ladder | 122,503 | 14,631 | 10,855 | 256 | 1,511 | 0 |
| Quantile shield | 79,517 | 15,512 | 7,923 | 256 | 1,083 | 0 |
| Fixed-threshold rule | 150,000 | 2,839 | 11,090 | 253 | 1,515 | 0 |
| Learned ensemble + shield | 117,786 | 18,845 | 11,013 | 453 | 1,636 | 0 |
| Learned seeds 42–46 (mean ± SD) | 120,004 ± 3,960 | 20,338 ± 1,515 | 11,305 ± 406 | 244–896 | 1,680 | 0 |
| DC static ensemble | 147,880 | 15,707 | 12,694 | 401 | 1,874 | 0 |
| DC-PCIS full | 147,744 | 15,525 | 12,644 | 379 | 1,865 | 0 |
| DC-PCIS dual-only | 147,942 | 15,739 | 12,714 | 402 | 1,877 | 0 |
| DC-PCIS price-only | 148,021 | 15,748 | 12,713 | 449 | 1,877 | 0 |
| Prior V24 curve (exposed) | 151,961 | 12,061 | 12,561 | 256 | 1,756 | 0 |

### Severe-validation hypothesis

The severe block closes most of the validation gap. The V25.2 curve
(2.73/2.61/2.22/0.51 MWh) earns 4,910 AUD in February and 18,398 in October
(score 12,882). The V25.3 ladder (6/4/2/0 MWh) earns 7,586 in February and
17,921 in October (score 14,650): +2,676 AUD in the severe event for −477 AUD
in the moderate event. The learned critics do not follow this shift.

The test panel decides whether the hand ladder's February protection survives
on the post-cutoff stress windows, and whether the learned critics' mild
preference is a calm-period advantage or a stress-period failure.

On the frozen panel, the continuous ladder earns **+1,567 AUD** per event over
the tuned scalar (78.6% of events; exact paired sign-flip p = 0.008; event
bootstrap CI [591, 2,629]; day-cluster CI [56, 457]). The gain is broad rather
than a single-event artifact: +6,028 AUD in November 2025, +4,409 in October
2026 stress, +3,768 in December 2025 stress, +2,190 in December calm and
+1,650 in July 2026. The one large loss is January 2026 (−1,863), the window
that the exposed V24 curve was selected on. The ladder does not maximize spike
capture (197,358 AUD versus 201,085 for the scalar); its advantage comes from
ordinary and moderate-stress windows while preserving most spike revenue.

The 18-controller Holm correction gives an adjusted p of 0.133 for the
continuous ladder, so the result is significant under the predeclared primary
contrast but not family-wise at the 18-controller level. The exposed prior V24
curve remains the only controller with a Holm-significant event-mean gain
(+1,478 AUD, adjusted p = 0.009); that curve was selected on January 2026 and
is not a clean comparator.

### Multi-seed learned shield

All five critics select the same mild 2/2/1/0 ladder. Their Feb/Oct validation
scores are 14,409 (seed 42), 14,709 (43), 14,614 (44), 14,697 (45) and 14,859
(46) AUD; the ten-critic ensemble scores 14,396.

On the test panel the seed-mean event revenue is **11,305 ± 406 AUD**, with a
stress total of 120,004 ± 3,960 and a calm total of 20,338 ± 1,515. The best
single seed (44, 11,740) is still 910 AUD below the hand continuous ladder, and
the ensemble (11,013) is 1,637 AUD below it. The seed spread is small (406 AUD)
relative to the gap to the hand ladder, so this is not seed noise: the learned
critic systematically prefers too little protection.

The failure is concentrated in the two largest stress windows. The ensemble
earns 20,750 AUD less than the scalar in January 2026 and 12,864 less in
October 2026 stress; it compensates only partially in calm and moderate
windows. The learned critic's low reserve is a stress-period failure, not a
calm-period advantage. This is the opposite of the V25.2 learned-shield result,
where the critic's mild preference was mostly harmless because the validation
block was mild; the severe validation exposes it.

### DC-PCIS ablations

| Contrast | Validation reading | Test reading |
|---|---|---|
| Full vs static | score tie (13,831 vs 13,831); +194 AUD worst event, −48 AUD mean | **−49 AUD** event mean, 95% CI [−101, −9], exact p = 0.047 |
| Full vs dual-only | full + risk premium is 40 AUD below dual-only on score | −71 AUD, CI [−155, −11], p = 0.047 |
| Full vs price-only | price-only is 208 AUD above full on score and 42 AUD above on the worst event | −68 AUD, CI [−128, −20], p = 0.031 |
| Full vs continuous | different value model | −6 AUD, CI [−791, +858], p = 0.99 |
| 24 h vs 1 h | 24 h is a no-op; every daily configuration equals static | not tested; the gate is inactive |

The dual-calibrated rule is operationally inert. Across the 14 test windows,
the full controller schedules 2,304 hourly recalibrations but only **26** of
them (1.09% of scheduled recalibrations; 0.090% of intervals) change the
ladder; the mean effective change is 0.21 MWh. The dual-only arm moves on 13
updates, the price-only arm on 17. The mean dual
reference at scheduled updates is 3.9 AUD/MWh against a mean risk premium of
41.9 AUD/MWh, so the gap is almost always positive, but the binding,
above-floor, power-unconstrained gate blocks the update.

The static shield, not the feedback rule, carries the performance. The DC
variants also cycle about twice as much as the hand ladder (3.1 vs 1.5
equivalent full cycles) because they use the ten-critic ensemble value.

The test section reports paired event sign-flip tests, day-cluster bootstrap
intervals and the Holm-adjusted family.

See `v25_3_tables.md`, `v25_3_event_summary.csv`, `v25_3_paired_daily.csv`,
`v25_3_dc_tuning.csv`, `v25_3_dc_diagnostics.json` and `figures/`.

## 7. Limits

- The test panel is reused; no post-2026-11-07 data is available.
- The ensemble standard deviation is an epistemic heuristic, not a calibrated
  probability.
- DC-PCIS is a local tracking calibration, not a globally optimal algorithm.
- The dual signal is unidentified on most intervals: the reserve row is often
  slack, below the floor, or power-limited. The 24 h arm never activates, the
  hourly full rule only ties the static shield on validation score and is 49
  AUD per event worse on the test panel, and only 25 of 2,304 scheduled
  recalibrations change the ladder.
- The critics are trained on a concatenation of the full January and April 2025
  files. The first 288 April rows use January prices as their trailing 24 h
  window; this is a stale-feature boundary, not future leakage.
- The severe shield validation has one severe event (February) plus one
  moderate event (October); it is not a full stress distribution.
- The simulator remains a price-taking BDU proxy.

## 8. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v25_3_train_critic.py --seeds 42 43 44 45 46 47 48 49 50 51 --epochs 30
PYTHONPATH=src:scripts python scripts/v25_3_tune.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_fix_ensemble.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_patch_seed_scores.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_dc_tune.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_test.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_dc_analysis.py
PYTHONPATH=src:scripts python scripts/report_v25_3.py
PYTHONPATH=src:scripts python scripts/v25_3_manifest.py
PYTHONPATH=src:scripts python -m pytest -q tests/test_v25_3.py
```
