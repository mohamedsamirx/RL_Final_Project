# V29: decision-identifiable shielding at scale — equivalence, duration, region

**Status:** V29 report. Executes the V28 priority list end to end: the full
210-ladder behavioral-equivalence matrix, battery durations 10/20/40 MWh,
an SA1 out-of-region replication, sign/rank-stability event objectives, and CI.

The headline is a boundary result:

> The protective-ladder benefit is **context-dependent**. It survives at 4-hour
> NSW1 duration, changes sign at 2 hours, reverses at 8 hours, and does not
> transfer to SA1. The exact ladder is not identified; even the protection
> decision is not universal. A safe protocol must include the scalar fallback.

## 1. Full 210-ladder behavioral equivalence

All 210 predeclared ladders were run with bid-vector recording on the two most
separating events.

| Event | Behavioral classes (of 210) | Largest class |
|---|---:|---:|
| 2024-05 high-opportunity | **210** | 1 |
| January 2026 | **155** | **10** |

On 2024-05 every ladder produces a distinct bid sequence: all four reserve
thresholds are decision-relevant. On January 2026, 55 ladders collapse into
equivalence classes; the largest class is ten ladders
`12/12/{0,2,4,6}/{0,2,4,6}` with identical bids. On that event, only the 350 and
1500 reserves bind; the 5000/15000 reserves above 6 MWh are behaviorally
irrelevant.

This is the cleanest statement of the problem: **the event determines which
parameters are decision-relevant.** A validation event that separates all
parameters (2024-05) can distinguish ladders that are equivalent on the target
event (January 2026), and vice versa. Exact-parameter identification is not a
well-posed goal without specifying the target event class.

## 2. Battery duration: the optimal ladder flips

Reserves and the scalar were scaled by `capacity/20`, preserving the protected
fraction of capacity; the hand value scales linearly with capacity.

| Capacity | Selected ladder | Test mean | Gain vs scalar | Best ladder | Best test mean | Best gain |
|---:|---|---:|---:|---|---:|---:|
| 10 MWh (2 h) | mild | 7,565 | **−3,489** | 12/8/4/0 | 11,421 | +367 |
| 20 MWh (4 h) | 6/6/6/2 | 12,942 | +1,269 | 4/4/4/0 | 13,194 | +1,522 |
| 40 MWh (8 h) | 12/8/4/0 | 14,259 | +1,490 | mild | 15,652 | +2,883 |

The selection rule is **not duration-robust**. At 2 hours it picks the worst
ladder (mild, −3,489 vs scalar), while heavy protection is best (+367 at
12/8/4/0). At 8 hours it picks the worst ladder among the five (12/8/4/0,
+1,490) while mild is best (+2,883). At 4 hours the V28 result holds (4/4/4/0,
+1,522).

The 4-hour, 20 MWh result is therefore a **local** result, not a universal
storage law. The direction of the protection benefit depends on the
duration/power ratio and on how the reserve ladder is scaled. A duration-aware
policy class or a re-tuned ladder per duration is required.

## 3. SA1 out-of-region replication

Nine SA1 validation windows (2024-02 to 2025-06) and eight SA1 test windows
(2026-01 to 2026-07) were built from the same AEMO archives. The 14-ladder pool
is the NSW1 pool, so this is a transfer test, not a region-specific design.

Two protocols were evaluated:

| Protocol | Selected | Test mean | Gain vs scalar |
|---|---|---:|---:|
| scalar in candidate set | scalar | 59,352 | 0 |
| ladder-only (V28 rule) | 4/4/4/0 | 30,338 | **−29,014** |

The scalar dominates every NSW1 ladder on the SA1 test panel; the best ladder
(12/8/4/0) earns 48,763, still **−10,590** below scalar. The ladder-only
validation ranking has **no information** about the SA1 test ranking:
Spearman ρ≈−0.007 (p=0.982).

This is a clean external-validity failure. The selection rule is **safe** when
the scalar is included as a candidate — it chooses scalar — but the protective
ladder class does not transfer across regions. Region-specific validation and
ladder design are required; the scalar fallback is not optional.

## 4. Decision-aware event objectives beyond max-min

Sign-consistency and rank-stability objectives were added to the V28 DASS
comparison on the ten NSW1 events.

- After correcting for ties, the maximum minimum pairwise sign consistency
  among informative events is **0.667** at size 6 and **0.500** at size 8;
  the identifiable fraction is 0.833 and 0.625. The earlier "0.500 cap" was a
  tie-counting artifact.
- The maximum minimum rank correlation between events is **−0.387** at size 6
  and **−0.646** at size 8. The event rankings are actively anti-correlated.
- The best sign-consistency subset selects 4/4/4/0 (13,194) at both sizes; the
  rank-stability subset selects mild (11,215) at size 6 and 4/4/4/0 at size 8.

No event-selection objective beats the coverage-matched random or chronological
baselines from V28. The validation events do not just lack the target event;
they **disagree** about the ranking. This is a stronger negative result than
the DASS saturation alone.

## 5. CI and reproducibility

- `.github/workflows/tests.yml` runs the data-free artifact tests
  (`tests/test_v27.py`, `tests/test_v28.py`) and verifies every SHA256 in the
  provenance manifest.
- `scripts/verify_manifest.py` checks all 126+ artifacts.
- The data-dependent controller tests remain local because the market windows
  are gitignored; this is documented in the V29 report.

## 6. What V29 establishes

1. **Behavioral equivalence is event-dependent.** 210 classes on 2024-05, 155
   on January 2026; the largest class has 10 ladders. Exact-parameter selection
   is not well-posed without the target event class.
2. **The protection benefit is duration-dependent.** At 2 hours the selection
   rule loses 3,489 AUD/event; at 8 hours it leaves 1,393 AUD/event on the table
   versus the best mild ladder. The 4-hour result is local.
3. **The protection benefit is region-dependent.** On SA1 the scalar dominates
   every NSW1 ladder; the ladder-only protocol loses 29,014 AUD/event. The
   selection rule is safe only because it can choose scalar when scalar is in
   the candidate set.
4. **Event selection cannot repair a missing or contradictory target.** Sign
   corrected consistency is 0.667 (size 6) and 0.5 (size 8); the earlier 0.5 cap was a tie-counting artifact, and rank stability is negative. DASS/coverage
   heuristics do not beat random or chronological designs.
5. **The correct object is a context-conditioned policy class plus a scalar
   fallback**, not a unique ladder.

## 7. V30 plan

1. **Duration-conditioned shield class.** Re-tune the hand value and ladder
   grid for 10/20/40 MWh, and pre-register a duration-aware selection rule that
   can choose scalar. Test whether the 4-hour protection result is a
   duration-interaction or a scaling artifact.
2. **Region-specific SA1/QLD1 ladder class.** Build a region-specific event
   catalog and ladder grid; do not transfer NSW1 reserves.
3. **Scalar fallback as a first-class action.** The SA1 result shows the
   fallback is essential. Estimate the cost of the fallback and the conditions
   under which it is selected.
4. **Pre-register the multi-asset protocol.** Freeze the duration/region
   conditioning and the scalar fallback before the next prospective window.
5. **Behavioral-class selection.** Use the equivalence classes, not raw
   parameter vectors, as the candidate set; test whether class-level selection
   is more stable than ladder-level selection.
6. **December 2026 prospective run.** Execute `scripts/v27_future_window.py`
   when the window publishes; report the 4/4/4/0, 6/4/2/0, 2/2/1/0, 6/2/2/2,
   6/6/6/2 and 12/8/4/0 controllers.

## 8. Files

- `reports/v29/v29_equivalence_full.json` — 210-ladder classes.
- `reports/v29/v29_duration_selection.csv` — duration results.
- `reports/v29/v29_sa1_selection.json` — SA1 transfer result.
- `reports/v29/v29_objective_summary.csv` — sign/rank objectives.
- `reports/v29/figures/` — duration and equivalence figures.
- `scripts/v29_*.py` — builders and experiments.
- `.github/workflows/tests.yml` — CI.
