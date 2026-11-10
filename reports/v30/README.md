# V30: Certified Advantage Bid Shielding — a negative result, and why

**Status:** V30 report. Implements the V30 prototype proposed in v25: a
baseline-relative, contamination-weighted advantage score that synthesizes a bid
and keeps the scalar baseline as an explicit option. It is evaluated on the same
frozen panels as V26–V29. **The method fails.** The name “certified” is a
project label; the implemented score is an economic mixture, **not** a
mathematical lower bound or safety certificate. The failure is informative: it
locates exactly where a causal, baseline-relative certificate loses its
protection value.

## 1. What was built

For a battery state and horizon, the controller compares the scalar-reserve
baseline b with candidate reserve ladders c on the same 48 trailing scenarios.

- **LP advantage.** D_s = V_s(c) − V_s(b), with V_s the scenario-LP value
  (cash plus hypograph continuation) under each candidate's own optimal bid.
- **Option advantage.** A candidate's post-interval energy E'_s in each scenario
  determines the revenue a spike episode could extract: `min(P·T, η_d·E')·(p* − w)`,
  with p* = 15,000 AUD/MWh.
- **Robust advantage score.** The implemented score is
  `A = (1−ε)·mean(D_LP) + ε·mean(D_option)`. This is an economic mixture of two
  different functions, not the infimum of one return over a contamination set;
  it is not a lower bound on the counterfactual advantage.
- **Choice.** The candidate with the largest positive A; otherwise the baseline.

Every parameter is predeclared from the 2021–2025 catalog, not tuned on outcomes:

| Parameter | Value | Source |
|---|---|---|
| Spike price p* | 15,000 AUD/MWh | the 15k reserve tier |
| Spike episode length T | max(61.5 min, longest trailing severe run) | catalog P90 duration, made causal |
| Contamination ε | max(1.07×10⁻³, trailing severe fraction) | catalog ≥5k rate, made causal |

The LP is unchanged. The option evaluator reproduces the scenario LP's own
values exactly (maximum absolute difference 0.0 across 52 scenarios), so the
advantage is computed with the same formulas as the bid.

## 2. Results

Interval-level evaluation on 41 events (`reports/v30/v30_cabs_returns.csv`):

| Panel | n | CABS (robust) | CABS (mean ablation) | Fixed 4/4/4/0 | Scalar | CABS − scalar | CABS wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| NSW1 test | 14 | 8,669 | 8,233 | 13,194 | 11,672 | −3,004 | 10 / 14 |
| NSW1 validation | 10 | 29,215 | 26,262 | 48,641 | 63,167 | −33,952 | 7 / 10 |
| SA1 test | 8 | 13,736 | 13,422 | 30,338 | 59,352 | −45,616 | 4 / 8 |
| SA1 validation | 9 | 53,898 | 45,569 | 85,429 | 119,048 | −65,150 | 2 / 9 |
| **All** | **41** | | | | | **−32,509** | **23 / 41** |

The robust correction helps relative to the empirical-mean ablation (+2,758
AUD/event on average over the 41 events), but the controller is far below the scalar and the fixed
shield. Its largest losses are on onset events: SA1 2026-01-26 (−270,123 vs
scalar), SA1 2024-07-28 (−175,368), NSW1 2024-05 (−156,383), SA1 2025-06-26
(−143,265), and NSW1 2024-08 (−113,586). It wins on many calm events. The net
is negative because the wins are small and the losses are large.

## 3. Why it fails: onsets begin from calm states

A certificate built on causal history can only protect against onsets that the
history can see. The 2021–2025 NSW1 catalog measures how much it can see
(`reports/v30/v30_onset_hazard.json`, calm intervals only, onset = a severe
interval within 2 hours):

| Trailing 24 h severe fraction | Warning intervals | Warning onset rate (2 h) | Unique onsets | Unique-onset share |
|---|---:|---:|---:|---:|
| 0 | 474,327 | **0.44%** | 87 | **58.8%** |
| (0, 1%] | 21,534 | 2.59% | 27 | 18.2% |
| (1%, 5%] | 9,872 | 6.27% | 29 | 19.6% |
| (5%, 20%] | 1,595 | 8.28% | 5 | 3.4% |
| (20%, 100%] | 137 | 0.73% | 0 | 0.0% |

The warning base rate is 0.67%; 61.4% of warning observations come from the
zero-severity bin. **58.8% of the 148 distinct catalog onsets** begin from a
zero-severity trailing day, where the hazard is below the base rate. A causal
rule that abstains from protection in calm states gives up protection exactly
where most unique onsets arrive. The 2024-05 event is such an onset:
its trailing day was calm, so the option term correctly sees no state-specific
risk, and the controller abstains into the mild-reserve bid.

The option term also saturates. A battery holding E MWh can deliver at most
P·T·η⁻¹ over a spike episode; at P = 5 MW and T ≈ 1 h this exceeds the energy
held whenever E ≥ 5.4 MWh. The scalar's reserve works by holding energy above
that level through the sustained scarcity that follows an onset, which a
one-hour episode does not represent. The episode length must be conditioned on
the regime, which the trailing window cannot supply at onset.

## 4. What this implies (accounting, not a theorem)

Let a causal abstention rule protect only when the trailing history is severe.
It can recover at most the 41.2% of onsets with nonzero trailing severity, and
only at the hazard it observes there. The remaining 61% of onsets are
unprotected by construction. Any abstention rule that conditions only on the
past therefore trades a small, observable gain in calm states against an
unobservable loss at zero-severity onsets. Constant protection pays the
insurance premium everywhere; abstention can only be justified if the
zero-severity onset hazard is shown to be small relative to the premium. In the
catalog, the scalar's premium is recovered on the 2024-05 type of event, which is
exactly what CABS gives up.

This is an accounting argument from the hazard table and the onset composition.
It is a heuristic necessary condition, not a proof: it assumes the 61% onset
share is representative of the policy-relevant onsets, and it does not model
how a protected state changes later prices.

## 5. The reserve-dual step test is withdrawn

The first V30 note claimed that a state-only value contributes a common
marginal to every active band, so a nonconstant reserve-dual step would rule out
representation. **That is false for the implemented LP.** The continuation term
in the band derivative is weighted by the clearing mask \(M_{sb}\):

\[
rac{\partial J}{\partial q_b}
=
\Delta t\sum_s w_s M_{sb}
\left[(\pi_s-w)-rac{V'(E'_s)}{\eta_d}
ight].
\]

Bands with different clearing sets therefore have different effective
continuation costs even under a state-only value. The 1,836-state step-range
test measured the wrong object; its zero result is not evidence that the
critic–shield difference is global or temporal.

The correct question is an inverse-optimization feasibility problem: does there
exist a concave \(V\) for which the shielded bid is optimal in the unshielded
LP? V31/V32 test this exactly on small scenario LPs. After fixing a concavity
indexing bug, a one-sided test produced an apparent 650 vs −20.58
counterexample; that pair is not jointly shield-realizable. The correct
two-sided test finds **0 genuine gaps in 22,734 shield-realizable pairs**,
including bounded marginal-value classes. The V30 step test remains withdrawn;
the structural-shielding branch is closed. V30 therefore establishes the CABS
failure and the onset mechanism, not a representation theorem.

## 6. Consequences for the research programme## 6. Consequences for the research programme

1. **The scalar fallback is not a safety guarantee.** This is the point raised in
   the V25 review, and CABS tests it directly: with the baseline as an explicit
   option, the model-relative rule still averages 32,509 AUD/event below the
   scalar it could have kept (mean CABS 24,597 vs scalar 57,106 over 41 events).
2. **A certificate needs a predictive onset model or a non-causal regime
   signal, not only trailing history.** Trailing severity is informative (20×
   hazard ratio) but does not cover most onsets. A state-conditional model
   trained on the full price process would be the next step, and it would have
   to be validated on onsets, not on calm-state accuracy.
3. **The correct default is constant protection, with any abstention reserved for
   states where the hazard is demonstrably low.** This recovers the strongest
   empirical result in the programme (4-hour NSW1 protection at +1,522 AUD/event
   relative to scalar), and it is consistent with V26's finding that learned
   continuation values under-protect.

## 7. Corrections to the V29 metrics

Two V29 statements are withdrawn or corrected:

- The sign-consistency "cap at 0.500" was a tie-counting artifact. Corrected
  consistency among informative events is **0.667 at size 6 and 0.500 at size 8**,
  with identifiable fractions 0.833 and 0.625. The rank-stability result (negative)
  is a separate computation and stands.
- The claim that the SA1 result was "safe" because the scalar is an option is
  refuted by CABS: an option is not a guarantee.

## 8. Files

- `reports/v30/v30_cabs_returns.csv` — final CABS, ablation, fixed and scalar
  returns on 41 events.
- `reports/v30/v30_cabs_choices.csv` — interval-level CABS choice counts.
- `reports/v30/v30_cabs_empirical_v1_*` — first run (empirical advantage only).
- `reports/v30/v30_cabs_v2_prior_returns.csv` — second run (option term with the
  inverter-power cap; robust and mean identical, option saturated).
- `reports/v30/v30_onset_hazard.{csv,json}` — onset composition and hazard table.
- `reports/v30/figures/` — CABS-vs-scalar and onset-hazard figures.
- `scripts/v30_cabs_run.py`, `scripts/v30_onset_hazard.py`,
  `scripts/v25_common.py` (`_cabs_bid`, `_cabs_post_energy`, `_cabs_option_value`).
