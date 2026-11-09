# V28: Decision-identifiable shielding, corrected bounds and the limits of event selection

**Status:** V28 report. Corrects the two invalid V27 lower bounds, strengthens
the independent validation block to ten events, tests normalization and
behavioral equivalence, and evaluates a decision-aware event-selection
prototype (DASS). The headline is deliberately narrow: **protection is
identified; the exact ladder is not, and event selection from the existing
catalog cannot manufacture the missing test event.**

## 1. P0 correction: the V27 lower bounds

The V27 note contained two invalid claims. Both are withdrawn.

### 1.1 The deterministic two-ladder bound

The old claim was: for two ladders with test separation \(\Delta\), any
deterministic selector has worst-case regret at least \(\Delta\). This is false
on a realized pair. If the selector chooses the better ladder, its regret is
zero. The V27 January-2026 example makes the error explicit: choosing 6/4/2/0
gives regret zero on that event, not 40,261 AUD.

The valid statement is a **two-point minimax bound over constructed worlds**.
Let \(P_0,P_1\) be two distributions with

\[
G_0(\ell_0)-G_0(\ell_1)=\Delta_0>0,
\qquad
G_1(\ell_1)-G_1(\ell_0)=\Delta_1>0.
\]

For any selector based on \(n\) validation events,

\[
\max_{h\in\{0,1\}}
\mathbb E_{P_h}[r(\hat\ell,\omega)]
\ge
\frac{\Delta_0\Delta_1}{\Delta_0+\Delta_1}
\left(1-\mathrm{TV}(P_0^n,P_1^n)\right)
\ge
\frac{\min(\Delta_0,\Delta_1)}{2}
\left(1-\mathrm{TV}(P_0^n,P_1^n)\right).
\]

The proof is the standard Le Cam argument: under \(P_0\), choosing \(\ell_1\)
costs \(\Delta_0\); under \(P_1\), choosing \(\ell_0\) costs \(\Delta_1\); the
total-variation term bounds how well the validation sample can tell the worlds
apart. The 288/40,261 V27 pair is an **observational-equivalence diagnostic**,
not a lower bound on the paired-minimax rule's regret. The 20,130 AUD claim is
withdrawn.

### 1.2 The rare-regime bound

The old claim used \(B=c=20{,}000\), \(n=3\), \(p=1/14\) and reported 7,857
AUD. It is false because the risky ladder remains better: its expected value is
\((1-p)c-pB=17{,}142.86>0\), so a selector that always chooses it has zero
regret in both worlds.

The corrected condition is **\(pB>(1-p)c\)**. When it holds,

\[
\Delta_1=pB-(1-p)c,
\qquad
\mathrm{TV}(P_0^n,P_1^n)=1-(1-p)^n,
\]

and the bound is
\(\frac{\min(c,\Delta_1)}{2}(1-\mathrm{TV})\). At \(B=c=20{,}000\),
\(p=1/14\) the condition fails and the bound is **zero**. A bound above the
V27 1,432 AUD effect requires \(B\approx311{,}000\), about 15.5 times the
20,000 AUD payoff scale. The rare-regime bound is therefore vacuous at the
V27 scale. The 7,857 AUD number is withdrawn.

### 1.3 What remains valid

- The exact LP reweighting result: only the mild ladder and the near-duplicate
  6/2/2/2 are feasible on the three-event block; 6/4/2/0 is infeasible.
- The two-point **observational** statement: the validation data are consistent
  with both ladders, so no validation-only rule can certify the better one.
- The LP tightening certificate: if the old optimum remains feasible after a
  reserve tightening, the optimal bid is unchanged. This is exact and is the
  basis for behavioral-equivalence checks.
- The event bootstrap, not the Spearman p-value, is the relevant uncertainty
  statement.

## 2. The ten-event independent block

Two clean windows were added to the eight-event block: 2024-02-29 (clustered)
and 2024-08-05 (long high-opportunity). Both predate the V26 hand-value tuning
and the V26 shield validation. The ten events are:

| Event | Type | Scalar revenue (AUD) |
|---|---|---:|
| 2024-01-21 | long moderate | 49,649 |
| 2024-02-29 | clustered | 89,387 |
| 2024-05-08 | long high-opportunity | 160,612 |
| 2024-06-03..10 | calm | 2,355 |
| 2024-08-05 | long high-opportunity | 123,220 |
| 2024-09-29 | single 15k | 10,951 |
| 2024-11-27 | long | 109,537 |
| 2024-12-06 | short cluster | 4,328 |
| 2025-03-15 | clustered | 32,194 |
| 2025-05-13 | long | 49,434 |

On this block, the scalar-normalized mean+min score ranks the 14 pool ladders
at **ρ=0.824** (naive p=0.00029). The event bootstrap is stronger than the
eight-event version: median **0.670**, 5th-95th **0.090-0.916**, positive in
**97.3%** of resamples. The selected ladder is **4/4/4/0**, test **13,194
AUD/event (+1,522 vs scalar)**. The bootstrap selects 4/4/4/0 in **53.7%** of
resamples, 12/8/4/0 in 26.8%, and mild in 5.4%. Leave-one-event-out keeps
4/4/4/0 in **8 of 10** held-out selections; dropping the calm week or the
2024-12 short cluster selects 8/6/4/1 (13,049; +1,377).

The improvement over the eight-event block is real but still retrospective:
the test panel is reused, and the events were built after V26. The ten-event
block is a stronger robustness check, not a confirmatory test.

## 3. Normalization is a target-weighting choice

The 4/4/4/0 selection is not invariant to the event scale. On the ten-event
block:

| Normalization | Selected ladder | Test mean | Gain vs scalar |
|---|---|---:|---:|
| \(G/S\) | 4/4/4/0 | 13,194 | +1,522 |
| \((G-S)/\max(S,1000)\) | 4/4/4/0 | 13,194 | +1,522 |
| \((G-S)/\mathrm{median}(S)\) | 12/8/4/0 | 12,669 | +996 |
| \(\log((G+1)/(|S|+1))\) | 12/8/4/0 | 12,669 | +996 |

The ratio and gain-with-floor rules weight low-revenue events (especially the
2,355 AUD calm week) more heavily; the common median scale and log ratio weight
the high-opportunity events more heavily. The first selects 4/4/4/0, the second
over-protects to 12/8/4/0. Both are protective and both beat the scalar, but
they are not the same policy. **Normalization encodes the target event
mixture.** The exact ladder is identified only after that weighting is
predeclared; the protection level is the robust conclusion.

This is also why the original “eight-window bootstrap selects 4/4/4/0 in 43.6%”
number understates the ten-event stability and overstates the precision of the
eight-event result. The ten-event block improves the selection frequency, but
the normalization dependence remains.

## 4. Behavioral equivalence: revenue equality is not policy equivalence

The top-10 grid ladders were run with bid-vector recording on five events:
January 2026, 2024-05, 2024-06 calm, 2024-11, and 2025-03.

- On **January 2026, 2024-05 and 2024-11**, all ten ladders produce **distinct
  bid vectors**.
- On **2024-06 calm and 2025-03**, the ten collapse into **four equivalence
  classes**.
- 4/4/4/0 and 4/4/0/0 have identical test revenue (13,194.04) but **distinct
  bids on all five events**. Revenue equality is not behavioral equivalence.
- 6/6/6/2 and 6/6/0/0 are identical on the calm week and 2025-03, but distinct
  on January 2026, 2024-05 and 2024-11. Their test revenue differs **only on
  January 2026** (3,722.52 AUD; 265.9 AUD/event over 14 events).

The exact ladder choice is therefore economically meaningful event by event.
It is not identified because the test-relevant differences are concentrated in
one event and the average difference across the test panel is small. The
protection level is robust; the exact split is a near-tie.

## 5. DASS: decision-aware event selection does not beat simple baselines

The DASS prototype selects validation subsets to maximize the minimum pairwise
separation

\[
\min_{(i,j)\in\mathcal P}\ \max_{e\in S}
\frac{|G_i(e)-G_j(e)|}{s_e},
\]

where \(\mathcal P\) is the set of ladders that are separable on at least one
event and \(s_e\) is the scalar revenue. Subsets are constrained to include at
least one calm, one short and one long event.

| Design | Size | Subsets | Mean test | Median test | Top ladder | Top freq. |
|---|---:|---:|---:|---:|---|---:|
| DASS | 6 | 124 | 12,694 | 13,194 | 4/4/4/0 | 68.5% |
| Random + coverage | 6 | 200 | 12,619 | 13,194 | 4/4/4/0 | 65.0% |
| Chronological | 6 | 1 | 13,194 | 13,194 | 4/4/4/0 | 100% |
| Severity-ranked | 6 | 1 | 12,669 | 12,669 | 12/8/4/0 | 100% |
| DASS | 8 | 36 | 13,155 | 13,194 | 4/4/4/0 | 80.6% |
| Random + coverage | 8 | 200 | 13,153 | 13,194 | 4/4/4/0 | 75.5% |
| Chronological | 8 | 1 | 13,194 | 13,194 | 4/4/4/0 | 100% |
| Severity-ranked | 8 | 1 | 12,669 | 12,669 | 12/8/4/0 | 100% |

The max-min separation score saturates: the best subsets all reach the same
0.05996 minimum, and DASS improves the mean test by only **+75 AUD** at size 6
and **+2 AUD** at size 8 over random subsets with the same coverage. The
coverage constraint is doing most of the work. **Decision-aware event selection
does not solve the identification problem**; it cannot create the missing
January-2026 state/price path.

This is a negative result for the DASS algorithm as a selector. It is still a
useful diagnostic: the separation matrix shows which events exercise which
policy differences, and it explains why a validation block can look diverse by
regime labels yet fail to rank the policies.

## 6. What V28 establishes

1. **The invalid V27 bounds are corrected and withdrawn.** The realized
   288/40,261 pair is a non-certification diagnostic, not a universal lower
   bound. The rare-regime bound is vacuous at the V27 payoff scale.
2. **The ten-event independent block is stronger retrospective evidence.**
   ρ=0.824, bootstrap median 0.670, 97.3% positive, 4/4/4/0 selected 53.7%,
   8/10 leave-one-out.
3. **Normalization and event selection are target-weighting choices.**
   Ratio/gain-floor select 4/4/4/0; median-scale/log select 12/8/4/0. DASS does
   not beat random/chronological coverage designs.
4. **The exact ladder is not identified; the protection level is.** The
   top-10 near-ties are behaviorally distinct on the stress events, but their
   test average is nearly flat and one event (January 2026) dominates the
   ranking.
5. **The prospective test remains the only clean test.** The December 2026
   window is pre-registered; the ten-event block and the gain-median
   normalization are added as frozen secondaries.

## 7. Files

- `reports/v28/v28_independent10_selection.json` — ten-event selection,
  bootstrap and LOO.
- `reports/v28/v28_normalization_robustness.csv` — four normalizations.
- `reports/v28/v28_equivalence.json` — bid-vector equivalence groups.
- `reports/v28/v28_dass_summary.csv` — DASS vs baselines.
- `scripts/v28_*.py` — builders and experiments.
- `docs/v27_selection_identifiability.md` — corrected theory note.

## 8. V29 plan

The V28 result is deliberately scoped to one 20 MWh / 5 MW NSW1 asset. The
following are the next experiments, in priority order.

1. **Full 210-ladder behavioral-equivalence matrix.** The V28 equivalence test
   uses the top-10 grid ladders. Run all 210 on the ten validation events and
   the ten stress test events with bid-vector recording, and count the distinct
   behavioral classes. The hypothesis is that the 210 parameter vectors collapse
   to far fewer classes; if so, the effective policy space is smaller than the
   parameter space and exact-parameter selection is the wrong object.
2. **Battery durations 10, 20 and 40 MWh.** Scale the hand value and the ladder
   reserves with capacity, and test whether the protection-learning
   substitution and the 4/4/4/0 selection survive. This is the main external
   validity check for the single-asset result.
3. **Second NEM region (QLD1 or SA1).** Rebuild the event catalog and run the
   same ten-event protocol. The NSW1 catalog is not evidence of regional
   generality.
4. **Decision-aware selection beyond max-min.** The V28 DASS objective
   saturates. Test sign-consistency and rank-stability objectives, and compare
   them against the coverage-matched random baseline. Pre-register the objective
   before looking at test outcomes.
5. **Automated reproduction.** Add a CI workflow that runs the data-free tests
   and verifies the provenance manifest; document which tests require the
   gitignored market windows.
6. **December 2026 prospective run.** Execute `scripts/v27_future_window.py`
   when AEMO publishes 2026-12-01..07. The frozen controllers include
   4/4/4/0, 6/4/2/0, 2/2/1/0, 6/2/2/2, 6/6/6/2 and 12/8/4/0.

The V29 success criterion is not a better ladder on the reused panel. It is a
pre-registered, multi-asset or multi-region result showing whether the
protection class is identifiable and whether the exact ladder remains a
near-tie.
