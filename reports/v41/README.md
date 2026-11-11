# V41: 20-band certificate-guided structural completion

**Status:** 20-band proof of concept with a clean result. Every nonrepresentable
E15 cell is completed by a **single threshold adjustment** to the existing
absolute cap: raise the cap threshold from 5000 to 5732.3 AUD/MWh, keeping the
same MWh cap level. The target bid is unchanged.

## 1. Setup

The E15 production-consistent model:

- 20 discharge bands, 7 quantile scenarios, 4 SOC states;
- production cash \(c_b=\Delta t\sum_s w_sM_{sb}(\pi_s-c_{\rm wear})\);
- absolute cap on bands below a price threshold;
- caps 0.05–0.40 MWh;
- five reused events.

The exact inverse test is the occurrence-specific finite-point normal-cone
test. The unshielded candidate set is the 21 vertices of the 20-band simplex
(zero plus one single-band bid per band).

## 2. Method

1. Reconstruct the cap target \(q_i\) at each SOC.
2. Run the exact inverse certificate; if feasible, no completion is needed.
3. Identify the single-band vertices that beat the target under the best common
   concave value.
4. Enumerate cumulative caps at every grid threshold \(t\ge5000\):
   \[
   \frac{\Delta t}{\eta_d}\sum_{b:p_b<t}q_b\le
   \max_i\frac{\Delta t}{\eta_d}\sum_{b:p_b<t}q_{i,b}.
   \]
   The right-hand side is the target's own maximum usage, so the target stays
   feasible.
5. Choose the smallest threshold that excludes all blocking vertices and verify
   the filtered candidate set with the exact test.

The algorithm also allows individual band caps, but they are not needed in any
tested cell.

## 3. Result

| Quantity | Value |
|---|---:|
| Cells | 30 |
| Base-representable | 6 (all single15k caps) |
| Nonrepresentable | 24 |
| Completed | **24/24** |
| Failures | **0** |
| Completion | `cap<5732.3@same level` |

The threshold 5732.3 AUD/MWh is the first band above the original 5000
AUD/MWh cap threshold. The 5000 cap leaves that band uncapped; mid-band
single-band bids at 5732 survive and block the target. Raising the threshold to
5732.3 excludes them.

### Example: 2024-05 long high-opp, cap 0.05

- Target: band 3 (129.1) \(0.57\) MW plus band 18 (14798.1) \(4.43\) MW;
- Base exact slack: 1.386 AUD;
- Blockers: single-band bids at bands 5–15, including band 15 at 5732.3;
- Completion: \(\text{cap}<5732.3@0.05\) MWh;
- Filtered candidate set: 24 single-band vertices (6 per state);
- Completed exact test: **feasible**.

All 24 nonrepresentable cells use the same threshold adjustment; the cap level
is unchanged.

## 4. Interpretation

This is the 20-band version of the V40 constructive direction:

- The inverse certificate identifies the **missing exclusion**: the first
  band above the cap threshold.
- The smallest structural completion is a one-line threshold adjustment, not a
  new controller.
- The target bid is unchanged, so the economic value of the cap policy is
  unchanged. The completion is an **implementation constraint**.
- The result is a genuine 20-band algorithmic output: the certificate turns a
  nonrepresentable bid into an implementable one with the smallest observed
  constraint change.

## 5. Limits

- The candidate set is the 21 single-band vertices; a larger candidate set
  could require more constraints. The exact test over this set is a valid
  gap certificate, but the completion is verified only over the same set.
- The cap target is not re-solved under the new threshold; the target bid is
  held fixed. The completion is a representability statement for that bid, not
  a new optimal-control policy.
- The economic value is the cap policy's E5 value, which remains below the
  scalar on average. The causal selectors in V39 still choose the scalar.
- The 5732 threshold is specific to the E15 grid; a production grid would use
  the next band above the intended threshold.

## 6. Files

- `scripts/v41_twenty_band_completion.py` — blocker extraction, threshold
  search, exact completion verification.
- `reports/v41/v41_twenty_band_completion.json` / `.csv` — all cells.
- `tests/test_v41.py` — regression tests.
