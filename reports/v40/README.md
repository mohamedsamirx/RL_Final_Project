# V40: certificate-guided structural policy completion (proof of concept)

**Status:** proof of concept. The corrected V38 mean-objective certificate is
used constructively: it identifies the alternatives that block the cap target,
and the smallest set of price-contingent constraints that excludes them is
built. The cap is the structural completion, not a policy to reject.

## 1. Input

The V38 reduced full model with the cap target

\[
q_d^\star=(0.57,0,4.43),\qquad q_c^\star=0.
\]

The corrected mean-objective inverse certificate has slack **18.41 AUD** over
the 17-candidate set. The value function from the max-slack LP identifies
**9 blocking alternatives**: charging-assisted top/middle bids and the
top-only bid.

## 2. Allowable constraints

Three price-contingent constraints are available:

| ID | Constraint | Target feasible? |
|---|---|---:|
| C1 | \(q_{d1}+q_{d2}\le0.57\) MW (discharge cap below 5000) | yes |
| C2 | \(q_{d3}\le4.43\) MW (top-band cap) | yes |
| C3 | \(\sum q_c\le0\) (no charging) | yes |

## 3. Minimal completion

The set-cover over the 9 blockers gives the minimal completion:

\[
\boxed{\text{C1 + C2}}
\]

The charge cap C3 is **not needed**: every charging-assisted blocker also
violates C1 or C2, and pure charge-only bids are not profitable enough to beat
the target.

The completed candidate set has **5 actions**, and the corrected mean-objective
max-slack is **0.0**. The target is feasible and optimal under the two
constraints.

| Quantity | Value |
|---|---:|
| Certificate slack before completion | 18.41 AUD |
| Blocking alternatives | 9 |
| Minimal completion | C1 + C2 |
| Completed candidate set | 5 actions |
| Completed mean-objective slack | **0.0** |

## 4. Interpretation

This is the constructive counterpart of the V39 diagnostic:

- Nonrepresentability without a shield is not a reason to reject the target.
- The inverse certificate identifies **which** alternatives prevent the
  value-only implementation.
- The smallest explicit constraints that exclude those alternatives are the
  structural completion.
- The completed policy is the target plus the constraints; it is implementable
  by construction.

The two constraints have a clear economic meaning:

- C1 protects the low-band quantity that the cap policy wants;
- C2 reserves the top-band quantity for the target, excluding the top-only
  bid that would otherwise dominate.

## 5. Limits

- The completion is computed on the reduced 3-band/3-scenario model and the
  finite 0/\(q_{\max}\) candidate set. It is not yet a 20-band algorithm.
- The constraint set is minimal **for this candidate set**; a larger set of
  alternatives could require additional constraints.
- The economic value of the completed policy is the cap policy's value, not a
  new superior policy. The V39 leave-one-event-out check still selects the
  scalar on the reused panel.
- V41 extends the proof of concept to the production 20-band model: 24/24
  nonrepresentable E15 cells are completed by raising the cap threshold from
  5000 to 5732.3 AUD/MWh, keeping the same cap level. The next step is a causal
  constraint-selection rule and a held-out economic comparison.

## 6. Files

- `scripts/v40_structural_completion.py` — blockers, set cover, completed
  candidate verification.
- `reports/v40/v40_structural_completion.json` — all results.
- `tests/test_v40.py` — regression tests.
