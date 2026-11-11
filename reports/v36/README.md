# V36: correctness pass on the inverse test, the fixed-ladder theorem, and E15

**Status:** V36 correction report. The three audit blockers are resolved:

1. the vertex enumeration nonnegativity sign is fixed;
2. the inverse test now uses one supergradient **per state–scenario
   occurrence**, so nonsmooth value-function kinks are handled correctly;
3. the 20-band experiment now uses consistent MW variables and truly binding
   caps.

The headline results after the repair:

- **Prefix-ladder exact scans: 0/10,622** failures (E2 0/311, E8 0/4,603,
  E11 0/5,420, E3 prefix 0/288). The 29 E8 “failures” were **false positives**
  of the deduplicated test.
- **General lower-triangular \(H\): 3/300** exact failures. The prefix proof
  does not cover this family.
- **Real 20-band binding caps: 30/30 non-representable**, median normal-cone
  slack 35–177; **fixed 4/4/4/0: 0/5**.
- The general prefix-ladder absorption theorem remains **unproven** (the kink
  step has a cross-coordinate gap), but the exact numerical evidence is now
  clean. The all-binding theorem stands.

## 1. Vertex enumeration bug (fixed)

`_constraint_vertices()` encoded nonnegativity as \(q_i\le0\), collapsing the
ladder polytope to zero. The corrected constraint is \(-q_i\le0\). The
prefix/general vertex functions now also include the total-capacity row. Tests
confirm the simple ladder returns the correct nonzero vertices.

## 2. Exact inverse test, with nonsmooth supergradients

The V35 vertex-value test is only necessary. The exact test is the
KKT/normal-cone condition: for each state \(i\),

\[
c-\frac{\Delta t}{\eta_d}M^\top Wg_i\in N_{\mathcal Q_i}(q_i),
\]

equivalently, for every unshielded vertex \(q\),

\[
\left(c-\frac{\Delta t}{\eta_d}M^\top Wg_i\right)\cdot(q-q_i)\le0,
\]

plus supporting-hyperplane inequalities for a common concave value.

### 2.1 The nonsmooth correction

The first exact implementation deduplicated equal post-energy values and forced
one supergradient per distinct energy. That is too strong when \(V\) has a kink:
two scenarios with the same post-energy may select different members of the same
superdifferential.

The corrected implementation (`feasible_exact_occ`) uses one supergradient per
**state–scenario occurrence** and enforces the common value through

\[
V(e_p)\le V(e_{\text{occ}})+g_{\text{occ}}(e_p-e_{\text{occ}})
\qquad\forall p,\text{occ}.
\]

Equal energies share \(V\) but not \(g\). This retains linear feasibility and
is exact for piecewise-linear concave values with kinks.

Validation:

| Case | Dedup test | Occurrence test |
|---|---|---|
| V33 certificate | infeasible | **infeasible** |
| Linear-\(V_0\) target | feasible | **feasible** |
| E8 trial 229 (no binding reserve) | infeasible | **feasible** |
| E8 trial 1003 (binding reserve) | infeasible | **feasible** |

Trials 229 and 1003 are confirmed false positives of the deduplicated test, as
the audit found.

## 3. Fixed-ladder exact scans after the repair

| Scan | Cells | Exact-infeasible |
|---|---:|---:|
| E2 fixed ladders | 311 | 0 |
| E8 targeted | 4,603 | **0** |
| E11 active-set boundary | 5,420 | 0 |
| E3 prefix control | 288 | 0 |
| **Prefix total** | **10,622** | **0** |
| E3 general lower-triangular \(H\) | 300 | **3** |

The 29 E8 failures are retracted. The prefix-ladder scans are clean under the
nonsmooth-exact test. The general \(H\) family has three genuine exact failures,
so the prefix proof does not extend to it.

The general prefix-ladder absorption theorem is still **unproven**: the Topkis
monotonicity lemma is correct, but the kink step needs a cross-coordinate
condition. The exact scans support the prefix conjecture but do not prove it.

## 4. The 20-band MW/MWh repair and the true binding-cap result

V36's first 20-band test mixed MW decision variables with an MWh power bound:
`qmax = P*dt/eta = 0.4386` was used as MW, making every cap nonbinding. That
0/30 result was uninformative and is retracted.

The corrected test uses

\[
q_{\max}=\min\left(P_{\max},\frac{E\eta_d}{\Delta t}\right)\ \text{MW}
\]

and retains the \(\Delta t/\eta_d\) factor in the energy constraints. The exact
inverse test is called with `dt=DT`, `eta=eta_d`, and occurrence-specific
supergradients. The caps bind exactly: `cap_used = cap` for every event.

| Controller | Event cells | Non-representable | Median slack |
|---|---:|---:|---:|
| cap 0.05 MWh | 5 | **5** | 86.6 |
| cap 0.10 MWh | 5 | **5** | 152.6 |
| cap 0.15 MWh | 5 | **5** | 173.4 |
| cap 0.20 MWh | 5 | **5** | 173.8 |
| cap 0.30 MWh | 5 | **5** | 116.9 |
| cap 0.40 MWh | 5 | **5** | 35.0 |
| fixed 4/4/4/0 | 5 | **0** | — |

The adaptive cap is genuinely non-representable in the same-model 20-band LP,
with substantial KKT slack. The fixed ladder is representable in all five
events. This is the strongest applied result in the programme.

## 5. The economic frontier

The units correction stands. The best binding cap is better than the fixed
ladder and no-reserve, but still below the scalar:

| Controller | Mean AUD/event | Min |
|---|---:|---:|
| scalar R=16 | **96,032** | 2,355 |
| cap 0.05 MWh | 80,933 | 5,744 |
| cap 0.10 MWh | 53,852 | 8,219 |
| fixed 4/4/4/0 | 51,050 | 8,631 |
| cap 0.15 MWh | 43,275 | 8,976 |
| cap 0.20 MWh | 31,497 | 4,661 |
| cap 0.30 MWh | 16,494 | 4,649 |
| no reserve | 13,534 | 1,368 |

The cap is a genuine control capability and economically valuable relative to
the fixed ladder, but it does **not** beat the strongest scalar baseline on the
five reused events. It is a static cap, not a learned adaptive controller.

## 6. What survives

- The V33 three-band separation and the **166.67 AUD** objective-regret bound.
- The all-binding, constant-active-set absorption theorem.
- The post-energy transformation and the Topkis monotonicity lemma.
- The exact prefix-ladder scans: 0/10,622.
- The fixed-versus-absolute distinction:
  \[
  \text{fixed reserve: }y_k\ge R_k,
  \qquad
  \text{absolute cap: }y_k\ge E-c.
  \]
- The binding-cap exposure: 30/30 real 20-band cells, median slack 35–177.
- The economic units correction and the corrected frontier.
- The December 2026 pre-registration (frozen, no data, no FWER).

## 7. What is not established

- A **general** fixed prefix-ladder absorption theorem. The exact prefix scans
  are clean, but the kink proof still has a cross-coordinate gap.
- The general lower-triangular \(H\) case: **3/300 exact failures**.
- That the adaptive cap is a **superior** controller: it is below the scalar on
  the five reused events.
- A learned adaptive shielding algorithm.

## 8. Next steps

1. **Prove or refute the general prefix-ladder absorption theorem.** The
   remaining proof gap is the cross-coordinate kink condition; the exact scans
   give a clean target.
2. **Characterize the general-\(H\) failures.** Three exact cases are enough to
   falsify a general-\(H\) theorem; classify their active-set structure.
3. **Full-model exact certificate.** Add charging, CVaR, degradation, and the
   exact trailing scenario distribution to both target generation and inverse
   test.
4. **Learned adaptive cap.** Choose the cap from causal state variables and
   compare with the 16 MWh scalar, the fixed ladder, and learning baselines.
5. **Prospective December 2026 test.** The only clean external validation.

## 9. Files

- `scripts/v36_occ_check.py` — occurrence-specific exact re-check.
- `scripts/v36_e15_consistent.py` — same-model 20-band test with MW/MWh fix.
- `reports/v36/v36_occ_check.json` — 0/10,622 prefix; 3/300 general-\(H\).
- `reports/v36/v36_e15_consistent.json` — 30/30 caps; 0/5 fixed.
- `scripts/v35_common.py` — corrected vertices, dedup exact, occurrence exact.
