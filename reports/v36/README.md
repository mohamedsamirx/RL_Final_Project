# V36–V37: correctness pass, production-consistent cap gap, and a minimal certificate

**Status:** correction and theory report. The V36.1 audit issues are resolved, and
the 20-band cap result is now stated in the production cash units. Two audit
claims are narrower than V36.1 suggested:

1. The general lower-triangular \(H\) “counterexamples” are **numerical boundary
   cases**, not robust certificates. The robust occurrence-exact count is
   **0/300**; the three raw “failures” have Phase-I slack \(3\times10^{-8}\) to
   \(1.2\times10^{-7}\), at the HiGHS feasibility floor.
2. The production-consistent 20-band cap exposure is **24/30**, not 30/30. The
   single15k event is representable even though the cap binds; the other four
   events give 4/5 non-representable cells at every tested cap.

The main new result is a **minimal 2-state, 3-band, 3-scenario certificate** with
production units and coefficients, an explicit analytic contradiction, exact
Phase-I slack **4.87 AUD**, and max-regret LP value **4.91 AUD**. The original
V33 certificate remains the larger quantitative separation at **166.67 AUD**.

## 1. Vertex enumeration bug (fixed)

`_constraint_vertices()` encoded nonnegativity as \(q_i\le0\), collapsing the
ladder polytope to zero. The corrected constraint is \(-q_i\le0\). The
prefix/general vertex functions now also include the total-capacity row. Tests
confirm the simple ladder returns the correct nonzero vertices.

## 2. Exact inverse test with nonsmooth supergradients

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
| E8 trial 9931 | infeasible | **feasible** |

Trials 229 and 1003 are confirmed false positives of the deduplicated test, as
the audit found.

### 2.2 Robust exactness threshold

`feasible_exact_occ` calls `exact_slack_occ` and accepts a cell only if the
occurrence-specific Phase-I slack is at most `slack_tol = 1e-4` AUD. This
separates genuine structural gaps (E15 slacks 1–22) from solver-floor residuals
(general-\(H\) slacks \(10^{-8}\)–\(10^{-7}\)). The boolean is exact up to the
documented 0.0001 AUD tolerance; the threshold is explicit rather than hidden.

## 3. Fixed-ladder exact scans after the repair

| Scan | Cells | Exact-infeasible |
|---|---:|---:|
| E2 fixed ladders | 311 | 0 |
| E8 targeted | 4,603 | **0** |
| E11 active-set boundary | 5,420 | 0 |
| E3 prefix control | 288 | 0 |
| **Prefix total** | **10,622** | **0** |
| E3 general lower-triangular \(H\) | 300 | **0 robust** |

The 29 E8 failures are retracted. The prefix-ladder scans are clean under the
nonsmooth-exact test.

### 3.1 The general-\(H\) “counterexamples” are boundary cases

Trials 819, 832, and 1067 have raw Phase-I slacks

| Trial | Slack (AUD) | Robust at \(10^{-4}\)? |
|---|---:|---|
| 819 | \(1.21\times10^{-7}\) | No |
| 832 | \(3.19\times10^{-8}\) | No |
| 1067 | \(5.48\times10^{-8}\) | No |

The same slacks are obtained with `monotone=False`, i.e. when decreasing
continuation values are allowed. Tight HiGHS feasibility/optimality tolerances
(\(10^{-10}\)) do not change them. Perturbing \(H\) and \(R\) by relative
\(\varepsilon\in\{10^{-8},10^{-6},10^{-5},10^{-4},10^{-3}\}\), regenerating the
targets, and re-solving 30 draws per \(\varepsilon\) yields **0/30 robust
infeasible** at every scale; the median slack stays between 0 and
\(6\times10^{-8}\).

These are therefore **boundary points at the solver tolerance**, not a reliable
general-\(H\) nonrepresentability theorem. The audit’s independent conclusion
that 819/832 are infeasible even unrestricted is not supported at a robust
tolerance. The general-\(H\) family is reported as **0/300 robust**, with the
three raw cases retained as diagnostics (`reports/v36/v36_general_h_robustness.json`).

The general prefix-ladder absorption theorem also remains **unproven**: the
Topkis monotonicity lemma is correct, but the kink step needs a cross-coordinate
condition. The exact scans support the prefix conjecture without proving it.

## 4. The 20-band production-objective repair

V36.1’s first same-model test fixed the MW/MWh units but still generated the
target with the simplified coefficient

\[
c_b=\sum_s w_sM_{sb}\pi_s,
\]

while testing with a different coefficient. The audit correctly identified this.
The production battery LP uses

\[
\boxed{
c_b^{\mathrm{physical}}
=\Delta t\sum_s w_sM_{sb}(\pi_s-c_{\mathrm{wear}}),
}
\]

with \(\Delta t=1/12\) h, \(c_{\mathrm{wear}}=10\) AUD/MWh, and
\(\eta_d=0.95\).

`target_same_model` now takes this **cash vector as an argument** and uses it in
the target LP. The inverse test uses the same vector. Target generation and the
exact inverse test are therefore internally consistent in both units and
objective coefficients.

### 4.1 Corrected result

The caps bind exactly: `cap_used = cap` for every event. The fixed ladder is
representable in all five events.

| Controller | Event cells | Non-representable | Median slack (AUD) |
|---|---:|---:|---:|
| cap 0.05 MWh | 5 | **4** | 1.84 |
| cap 0.10 MWh | 5 | **4** | 3.45 |
| cap 0.15 MWh | 5 | **4** | 4.51 |
| cap 0.20 MWh | 5 | **4** | 5.00 |
| cap 0.30 MWh | 5 | **4** | 4.22 |
| cap 0.40 MWh | 5 | **4** | 1.38 |
| fixed 4/4/4/0 | 5 | **0** | — |

The non-representable cells are in four of the five events. The
`v27_val_2024_09_single15k` event is representable at every cap despite the cap
binding; it is a genuine exception, not a numerical failure. The maximum slack
is 22.46 AUD (cap 0.15, long event).

The earlier **30/30** count is **superseded**: it combined production cash in
the inverse test with the simplified cash in target generation. The corrected
production-consistent count is **24/30** for caps and **0/5** for the fixed
ladder.

This is a reduced discharge-only model: it uses seven quantile scenarios, the
hand piecewise-linear \(V_0\), and no charging or CVaR. It is not the full
deployed LP, and the report does not claim that it is. It is the same-model
discharge core with production cash coefficients.

## 5. A minimal production-consistent certificate (V37)

The 20-band gap reduces to a small, readable instance. The V37 certificate uses:

- bands \(p=(100,300,1000)\) AUD/MWh;
- scenarios \(\pi=(150,500,2000)\) AUD/MWh, equal weights;
- \(\Delta t=1/12\) h, \(\eta_d=0.95\), \(q_{\max}=5\) MW;
- production cash \(c_b=\Delta t\,\mathbb E[\mathbf 1\{\pi\ge p_b\}\pi]\)
  \(=(73.611,69.444,55.556)\);
- absolute cap \(q_1+q_2\le 0.57\) MW, i.e. 0.05 MWh below 5000 AUD/MWh;
- states \(E_L=4\), \(E_H=8\) MWh;
- target \(q=(0.57,0,4.43)\) at both states.

The target is the cap-constrained cash optimum for \(V_0=0\), because
\(c_1>c_2>c_3\): put the capped quantity in the high-cash low band and the
remainder in the top band. The unshielded cash optimum is \(q=(5,0,0)\), so the
cap genuinely changes the bid.

### 5.1 Analytic contradiction

At the low state, compare the target with the top-only bid \(q'=(0,0,5)\).
The target has an immediate revenue advantage
\(a(c_1-c_3)=10.2917\) AUD and leaves 0.05 MWh less energy in the two
low-price scenarios. Target optimality implies

\[
V(4)-V(3.95)\le \frac{3}{2}\,a(c_1-c_3)=15.4375.
\]

At the high state, compare with the mid-only bid \(q'=(0,5,0)\). The mid-only
bid earns 59.1528 AUD more immediately. It leaves 0.05 MWh more energy in the
first scenario and 0.3886 MWh less in the second. With

\[
D:=V(7.95)-V(7.5614),
\]

target optimality implies

\[
D\ge 3(59.1528)+V(8)-V(7.95)\ge 177.4583,
\]

where the last inequality uses \(V\) nondecreasing.

Concavity on the ordered points \(3.95<4<7.5614<7.95\) gives

\[
D\le \frac{0.3886}{0.05}\bigl(V(4)-V(3.95)\bigr)
\le \frac{0.3886}{0.05}(15.4375)=119.9792.
\]

The contradiction is \(177.4583>119.9792\), a margin of **57.4792 AUD**. No
nondecreasing concave continuation value can make the target unshielded
optimal. The occurrence-specific exact LP confirms this: Phase-I slack
**4.8739 AUD**, infeasible for both monotone and unrestricted concave values.
The occurrence-specific max-regret LP gives **4.9099 AUD**.

The V33 three-band certificate remains the larger quantitative separation:
**166.67 AUD** objective regret. V37’s contribution is minimality and
production consistency, not a larger number.

## 6. The economic frontier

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

## 7. What survives

- The V33 three-band separation and the **166.67 AUD** objective-regret bound.
- The conditional all-binding, constant-active-set construction (KKT step valid; slope-monotonicity open; 0 exact gaps in tested cells).
- The post-energy transformation and the Topkis monotonicity lemma.
- The exact prefix-ladder scans: **0/10,622**.
- The fixed-versus-absolute distinction:
  \[
  \text{fixed reserve: }y_k\ge R_k,
  \qquad
  \text{absolute cap: }y_k\ge E-c.
  \]
- The production-consistent 20-band exposure: **24/30** binding-cap cells,
  median slack 1.38–5.00; fixed ladder **0/5**.
- The V37 minimal certificate: explicit contradiction with a 57.48 AUD margin,
  Phase-I slack 4.87, max regret 4.91.
- The economic units correction and the corrected frontier.
- The December 2026 pre-registration (frozen, no data, no FWER).

## 8. What is not established

- A **general** fixed prefix-ladder absorption theorem. The exact prefix scans
  are clean, but the kink proof still has a cross-coordinate gap.
- A robust general lower-triangular \(H\) counterexample: **0/300 robust**; the
  three raw cases are solver-boundary artifacts.
- That the adaptive cap is a **superior** controller: it is below the scalar on
  the five reused events.
- A learned adaptive shielding algorithm.
- A full-model certificate with charging, CVaR, and the deployed continuation
  value. V36/V37 are discharge-only, risk-neutral reductions.

## 9. Next steps

1. **Extend the V37 certificate to the full model.** Add charging, CVaR, and
   the deployed continuation value. The minimal certificate gives a clean
   template: identify the active bands, the cash ordering, and the two
   alternatives that create the contradiction.
2. **Prove a sufficient-condition prefix-ladder theorem.** The remaining gap is
   the cross-coordinate kink condition. A condition such as
   \(\max_k PE_{i,k}<\min_\ell PE_{j,\ell}\) for \(i<j\) is sufficient; the
   exact scans can test how often it holds.
3. **Characterize the single15k exception.** Why does the cap bind yet remain
   representable? The answer should identify a sufficient condition for
   cap absorption.
4. **Certificate-guided adaptive controller.** Choose the cap from causal state
   variables, and use the exact inverse test as a feasibility filter.
5. **Prospective December 2026 test.** The only clean external validation.

## 10. Files

- `scripts/v36_occ_check.py` — occurrence-specific exact re-check.
- `scripts/v36_e15_consistent.py` — production-cash 20-band test.
- `scripts/v36_general_h_robustness.py` — boundary-case and perturbation audit.
- `scripts/v37_cap_certificate.py` — minimal 3-band certificate.
- `reports/v36/v36_occ_check.json` — 0/10,622 prefix; 0/300 general-\(H\).
- `reports/v36/v36_general_h_robustness.json` — raw slacks and perturbation results.
- `reports/v36/v36_e15_consistent.json` — 24/30 caps; 0/5 fixed.
- `reports/v37/v37_cap_certificate.json` — analytic certificate and regret LP.
- `scripts/v35_common.py` — corrected vertices, occurrence exact, occurrence max regret.
