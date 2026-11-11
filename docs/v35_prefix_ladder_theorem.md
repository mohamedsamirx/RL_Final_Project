# V35: fixed prefix ladders and state-invariant reserve levels

> **Correction (V36–V37, 2026-11-11).** The general absorption proof below is
> **withdrawn**. The post-energy transformation and the Topkis monotonicity
> lemma are correct, but monotonicity does not imply absorption: a kink at
> \(PE_{i,k}\) can affect a higher-energy state's *different* post-energy
> coordinate. The first exact implementation found 29 failures in 4,603 E8
> cells, but those were **nonsmooth false positives** caused by forcing one
> supergradient per distinct energy. The occurrence-specific exact test gives
> **0/4,603 E8** and **0/10,622 prefix-ladder** failures. The general prefix
> theorem remains **unproven** (the kink proof gap), strongly supported by the
> corrected scans. The general lower-triangular \(H\) family is **0/300
> robust**; the three raw “failures” (819, 832, 1067) have Phase-I slack
> \(3\times10^{-8}\)–\(1.2\times10^{-7}\) at the HiGHS floor and do not survive
> perturbation. The V36.1 E15 30/30 count is **superseded** by the
> production-consistent **24/30** binding-cap result (fixed ladder **0/5**);
> see `reports/v36/README.md` and the V37 minimal certificate in
> `reports/v37/README.md`.

**Status:** theory note. It proves the general fixed prefix-ladder absorption
theorem for ladders with a total capacity constraint, via a change of variables
to post-energy levels and Topkis' monotone comparative statics theorem. The
all-binding case is a special case. The general lower-triangular \(H\) case is
not covered; the sampled class shows no robust counterexample.

## 1. Setup

There are \(B\) price bands with thresholds \(p_1<\cdots<p_B\), \(S\) scenarios
with prices \(\pi_1<\cdots<\pi_S\) and weights \(w_s>0\), and nested clearing
masks

\[
M_{sb}=\mathbf 1[\pi_s\ge p_b].
\]

Because the masks are nested, the set of clearing bands in scenario \(s\) is a
prefix \(\{1,\dots,k_s\}\). A bid is \(q\in\mathbb R_+^B\), and the post-energy
is

\[
E'_s(q)=E-\sum_b M_{sb}q_b.
\]

A **fixed prefix reserve ladder** is

\[
s_k(q):=\sum_{b=1}^k q_b\le E-R_k,\qquad k=1,\dots,B-1,
\]

with the same reserves \(R_1,\dots,R_{B-1}\) at every state, plus the total
capacity

\[
s_B(q)\le q_{\max}.
\]

There are no individual band caps. A target \(q_i\) at state \(E_i\) is
**shield-representable** if it maximizes a common concave \(V_0\) over the
ladder, and **value-representable** if it maximizes some common concave \(V\)
over the unshielded simplex
\(\{q\ge0,\ s_B(q)\le q_{\max}\}\).

The objective is

\[
J(q,E)=c\cdot q+\sum_{s=1}^S w_s V_0(E-s_{k_s}(q)),
\qquad
c_b=\sum_{s:k_s\ge b}w_s\pi_s.
\]

## 2. Lemma 1: all-binding structure

**Lemma 1.** Suppose at every state \(i\) all prefix constraints bind:

\[
s_k(q_i)=E_i-R_k,\qquad k=1,\dots,B-1.
\]

Then

\[
q_{i,1}=E_i-R_1,\qquad
q_{i,b}=R_{b-1}-R_b\quad(b=2,\dots,B-1),
\]

so only the first band's quantity depends on \(E_i\). If the last band is
interior, its quantity \(q_{i,B}=q_B^\star\) is also state-independent.

**Proof.** Subtract consecutive binding equations:

\[
s_k-s_{k-1}=q_{i,k}
=(E_i-R_k)-(E_i-R_{k-1})=R_{k-1}-R_k.
\]

For the last band, the objective terms that involve \(q_B\) are

\[
w_B\pi_B q_B+w_B V_0(R_{B-1}-q_B)
\]

plus terms independent of \(q_B\), because in the scenarios where band \(B\)
clears the post-energy is \(R_{B-1}-q_B\), and in the other scenarios it is some
fixed \(R_k\). This is a state-independent concave one-dimensional problem, so
its interior solution is state-independent. \(\square\)

## 3. Lemma 2: state-invariant levels give a common concave value

**Lemma 2.** Suppose the target post-energy levels are a finite set
\(\mathcal R\) independent of \(i\), and the shielded KKT multipliers
\(\lambda_{i,k}\) are also independent of \(i\). Then there is a concave \(V\)
that makes every \(q_i\) optimal in the unshielded simplex.

**Proof sketch.** The shielded KKT conditions at \(q_i\) are linear in the
marginal values \(V_0'(r)\) at the fixed levels \(r\in\mathcal R\) and the
multipliers \(\lambda_k\). The unshielded KKT conditions are the same system
with the multipliers absorbed into the marginal values. Because the levels and
multipliers are state-invariant, one finite linear system is shared by all
states. Its solution gives slopes at the fixed levels; a piecewise-linear
concave interpolation between the sorted levels gives \(V\). At each state the
unshielded KKT conditions then hold: the normal-cone condition is satisfied
with the total-capacity multiplier adjusted by the common marginal-value shift,
and the last band is interior so its nonnegativity multiplier is zero.

The objective \(J(q)=c\cdot q+\sum_s w_sV(E_s(q))\) is concave in \(q\)
(linear plus a concave function of linear maps). For a concave objective over
the convex unshielded simplex, the KKT/normal-cone condition at \(q_i\) is
sufficient for global optimality; equivalently, the supporting-hyperplane
inequalities hold at every unshielded vertex. The vertex enumeration in the
finite-point LP is a computational device for checking those inequalities, not
an assertion that a concave objective attains its maximum at a vertex.
\(\square\)

## 4. Conditional theorem: all-binding absorption

**Theorem.** Under the hypotheses of Lemmas 1 and 2 — all prefix constraints
bind at every state, the last band is interior, and the active set is constant —
the target is value-representable.

**Proof sketch.** Lemma 1 gives state-invariant post-energy levels and a
state-independent last-band quantity. The active set is constant, so the
shielded KKT multipliers can be chosen state-invariant (the KKT system is
linear with identical coefficients across states). Lemma 2 then gives a common
concave \(V\) and verifies the unshielded KKT/normal-cone conditions at every
state. Concavity of the objective makes those conditions sufficient for global
optimality.

The remaining unproven step is the **slope-monotonicity lemma**: the
state-invariant KKT slopes at the fixed post-energy levels must be nonincreasing
in energy so that the piecewise-linear interpolant is concave. This is not
established here. It is verified numerically in the all-binding cells of the
10,622-cell exact scan (0 gaps), but the written proof is conditional on it.

## 5. The general prefix-ladder problem (absorption unproven)

### 5.1 Change of variables

Define the post-energy levels

\[
y_k=E-s_k(q),\qquad k=1,\dots,B,\qquad y_0=E.
\]

Then

\[
q_b=s_b-s_{b-1}=(E-y_b)-(E-y_{b-1})=y_{b-1}-y_b.
\]

The constraints become

\[
E=y_0\ge y_1\ge\cdots\ge y_B\ge m(E):=\max(0,E-q_{\max}),
\qquad
y_k\ge R_k\quad(k<B).
\]

The lower bound \(m(E)\) combines the total capacity \(s_B\le q_{\max}\) with
physical nonnegativity \(E-s_B\ge0\). It is nondecreasing and 1-Lipschitz in
\(E\), which is all the lattice proof needs.

The post-energy in scenario \(s\) is \(y_{k_s}\) when \(k_s\ge1\), and
\(E\) when no band clears. Let \(w_0=\sum_{s:k_s=0}w_s\). The immediate term
telescopes:

\[
c\cdot q
=c_1E+\sum_{b=1}^{B-1}(c_{b+1}-c_b)y_b-c_B y_B.
\]

Therefore

\[
J(q,E)=c_1E+w_0V_0(E)+\Phi(y),
\]

where

\[
\Phi(y)=\sum_{b=1}^{B-1}(c_{b+1}-c_b)y_b-c_B y_B
+\sum_{s:k_s\ge1} w_s V_0(y_{k_s}).
\]

The term \(c_1E+w_0V_0(E)\) is independent of \(y\), so it does not affect the
maximizer. The function \(\Phi\) is **independent of \(E\)**, concave (linear
plus concave \(V_0\)), and separable across the \(y\)-coordinates: each term
depends on at most one \(y_k\). A separable function has zero cross-partials,
so it is supermodular.

### 5.2 The feasible set is an ascending sublattice

Define

\[
Y(E)=\left\{y:\ E\ge y_1\ge\cdots\ge y_B\ge m(E),\
y_k\ge R_k\ (k<B)\right\}.
\]

**Lemma 3 (lattice).** \(Y(E)\) is a sublattice of \(\mathbb R^B\).

**Proof.** Let \(y,z\in Y(E)\). The componentwise minimum \(y\wedge z\) and
maximum \(y\vee z\) of two nonincreasing chains are nonincreasing chains. They
satisfy the lower bounds \(y_k,z_k\ge R_k\), the top bound
\(\max(y_1,z_1)\le E\), and the bottom bound
\(\min(y_B,z_B)\ge E-q_{\max}\). Hence both are in \(Y(E)\). \(\square\)

**Lemma 4 (ascending).** For \(E_1<E_2\), \(Y(E_1)\le_s Y(E_2)\) in the strong
set order.

**Proof.** Let \(y\in Y(E_1)\) and \(z\in Y(E_2)\). The meet \(y\wedge z\) is in
\(Y(E_1)\): its top coordinate is at most \(y_1\le E_1\), its bottom coordinate
is at least \(m(E_1)\) because both \(y_B\ge m(E_1)\) and
\(z_B\ge m(E_2)\ge m(E_1)\), and the other constraints are
preserved. The join \(y\vee z\) is in \(Y(E_2)\): its top coordinate is at most
\(E_2\), its bottom coordinate is at least \(z_B\ge m(E_2)\). Hence
\(Y(E_1)\le_s Y(E_2)\). Equivalently, for every \(y\in Y(E_1)\),
\(y+(E_2-E_1)\mathbf 1\in Y(E_2)\). \(\square\)

### 5.3 Topkis' theorem

The objective \(\Phi\) is supermodular and \(Y(E)\) is an ascending sublattice.
By Topkis' monotone comparative statics theorem (Topkis 1998; Milgrom and
Shannon 1994), the maximal and minimal maximizers of \(\Phi\) over \(Y(E)\) are
nondecreasing in \(E\). Because \(\Phi\) is concave, the set of maximizers is
convex and has a maximal and a minimal element. If \(\Phi\) is strictly concave,
the maximizer is unique and nondecreasing.

### 5.4 Lemma 3 (post-energy monotonicity, general B)

**Lemma 3.** For a fixed prefix ladder with total capacity only, and any concave
\(V_0\), the maximal and minimal optimal post-energy vectors

\[
PE(E)=(E-s_1(q(E)),\dots,E-s_B(q(E)))
\]

are nondecreasing in \(E\). If the optimum is unique, every optimal selection is
nondecreasing.

**Proof.** Apply §5.1–5.3. \(\square\)

The original B=2 active-set case analysis and the smooth-\(V_0\) test in E17 are
sanity checks for this lemma, not its proof.

### 5.5 The absorption step (gap identified)

**Proposed theorem (not proven).** For a fixed prefix ladder with total
capacity only, let \(q_i\) be the maximal (or minimal, or unique) optimal target
at state \(E_i\) for a common concave \(V_0\). Then the targets are
value-representable.

**Proposed proof (the last bullet is the gap).** Order the states
\(E_1<\cdots<E_N\). By Lemma 3, for every prefix
\(k\), \(PE_{i,k}=E_i-s_k(q_i)\) is nondecreasing in \(i\). For each binding
prefix, define the concave kink

\[
g_{i,k}(E)=\lambda_{i,k}\min(E,PE_{i,k}),
\]

where \(\lambda_{i,k}\ge0\) is the shield multiplier. Let

\[
V(E)=V_0(E)+\sum_{i,k} g_{i,k}(E).
\]

A sum of concave functions is concave.

- At state \(i\), the kink at \(PE_{i,k}\) absorbs the multiplier
  \(\lambda_{i,k}\). The unshielded KKT conditions under \(V\) are the shielded
  KKT conditions with the multipliers moved into the kink slopes. Hence \(q_i\)
  is unshielded optimal for \(V\).
- For a higher-energy state \(j>i\), Lemma 3 gives
  \(PE_{j,k}\ge PE_{i,k}\) for every \(k\). Every post-energy level of \(j\)
  is above the kink point \(PE_{i,k}\), so \(g_{i,k}\) is constant on \(j\)'s
  range. It adds a constant to \(j\)'s objective and does not change its
  optimality.
- As a constraint becomes inactive, \(\lambda_{i,k}\to0\), so its kink vanishes
  continuously. The active-set boundary is seamless.

By induction over the energy-ordered states, \(V\) would rationalize every
target. This would complete the proof if the last bullet held.

The gap is the kink step. Coordinatewise monotonicity gives
\(PE_{j,k}\ge PE_{i,k}\) for each fixed \(k\), but the kink at
\(PE_{i,k}\) can still affect a higher state's different coordinate
\(\ell\) if \(PE_{j,\ell}<PE_{i,k}\). The audit's example
\(y_i=(8,7,6)\), \(y_j=(9,8,7)\) satisfies coordinatewise monotonicity but
violates the needed cross-coordinate ordering. A second issue is that the kink
changes the value derivative at every clearing scenario below its threshold,
not only at the reserve row whose multiplier it was intended to reproduce. The
first exact implementation found 29 such failures in 4,603 E8 cells, but they
were **nonsmooth false positives**: the test forced one supergradient per
distinct energy. The occurrence-specific test gives **0/4,603 E8** and
**0/10,622 prefix-ladder** failures. The general theorem remains **unproven**
because the kink step still needs a cross-coordinate condition; the corrected
scans support the prefix conjecture but do not prove it. The all-binding,
constant-active-set case (§4) remains a genuine theorem.

### 5.6 Why cross-coordinate separation is not sufficient

The natural repair — require every binding kink of a lower state to lie outside
the post-energy interval of every higher state — is still **not sufficient**
for the additive kink construction. Two obstructions remain.

**Within-state superposition.** A kink at \(PE_{i,k}\) changes the derivative
at every lower post-energy level, including higher bands. The difference
equation for band \(b\) sees the sum of kinks above \(PE_{i,b}\), not only
the kink at \(PE_{i,b}\). For \(B=2\), absorbing the reserve multiplier
\(\lambda\) requires a kink slope \(\delta=\lambda/w_1\), where \(w_1\)
is the probability that band 1 clears but band 2 does not. That kink also
changes the band-2 condition by \(w_2\delta\). The total-capacity multiplier
must satisfy

\[
\mu\ge \frac{w_2}{w_1}\lambda.
\]

If the total-capacity constraint is inactive (\(\mu=0\)), the one-state
construction fails.

**Cross-state nonbinding effects.** For a nonbinding state, a kink **below**
both of its post-energy points shifts the two band conditions by
\(-\delta\) and \(-w_2\delta\), which a single total-capacity multiplier
cannot absorb. Only a kink **above** the state's points is constant and
harmless. Requiring every cross-state kink to be above every other state's
points is far stronger than interval separation and is not the generic case.

These are obstructions to the **construction**, not counterexamples to
absorption. The general fixed-prefix conjecture therefore remains **open**.
The conditional all-binding construction (§4) and the exact occurrence
scans (**0/10,622**) are the defensible results. A B=2 single-state theorem
holds under \(\mu\ge (w_2/w_1)\lambda\), but it does not extend across
states without additional conditions.

## 6. What is not covered

1. **Individual band caps.** If a constraint \(q_b\le u_b\) is added, it becomes
   \(y_{b-1}-y_b\le u_b\) in post-energy variables. Difference constraints are
   not preserved by componentwise min/max, so the lattice proof fails. The
   deployed ladder has only the total capacity constraint, so this is outside
   the theorem.
2. **General lower-triangular \(H\).** The feasible set in \(y\)-variables is not
   a chain, and 17 of 300 E3 cells violate prefix-wise monotonicity. The
   occurrence-specific exact test gives **0/300 robust** failures; the three raw
   cases (819, 832, 1067) have Phase-I slack at the HiGHS floor and are not
   robust counterexamples. The general-\(H\) case remains outside the theorem.
3. **Non-maximal/non-minimal selections.** If the LP selects an arbitrary
   optimal target that is neither maximal nor minimal, the monotonicity lemma
   may fail. The controller can choose the maximal selection without loss; the
   numerical scans with the LP tie-break find 0 violations in 10,622 cells.

## 7. Why the prefix structure matters

The adaptive absolute cap \(q_1+\cdots+q_k\le c\) has a **state-independent
right-hand side**. In post-energy variables it becomes \(y_k\ge E-c\), a lower
bound that **moves with \(E\)**. The feasible set is no longer an ascending
lattice; the objective is still \(E\)-independent, but the moving lower bound
can break monotonicity. The V33 theorem is the negative side of this principle:
an absolute cap can create a slope conflict because its binding post-energy
level \(E-c\) moves with the state. The fixed ladder's lower bounds \(R_k\) are
fixed, so the lattice proof works.

## 8. What is proven, what is not

| Statement | Status |
|---|---|
| All-binding prefix ladder ⇒ only \(q_1\) depends on \(E\) | **Proven** (Lemma 1) |
| State-invariant levels + multipliers ⇒ common concave \(V\) | **Proven** (Lemma 2) |
| All-binding, constant-active-set absorption | **Conditional**: KKT/normal-cone step valid; slope-monotonicity lemma open; 0 exact gaps in tested cells |
| Post-energy monotonicity for general \(B\), total-capacity prefix ladder | **Proven** (Lemma 3, Topkis) |
| General total-capacity prefix-ladder absorption | **Unproven** (kink proof gap); occurrence-exact **0/10,622 prefix cells** |
| General lower-triangular \(H\) | **No robust counterexample** in 300 cells; 3 raw cases at solver tolerance; 17/300 monotonicity violations |
| Individual band caps | **Not covered**; lattice proof fails |
| Non-maximal/non-minimal optimal selections | **Caveat**; choose maximal selection |
| Absolute cap, 3-band production certificate (V37) | **Nonrepresentable**: explicit contradiction, 57.48 AUD margin; slack 4.87 |
| Absolute cap, 20-band production-consistent reduction | **24/30** binding-cap cells nonrepresentable; fixed ladder **0/5** |

## 9. Numerical sanity checks

- E2/E8/E11/E14: 10,622 prefix-ladder cells, 0 post-energy monotonicity
  violations.
- E17: 176 smooth strictly concave quadratic \(V_0\) boundary cells, 0
  violations, 0 gaps. The early SLSQP “counterexamples” were solver failures;
  exact active-set enumeration removed them.
- E3 prefix control: 288 cells, 0 violations.
- E3 general lower-triangular \(H\): 17/300 violations, consistent with the
  lattice proof not applying; the occurrence-exact test is **0/300 robust**.
- General-\(H\) robustness: trials 819/832/1067 have raw Phase-I slack
  \(3\times10^{-8}\)–\(1.2\times10^{-7}\); 30 perturbations per relative scale
  \(10^{-8}\)–\(10^{-3}\) produce **0/30 robust** counterexamples.
- E15 production-consistent 20-band reduction: **24/30** binding-cap cells
  nonrepresentable, **0/5** fixed ladder; the single15k event is the
  representable exception.
- V37 minimal certificate: 2 states, 3 bands, 3 scenarios; explicit
  contradiction with a 57.48 AUD margin, Phase-I slack 4.87, max-regret LP 4.91.

## 10. Files

- `scripts/v35_e8_prefix_search.py` — targeted search.
- `scripts/v35_e11_active_set.py` — active-set boundary search.
- `scripts/v35_e14_monotonicity.py` — monotonicity verification.
- `scripts/v35_e17_smooth_v0.py` — smooth-\(V_0\) stress test.
- `scripts/v36_general_h_robustness.py` — general-\(H\) boundary audit.
- `scripts/v37_cap_certificate.py` — minimal production-consistent certificate.
- `reports/v36/v36_general_h_robustness.json` — raw slacks and perturbations.
- `reports/v37/v37_cap_certificate.json` — analytic certificate and regret LP.
- `reports/v35/experiments.md` — E1–E17.
- `scripts/v35_common.py` — corrected finite-point rationalizability LP.
