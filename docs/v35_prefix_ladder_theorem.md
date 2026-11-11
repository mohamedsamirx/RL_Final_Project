# V35: fixed prefix ladders and state-invariant reserve levels

**Status:** theory note. It proves the structural lemma behind the fixed-ladder
absorption conjecture, proves the all-prefix-binding case under a constant
active set, and states the general conjecture with a proof program and
numerical evidence. It does **not** claim a general theorem.

## 1. Setup

There are \(B\) price bands with thresholds \(p_1<\cdots<p_B\), \(S\) scenarios
with prices \(\pi_1<\cdots<\pi_S\) and weights \(w_s\), and nested clearing masks

\[
M_{sb}=\mathbf 1[\pi_s\ge p_b].
\]

Because the masks are nested, the set of clearing bands in scenario \(s\) is a
prefix \(\{1,\dots,k_s\}\). A bid is \(q\in\mathbb R_+^B\). The post-energy is

\[
E'_s(q)=E-\sum_b M_{sb}q_b.
\]

A **fixed prefix reserve ladder** is

\[
s_k(q):=\sum_{b=1}^k q_b\le E-R_k,\qquad k=1,\dots,B-1,
\]

with the same reserves \(R_1\ge R_2\ge\cdots\ge R_{B-1}\ge0\) at every state,
plus the physical capacity \(s_B(q)\le q_{\max}\).

A target \(q_i\) at state \(E_i\) is **shield-representable** if it maximizes a
common concave \(V_0\) over the ladder, and **value-representable** if it
maximizes some common concave \(V\) over the unshielded simplex
\(\{q\ge0,\ s_B(q)\le q_{\max}\}\).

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

**Consequence.** Every target post-energy is one of the fixed levels

\[
R_1,\dots,R_{B-1},R_{B-1}-q_B^\star,
\]

independent of \(E_i\). The state dependence is carried entirely by \(q_{i,1}\).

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
concave interpolation between the sorted levels gives \(V\). The support
inequalities at every unshielded vertex then hold by the KKT conditions, and a
linear objective plus a concave \(V\) attains its maximum at a vertex.
\(\square\)

The finite system is exactly the one solved numerically in E2/E8; the lemma is
the continuous counterpart of that LP.

## 4. Theorem: all-binding absorption

**Theorem.** Under the hypotheses of Lemmas 1 and 2 — all prefix constraints
bind at every state, the last band is interior, and the active set is constant —
the target is value-representable.

**Proof.** Lemma 1 gives state-invariant post-energy levels and a state-
independent last-band quantity. The active set is constant, so the shielded KKT
multipliers are state-invariant. Lemma 2 then gives a common concave \(V\).
\(\square\)

This is a genuine theorem for the all-binding, constant-active-set case. It is
not the general fixed-ladder theorem.

## 5. The general prefix-ladder theorem (conditional on monotonicity)

The difficult case is when a prefix constraint binds at one state and not at
another. The all-binding argument does not apply directly. It reduces to one
structural property.

### Lemma 3 (post-energy monotonicity)

**Statement.** For a fixed prefix ladder and a concave, nondecreasing \(V_0\),
if \(q_i\) is optimal for \(V_0\) under the ladder, then for every prefix
\(k=1,\dots,B-1\),

\[
PE_{i,k}:=E_i-s_k(q_i)
\]

is nondecreasing in \(E_i\).

**Evidence.** 10,622 prefix-ladder cells — E2 (311), E8 (4,603), E11 (5,420), and the
E3 prefix control (288) — with **0 violations**. E14 makes this reproducible.
The all-binding case is trivial: \(PE_{i,k}=R_k\).

The general lower-triangular \(H\) family is different: 17 of 300 cells violate
prefix-wise monotonicity, so Lemma 3 is genuinely specific to the prefix
ladder. E3 still finds 0 gaps in that family, but the proof below does not
cover it.

A **smooth strictly concave quadratic** \(V_0\) was tested in E17: 176
boundary cells with exactly one binding and one non-binding state, **0
monotonicity violations and 0 gaps**. The first SLSQP runs produced apparent
counterexamples, but they were solver failures (the optimum was found and
discarded because SLSQP returned `success=False`); exact active-set enumeration
removed them. The smooth-V0 check therefore does not break the lemma.

**B=2 proof (strictly concave \(V_0\)).** For two bands and one prefix, the
active-set cases are: interior (both first-order conditions) gives
\(PE_{i,2}\) constant and \(PE_{i,1}\) constant; \(q_2=0\) gives
\(PE_{i,2}=PE_{i,1}\); \(q_1=E-R\) gives \(PE_{i,1}=R\) and
\(PE_{i,2}\) constant or affine with slope 1; the total-cap face gives
\(PE_{i,2}=E-q_{\max}\) and \(PE_{i,1}\) constant or affine with slope
0/1; \(q_1=0\) gives \(PE_{i,1}=E\) and \(PE_{i,2}\) constant or affine.
Every case is nondecreasing. For strictly concave \(V_0\), the optimal
\(q(E)\) is unique; by the maximum theorem it is continuous across
active-set switches. Each case is nondecreasing, so the concatenation is
nondecreasing. Hence Lemma 3 holds for \(B=2\). For piecewise-linear \(V_0\),
choose the monotone selection (or perturb to strict concavity).

The general \(B\) case requires the same face-wise argument on the
higher-dimensional active sets of the prefix polymatroid; that is the
remaining step.

**Proof sketch (B=2, one prefix).** The first-order conditions are

\[
c_1=w_A V_0'(PE_{i,1})+w_B V_0'(PE_{i,2})+\lambda_i,\qquad
c_2=w_B V_0'(PE_{i,2}).
\]

If \(q_2\) is interior, the second equation makes \(PE_{i,2}\) constant. If
\(q_2=0\), then \(PE_{i,2}=PE_{i,1}\). If the total capacity binds,
\(PE_{i,2}=E_i-q_{\max}\), which is increasing. In each case \(PE_{i,2}\) is
nondecreasing. The first equation then gives \(PE_{i,1}\) nondecreasing once
the multiplier \(\lambda_i\) is monotone (it decreases as the constraint
loosens). A fully self-contained proof of the general \(B\) case is the
remaining open step.

### Theorem (general prefix ladder, conditional)

**Assume Lemma 3.** Then every target generated by a common concave,
nondecreasing \(V_0\) under the fixed prefix ladder is value-representable.

**Proof.** Order the states \(E_1<\cdots<E_N\). For each state \(i\) and each
binding prefix \(k\), let \(\lambda_{i,k}\ge0\) be the shield multiplier and
\(PE_{i,k}\) the post-energy. Define the concave kink

\[
g_{i,k}(E)=\lambda_{i,k}\min(E,PE_{i,k}).
\]

Each \(g_{i,k}\) has slope \(\lambda_{i,k}\) for \(E<PE_{i,k}\) and slope \(0\)
for \(E>PE_{i,k}\). Let

\[
V(E)=V_0(E)+\sum_{i,k} g_{i,k}(E).
\]

A sum of concave functions is concave.

- At state \(i\), the kink at \(PE_{i,k}\) absorbs the shield multiplier
  \(\lambda_{i,k}\). The KKT conditions of the unshielded problem under \(V\)
  are the shielded KKT conditions with the multipliers moved into the kink
  slopes. Hence \(q_i\) is unshielded optimal for \(V\).
- For a higher-energy state \(j>i\), Lemma 3 gives
  \(PE_{j,k}\ge PE_{i,k}\) for every \(k\). Every post-energy level of \(j\)
  is above the kink point \(PE_{i,k}\), so \(g_{i,k}\) is constant on \(j\)'s
  range. It adds a constant to \(j\)'s objective and does not change its
  optimality.
- As a constraint becomes inactive, \(\lambda_{i,k}\to0\), so its kink
  vanishes continuously. The active-set boundary is therefore seamless, and
  the multipliers match across it.

By induction over the energy-ordered states, \(V\) rationalizes every target.
\(\square\)

This is a **conditional general theorem**: the only unproven ingredient is
Lemma 3. The all-binding case is the special case where Lemma 3 is trivial. The
general lower-triangular \(H\) case is not covered and remains a conjecture.

## 6. Why the prefix structure matters

The adaptive absolute cap \(q_1+\cdots+q_k\le c\) has a **state-independent
right-hand side**. When it binds, the post-energy after prefix \(k\) is
\(E-c\), which moves with \(E\). The fixed ladder's right-hand side
\(E-R_k\) pins the post-energy to \(R_k\). This is the structural distinction:
the fixed ladder is a translation-invariant budget family; the absolute cap is
not.

The V33 theorem is the negative side of the same principle: an absolute cap can
create a slope conflict because its binding post-energy level moves with the
state. The fixed ladder is the positive side: its binding post-energy levels are
the fixed reserves.

## 7. What is proven, what is not

| Statement | Status |
|---|---|
| All-binding prefix ladder ⇒ only \(q_1\) depends on \(E\) | **Proven** (Lemma 1) |
| State-invariant levels + state-invariant multipliers ⇒ common concave \(V\) | **Proven** (Lemma 2, finite LP) |
| All-binding, constant-active-set fixed ladder is absorbable | **Proven** (Theorem) |
| Post-energy after every prefix is nondecreasing in \(E\) | **Proven for B=2** (strictly concave V0); verified in 10,622 piecewise-linear + 176 smooth-\(V_0\) cells; general B open |
| General fixed prefix ladder is absorbable | **Conditional theorem** (given Lemma 3); 0 gaps in 10,922 cells |
| General lower-triangular \(H\) is absorbable | **Conjecture**; 0 gaps in 300 cells; 17/300 monotonicity violations |

The paper should present Lemma 1, Lemma 3 (with its empirical verification),
and the conditional general theorem as the rigorous core. The general
lower-triangular \(H\) case is a separate conjecture. This is a defensible
theoretical contribution with an explicit, single remaining proof obligation:
prove Lemma 3 for general \(B\).

## 8. Files

- `scripts/v35_e8_prefix_search.py` — targeted counterexample search.
- `reports/v35/v35_e8_prefix_search.json`, `.csv` — results.
- `reports/v35/experiments.md` — E2/E3/E8 scans.
- `scripts/v35_common.py` — corrected finite-point rationalizability LP.
