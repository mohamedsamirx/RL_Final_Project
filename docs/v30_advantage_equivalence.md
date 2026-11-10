# V30: Advantage scores and when a shield is not a value function

**Status:** theory note for the V30 prototype. It gives (i) the paired
baseline-relative advantage used by CABS, (ii) the contamination-weighted score
used to price the spike option, and (iii) the corrected inverse-optimization
test for when a price-contingent reserve ladder can be replaced by a state-only
continuation value. The score is **not** a lower bound; the word “certified” in
the project name is not a guarantee. The negative CABS result is reported
separately in `reports/v30/README.md`.

## 1. Setup

A state \(s=(E,\mathcal H)\) contains battery energy and the causal price
history. A bid is a pair of price-quantity curves \(b=(q_c,q_d)\). The baseline
policy \(\pi_0\) is the tuned scalar reserve; a candidate \(\pi_R\) is the same
LP with reserve ladder \(R\).

For a future trajectory \(\omega\) and horizon \(H\), define the paired
counterfactual advantage

\[
D_H(s,R,\omega)=G_H(s,\pi_R,\omega)-G_H(s,\pi_0,\omega).
\]

The controller sees only the causal history \(\mathcal H\), never \(\omega\).
The empirical distribution \(P_n\) is the trailing-scenario distribution used by
the LP.

## 2. Baseline-relative improvement

Let \(A^{\pi_0}(s,a)\) be the true advantage of action \(a\) over the baseline
action at state \(s\), and let \(V^{\pi_0}\) be the baseline continuation value.
The performance-difference identity is

\[
J(\pi)-J(\pi_0)
=
\mathbb E_{\pi}\left[\sum_t \gamma^t A^{\pi_0}(s_t,a_t)\right].
\]

Hence, if an action-selection rule chooses \(a_t\) only when a **valid lower
bound** \(\underline A^{\pi_0}(s_t,a_t)\ge0\), then \(J(\pi)\ge J(\pi_0)\).
This is classical policy improvement; the project-specific question is whether
a tractable bound exists for price-contingent bids.

CABS uses the scenario-LP value difference \(\widehat D_s\) as an estimate, not
a valid lower bound on the true advantage. Therefore CABS has **no real-world
improvement guarantee**. The baseline is an action with estimated advantage
zero, so the rule can abstain, but an option is not a guarantee: a validation
sample can still select a harmful candidate.

## 3. Contamination-robust advantage

The LP gives scenario values \(V_s(\cdot)\). Let
\(D_s = V_s(R)-V_s(R_0)\). The controller's empirical distribution is
\(P_n=\frac1n\sum_s\delta_s\). Consider the \(\epsilon\)-contamination set

\[
\mathcal U_\epsilon
=
\left\{
(1-\epsilon)P_n+\epsilon Q:\ Q\ \text{arbitrary}
\right\}.
\]

Because \(Q\mapsto \mathbb E_Q[D]\) is linear, its infimum over all \(Q\) is
\(\min_s D_s\), so

\[
\inf_{P\in\mathcal U_\epsilon}\mathbb E_P[D]
=
(1-\epsilon)\overline D+\epsilon\min_s D_s.
\]

CABS additionally values the **spike option** of the energy each bid leaves
behind. For a spike episode of length \(T\), price \(p^\star\), inverter power
\(P\), discharge efficiency \(\eta_d\), and wear \(w\),

\[
O(b,s)
=
(p^\star-w)\min\left(P T,\ \eta_d E'_s(b)\right),
\]

where \(E'_s(b)\) is the post-interval energy under scenario \(s\). The
controller uses the paired option difference
\(\Delta O_s=O(c,s)-O(b,s)\) and the score

\[
\boxed{
A_\epsilon(c)
=
(1-\epsilon)\frac1n\sum_s D_s
+
\epsilon\frac1n\sum_s \Delta O_s .
}
\]

The candidate with the largest positive \(A_\epsilon\) is chosen; otherwise the
baseline is kept. The two terms are expectations under the same mixture; the
earlier "mean plus worst-case" version was inconsistent in exactly this respect.

This is an **accounting rule for the model**, not a certificate about the
market. The empirical failure of CABS is therefore a failure of the model's
ability to see onset risk, not a contradiction of the identity in §2.

## 4. When is a shield equivalent to a continuation value? (corrected)

The first version of this note claimed that a state-only value contributes a
common marginal to all active bands, and that a nonconstant reserve-dual step
rules out representation. **That claim is withdrawn.** It is false for the LP we
actually solve.

Let \(M_{sb}=\mathbf 1[\pi_s\ge p_b]\) be the clearing mask, \(w_s\) the
scenario weights, and \(V\) the continuation value. With discharge only, the
post-interval energy is

\[
E'_s=E_t-rac{\Delta t}{\eta_d}\sum_b M_{sb}q_b,
\]

and the objective is

\[
J(q)=\sum_s w_s\left[
\Delta t(\pi_s-w)\sum_b M_{sb}q_b+V(E'_s)

ight].
\]

Differentiating with respect to the offered quantity in band \(b\),

\[
oxed{
rac{\partial J}{\partial q_b}
=
\Delta t\sum_s w_s M_{sb}
\left[
(\pi_s-w)-rac{V'(E'_s)}{\eta_d}

ight].
}
\]

The continuation term is a **scenario-weighted average of \(V'(E'_s)\) over the
scenarios in which band \(b\) clears**. Bands with different clearing sets
therefore have different effective continuation costs even when \(V\) is
state-only. The reserve-dual step \(s_b\) is not the relevant object on its own;
the interaction between \(M_{sb}\) and the reserve-incidence matrix \(H_{kb}\)
is.

This reopens the representation question as an **inverse optimization** problem:

> Given a shielded bid \(q^R\) at a collection of states, does there exist a
> concave continuation value \(V\) such that \(q^R\) is optimal in the
> unshielded feasible set?

Let \(g_s\) be a subgradient of \(V\) at \(E'_s(q^R)\). Because \(V\) is concave,

\[
V(E'_s(q))\le V(E'_s(q^R))+g_s\left(E'_s(q)-E'_s(q^R)
ight).
\]

Thus a sufficient and necessary condition (for a concave \(V\) with those
subgradients) is the linear support condition

\[
oxed{
c^	op(q-q^R)
+
\sum_s w_s g_s\left(E'_s(q)-E'_s(q^R)
ight)
\le 0
\qquad
orall q\in\mathcal Q_0,
}
\]

where \(c_b=\Delta t\sum_s w_s M_{sb}(\pi_s-w)\). Concavity across the finite
set of points \(E'_{i,s}\) is imposed by the subgradient inequalities

\[
V_{i,s}\le V_{j,t}+g_{j,t}(E'_{i,s}-E'_{j,t})
\qquadorall (i,s),(j,t).
\]

If the resulting linear system is feasible, a piecewise-linear concave value
function reproduces the shielded bid on the sampled states. If it is infeasible,
no concave value in this class can. This is the exact test implemented in
`scripts/v31_representability.py`; it is the correct replacement for the
withdrawn step condition.

The test is finite-dimensional and exact for the restricted LP (fixed scenarios,
no CVaR, discharge-only). It is a research target, not yet a theorem about the
full CVaR LP.

## 5. Empirical status of the corrected test

The earlier 1,836-state step-range test is **not evidence** for or against
representability, because it measured the wrong object. V31 fixed a concavity
indexing bug and produced an apparent one-sided counterexample; V32 showed that
pair is not jointly shield-realizable. The correct two-sided test
(shielded-common-feasible and unshielded-infeasible) finds **0 genuine gaps in
22,734 pairs**, including bounded marginal-value classes. See
`reports/v32/README.md`.

### 5.2 Fixed versus state-dependent protection

V33 closes the scope. A three-band, three-scenario **state-dependent** shield
has a genuine gap: low state unshielded \(q=(5,0,0)\), high state
\(q_1+q_2\le0\) target \(q=(0,0,5)\), both generated by \(V_0=0\) under the
shield, but no common concave value reproduces both unshielded. The analytic
certificate is \(V(6)-V(1)\le750\) and \(V(15)-V(10)\ge1750\), contradicting
concavity. In contrast, a **fixed reserve ladder** \(Hq\le E\mathbf1-R\) shows
0 gaps in 2,458 scanned cells. The structural obstruction is therefore a
property of state-dependent absolute caps, not of the deployed fixed ladder.

## 6. Limits

- The representation result is local and first-order. It does not characterize
  global trajectory equivalence or the full optimal value function.
- Dual degeneracy can make \(s_b\) non-unique; the test uses the selected LP
  duals.
- The contamination bound is a model-relative accounting rule, not a
  distribution-free guarantee.
- The empirical CABS failure is specific to causal trailing-history
  abstention; it does not refute the performance-difference identity.

## References

1. R. T. Rockafellar and S. Uryasev. Optimization of conditional
   value-at-risk. *Journal of Risk* 2(3):21–41, 2000.
2. A. Ben-Tal, L. El Ghaoui and A. Nemirovski. *Robust Optimization*.
   Princeton University Press, 2009.
3. R. Laroche, P. Trichelair and R. Tachet des Combes. Safe policy improvement
   with baseline. ICML 2019.
4. D. Bertsekas. *Nonlinear Programming*. Athena Scientific, 1999.
5. S. Boyd and L. Vandenberghe. *Convex Optimization*. Cambridge University
   Press, 2004.
