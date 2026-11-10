# V30: Advantage certificates and when a shield is not a value function

**Status:** theory note for the V30 prototype. It gives (i) the paired
baseline-relative advantage used by CABS, (ii) the contamination-robust bound
used to price the spike option, and (iii) a KKT characterization of when a
price-contingent reserve ladder can be replaced by a state-only continuation
value. The negative CABS result is reported separately in `reports/v30/README.md`.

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

## 4. When is a shield equivalent to a continuation value?

The representation question is the most distinctive mathematical object in the
V30 direction.

Write the bid LP in reduced form over discharge bands \(b\) with price
\(p_b\). Let \(q_b\) be the discharge quantity, \(E\) the current energy,
\(\lambda\) the dual of the energy-balance constraint, and \(\mu_k\ge0\) the
dual of the reserve row at threshold \(\tau_k\). The reserve row restricts
discharge in bands priced below \(\tau_k\). The reduced cost of band \(b\) is

\[
c_b
=
-(p_b-w)+\lambda+s_b,
\qquad
s_b=\sum_{k:\,p_b<\tau_k}\mu_k .
\]

A band is active (used in the bid) when \(c_b=0\), and inactive when
\(c_b>0\), under the usual nondegeneracy conditions.

A state-only continuation value \(V(E')\) enters the same reduced cost through
its marginal \(V'(E')\), which is **common to all bands** at a given state. A
reserve ladder enters through the step function \(s_b\), which is
**band-conditional**. Therefore:

**Proposition 1 (local representation gap).** Fix a state \(s\) and a reserve
ladder \(R\). Suppose the reserve rows bind at two thresholds and the active
discharge bands include \(b,b'\) with

\[
s_b\ne s_{b'}.
\]

Then no state-only continuation value \(V'\) can reproduce the same optimal bid
at \(s\): any common marginal \(V'(E')\) can match at most one of the two
active-band first-order conditions.

*Proof.* At an optimum with active bands \(b,b'\), both reduced costs vanish:
\(-(p_b-w)+\lambda+s_b=0\) and \(-(p_b-w)+\lambda+s_{b'}=0\). A value-only
model replaces \(s_b,s_{b'}\) by a common \(V'(E')\). If \(s_b\ne s_{b'}\),
the two equations cannot both hold for one common marginal. \(\square\)

**Corollary 1 (constant-step case).** If \(s_b\) is constant on the active band
set, a value model with local marginal \(V'(E')=\lambda+s\) reproduces the
first-order conditions at that state. Global equivalence additionally requires
the constructed marginal to be integrable to a concave value function and the
LP tightening certificate to hold along the trajectory.

**Corollary 2 (band-zero).** If the reserve dual is positive only above the
highest active band, \(s_b\) is constant (zero) on the active set; the shield is
locally value-equivalent. If a positive dual applies to an active band and a
zero dual to another active band, the shield is not value-equivalent. This is
the band-conditional version of the V26 band-zero condition.

The result is local and first-order; it assumes strict complementarity and a
stable active set. It is not a global dynamic equivalence theorem. Its content
is the **step-function object**: a reserve ladder is a band-conditional
marginal-value instrument, while a state-only critic is a common-marginal
instrument. The two coincide only on states where the reserve dual's step is
flat across the bands that actually clear.

## 5. Empirical test

For each interval, the LP diagnostics give the reserve duals
\(\mu_k\) and the active bid bands. We compute
\(\operatorname{range}_b s_b\) over active generation bands. A positive range
is direct evidence that the state-only value representation cannot reproduce
the bid at that state; a zero range is consistent with local equivalence.

The test is implemented in `scripts/v30_representation_gap.py` on the events
and ladders that separate most strongly. It reports the fraction of intervals
with a nonzero step range and the number of binding reserve rows.

## 5.1 Empirical status

The local obstruction was not observed in the V30 sample: the step range was
zero in all 1,836 sampled states, even when multiple reserve rows bound. The
active generation set was one-sided, so a state-only value could match the local
first-order conditions. This does not refute Proposition 1; it identifies the
empirical failure as **global and temporal**, not a local dual identity. The
representation question must be posed for the policy map across states, not for
one KKT system.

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
