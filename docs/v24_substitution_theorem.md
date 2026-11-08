# The reserve–learning substitution theorem

**Status:** V24 theory note. This document derives the mechanism behind the V21–V24
empirical observation that explicit inventory protection substitutes for learned
inventory valuation.

The theorem is deliberately stated for a **one-step discharge decision** with a
differentiable continuation value. This is the economic core. The scenario LP is
a risk-weighted implementation of the same KKT mechanism; the extension and its
limits are stated in §7.

## 1. Model and assumptions

Consider one five-minute interval. The battery enters with energy \(E\) MWh, faces
energy price \(p\) AUD/MWh, and has discharge efficiency \(\eta_d\in(0,1]\),
degradation cost \(w\ge0\) AUD/MWh, and interval length \(\Delta t>0\) h. Charging
is fixed at zero for the discharge decision (the shield does not constrain
charging). The controller chooses discharge \(d\ge0\) MW.

The next energy is

\[
E'=E-\frac{d\,\Delta t}{\eta_d}.
\]

The continuation value is \(V:[0,\bar E]\to\mathbb R\), assumed increasing,
concave and differentiable, with marginal value

\[
\lambda(E')=V'(E').
\]

The one-step objective is

\[
J(d)=(p-w)d\Delta t+V\!\left(E-\frac{d\Delta t}{\eta_d}\right).
\]

Let \(d_{\max}^{\mathrm{phys}}=E\eta_d/\Delta t\) be the physical discharge
limit. For a reserve \(R\ge0\), the shield is

\[
d\le d_R\triangleq \frac{(E-R)\eta_d}{\Delta t},
\qquad E\ge R.
\]

If \(E<R\), the right-hand side is zero and ordinary discharge is prohibited by
the shield.

Define the **market marginal revenue per MWh of battery energy**

\[
A\triangleq \eta_d(p-w).
\]

The units are AUD per MWh of stored energy: \(p-w\) is AUD per MWh delivered,
and \(\eta_d\) converts delivered MWh to stored MWh.

## 2. Unconstrained discharge

Differentiate the objective:

\[
J'(d)
=\Delta t\left[(p-w)-\frac{\lambda(E')}{\eta_d}\right].
\]

If \(p\le w\), \(J'(d)\le0\) and the unconstrained optimum is \(d^*=0\). For
\(p>w\), the interior first-order condition is

\[
\boxed{\lambda(E-d^*\Delta t/\eta_d)=\eta_d(p-w)=A.}
\]

Because \(V\) is concave, \(\lambda\) is nonincreasing and the condition
characterizes the unique maximizer when it is interior. If the physical limit
binds, \(d^*=d_{\max}^{\mathrm{phys}}\).

## 3. Shielded discharge

The shielded optimum is

\[
\boxed{d_R=\min\{d^*,d_R^{\mathrm{shield}}\},}
\qquad d_R^{\mathrm{shield}}=\frac{(E-R)\eta_d}{\Delta t}.
\]

There are two cases.

### Case A: shield slack

If \(d^*\le d_R^{\mathrm{shield}}\), then \(d_R=d^*\). In a neighborhood of
\(R\), the optimal action is unchanged, so

\[
\frac{\partial J_R}{\partial R}=0,
\qquad \mu_R=0,
\]

where \(J_R\) is the optimal shielded value and \(\mu_R\) is the KKT multiplier
of the shield row.

### Case B: shield binds

If \(d^*>d_R^{\mathrm{shield}}\), then

\[
d_R=\frac{(E-R)\eta_d}{\Delta t},
\qquad E'=R,
\]

and

\[
J_R=(p-w)(E-R)\eta_d+V(R).
\]

Differentiating with respect to \(R\),

\[
\frac{\partial J_R}{\partial R}
=-(p-w)\eta_d+\lambda(R)
=\lambda(R)-A.
\]

Since the shield binds, the unconstrained action wants at least as much
discharge, so \(A\ge\lambda(R)\), with equality only in the degenerate
boundary case. Therefore the **shadow price of protection**, i.e. the
marginal value of relaxing the floor by one MWh, is

\[
\boxed{
\pi_R\triangleq-\frac{\partial J_R}{\partial R}
=\max\{0,A-\lambda(R)\}.
}
\]

The corresponding LP multiplier for the constraint
\(g(d)=d-d_R^{\mathrm{shield}}\le0\) is

\[
\boxed{
\mu_R
=J'(d_R)
=\frac{\Delta t}{\eta_d}\bigl(A-\lambda(R)\bigr)_+.
}
\]

The multiplier is AUD per MW of discharge capacity; \(\pi_R\) is AUD per MWh
of stored energy.

## 4. KKT and complementarity

The one-step problem is

\[
\max_{d}\quad (p-w)d\Delta t+V(E-d\Delta t/\eta_d)
\quad\text{subject to}\quad
d-d_R^{\mathrm{shield}}\le0.
\]

The KKT conditions are

\[
\mu_R\ge0,\qquad
d_R\le d_R^{\mathrm{shield}},\qquad
\mu_R\bigl(d_R-d_R^{\mathrm{shield}}\bigr)=0,
\]

with

\[
\mu_R=
\begin{cases}
0, & d^*\le d_R^{\mathrm{shield}},\\[2mm]
\dfrac{\Delta t}{\eta_d}\bigl(A-\lambda(R)\bigr), & d^*>d_R^{\mathrm{shield}}.
\end{cases}
\]

This is the formal **substitution** statement:

- if \(\mu_R=0\), the shield is slack and the learned marginal value
  \(\lambda(R)\) determines the discharge action;
- if \(\mu_R>0\), the shield binds and the action is fixed by \(R\); the learned
  value no longer determines ordinary discharge. The multiplier
  \(\pi_R=A-\lambda(R)\) is the price of that substitution.

Equivalently, in the binding region,

\[
\boxed{
\mu_R>0
\quad\Longleftrightarrow\quad
\lambda(R)<A,
}
\]

and the learned value enters the reserve price only through the gap
\(A-\lambda(R)\).

## 5. Integral decomposition of the protected value

Assume the shielded value is differentiable in \(R\) except at isolated kinks.
From \(\partial J_R/\partial R=-\pi_R\),

\[
\boxed{
J_R(V)
=J_0(V)-\int_0^R \pi_r(V)\,dr
=J_0(V)-\int_0^R \bigl(A-\lambda(r)\bigr)_+\,dr,
}
\]

where \(J_0(V)\) is the unconstrained value at \(R=0\). If \(R>E\), the
right-hand side is flat and the integral truncates at \(E\); the formula above
assumes \(R\le E\). This decomposes the shielded value into:

1. the unconstrained value of the learned continuation function; minus
2. the **protection cost**, the integral of the shadow price over the binding
   floors.

For two continuation values \(V_L,V_H\), the shielded gap is

\[
\boxed{
J_R(V_L)-J_R(V_H)
=
\bigl[J_0(V_L)-J_0(V_H)\bigr]
-
\int_0^R
\Bigl[
\bigl(A-\lambda_L(r)\bigr)_+
-
\bigl(A-\lambda_H(r)\bigr)_+
\Bigr]dr.
}
\]

The first bracket is the unconstrained learning premium. The second is the
**substitution offset** created by the shield. A learned value can have a large
unconstrained advantage and still produce a small shielded advantage if its
protection cost is correspondingly larger.

## 6. Corollaries

### Corollary 1 (action substitution)

If the shield binds for both \(V_L\) and \(V_H\), then

\[
d_R(V_L)=d_R(V_H)=\frac{(E-R)\eta_d}{\Delta t}.
\]

The learned value cannot change ordinary discharge in the binding region.
It can only change the value of the residual inventory and any unconstrained
charging decision.

### Corollary 2 (value gap at the floor)

If the shield binds for both value functions, then

\[
\boxed{
J_R(V_L)-J_R(V_H)=V_L(R)-V_H(R).
}
\]

The shielded value gap is exactly the value-function gap at the protected
inventory level \(R\). Differences in the value functions elsewhere do not
enter the one-step comparison.

### Corollary 3 (bounded influence)

For any two value functions, even when one shield is slack and the other binds,

\[
\boxed{
\bigl|J_R(V_L)-J_R(V_H)\bigr|
\le
\sup_{E'\in[0,\bar E]}\bigl|V_L(E')-V_H(E')\bigr|.
}
\]

The shield cannot amplify a value-function error; it can only restrict the
set of actions through which that error is expressed.

### Corollary 4 (reserve shadow price)

The marginal value of relaxing the shield is the positive gap between the
market net marginal revenue and the learned marginal value:

\[
\boxed{
\pi_R=(A-\lambda(R))_+,
\qquad
A=\eta_d(p-w).
}
\]

When \(\lambda(R)\ge A\), the shield has zero marginal value: the learned value
already wants to retain at least \(R\), so the floor is not binding. When
\(\lambda(R)<A\), the floor binds and its marginal value is the gap.

## 7. Multi-threshold and scenario extensions

### 7.1 Price-contingent ladder

For thresholds \(\tau_1<\cdots<\tau_K\) and floors
\(R_1\ge\cdots\ge R_K\), the shield rows are

\[
\frac{\Delta t}{\eta_d}\sum_{b:p_b<\tau_k}q_{d,b}
\le \max(0,E-R_k).
\]

For a realized price \(p<\tau_K\), define the active total floor

\[
k(p)=\min\{k:p<\tau_k\},
\qquad R(p)=R_{k(p)}.
\]

The one-step theorem applies with \(R=R(p)\) on the price-band total row. The
nested lower-threshold rows can tighten lower-band subsets further, so the
realized protection can be stronger than \(R(p)\); it is never weaker. Above
\(\tau_K\), no additional total floor is guaranteed. The ladder is a nested
**band-conditional** guarantee, not a physical state floor: a band above a
threshold can still clear and consume the reserve. The V25 timeline shows this
in January 2026, where the battery falls below the max-dual floor during a
spike above 15,000 AUD/MWh.

### 7.2 Scenario LP and CVaR

Let \(J(R)\) be the optimal value of the scenario LP. Let \(y\) be the dual of
the shield row in **AUD per MWh of right-hand-side energy**, and let

\[
\mu=\frac{\Delta t}{\eta_d}\,y
\]

be the corresponding **AUD per MW** multiplier of the normalized discharge
constraint. The envelope theorem gives

\[
\boxed{
\frac{\partial J}{\partial R}=-y,
\qquad
\pi_R=-\frac{\partial J}{\partial R}=y\ge0.
}
\]

The units matter: \(y\) is AUD/MWh, \(\mu\) is AUD/MW, and
\(\mu=(\Delta t/\eta_d)y\). A statement such as
\(\partial J/\partial R=-\mu\) is dimensionally wrong unless \(\mu\) is
redefined as the energy-unit dual.

For the risk-neutral mean objective, if the same active shield row is binding
and the active continuation cut is unique, the scenario gap is

\[
y_s=\bigl(\eta_d(p_s-w)-\lambda_s(R)\bigr)_+,
\]

and the aggregate dual is a risk-weighted combination of the scenario gaps
under additional common-band assumptions. For the mean–CVaR objective, write
\(\nu_s\ge0\) for the CVaR-row duals. Stationarity in \(z_s\) and \(\zeta\)
gives nonnegative effective weights

\[
w_s=\frac1S+\nu_s\ge0,
\qquad
\sum_s w_s=1+\beta.
\]

The weights are not signed; the scenario **net gaps**
\(\eta_d(p_s-w)-\lambda_s(R)\) can be signed. For a shared reserve row the
exact scalar equality
\(y=\sum_s w_s(A_s-\lambda_s(R))_+\) does not hold in general: the row
constrains offered band quantities, not scenario dispatch, and the
decomposition is not unique at a degenerate optimum. The defensible statement
is that the full-LP dual is the exact local sensitivity, and the risk-weighted
scenario sum is an interpretation under additional assumptions.

Two boundary cases matter. First, the code uses
\(b=\max(0,E-R)\). If \(R>E\), the right-hand side is flat, so
\(\partial J/\partial R=0\) even when the RHS shadow price \(y\) is positive; at
\(R=E\) the left derivative is \(-y\) and the right derivative is zero. The
integral decomposition should therefore be truncated:

\[
J(R)=J(0)-\int_0^{\min(R,E)}\pi_r\,dr.
\]

Second, the positive part \(y=(A-\lambda(R))_+\) requires the reserve row to be
the marginal discharge constraint. If the battery power limit binds first, the
reserve row is slack and \(y=0\). The power-limited corollary in
`docs/v25_full_lp_duals.md` states the condition
\((E-R)\eta_d/\Delta t<\bar q_d\).

The one-step theorem is therefore the **mechanism**, while the full scenario LP
is its risk-weighted numerical implementation and the exact dual is the LP
sensitivity.

## 8. Numerical validation

### 8.1 Closed-form test

Use

\[
V(E)=aE-\frac{b}{2}E^2,
\qquad
\lambda(E)=a-bE,
\]

with \(a>0,b>0\), and choose parameters such that the unconstrained discharge
is interior. The first-order condition gives

\[
E'=E-\frac{d^*\Delta t}{\eta_d}
=\frac{a-A}{b},
\qquad
d^*=\frac{\eta_d}{\Delta t}\left(E-\frac{a-A}{b}\right).
\]

The shielded action is \(d_R=\min(d^*,d_R^{\mathrm{shield}})\). A centered
finite difference of \(J_R\) in \(R\) matches
\(\pi_R=(A-\lambda(R))_+\) in the binding region and zero in the slack region.
The test file `tests/test_substitution_theorem.py` verifies this, including the
action-substitution and value-gap corollaries.

### 8.2 Empirical illustration

Using the learned critic slices in `website/dynamics_data.json`, with
\(R=6\) MWh, \(w=10\) AUD/MWh and \(\eta_d=0.94868\):

| Context | Lagged price | \(A=\eta_d(p-w)\) | \(\lambda(6)\) | \(\pi_6=(A-\lambda(6))_+\) | Regime |
|---|---:|---:|---:|---:|---|
| Oct 2026, 1 h before spike | 299.81 | 274.9 | 106.3 | **168.6** | binding |
| Jun 2025, 1 h before spike | 299.99 | 275.1 | 91.3 | **183.8** | binding |
| Nov 2026, fresh holdout | 99.02 | 84.5 | 80.8 | **3.7** | nearly binding |
| Dec 2025, calm midday | 35.46 | 24.2 | 82.1 | 0.0 | slack |
| Jul 2025, negative trough | −20.37 | −28.8 | 83.2 | 0.0 | slack |

This is exactly the substitution pattern: in the high-price stress contexts the
learned marginal value is far below the market opportunity, so the shield binds
and the learned value cannot set ordinary discharge; in calm or negative-price
contexts the shield is slack and the learned value determines the action.

![Substitution figure](fig_substitution.png)

## 9. What the theorem does and does not claim

**It does:**

- explain why a binding inventory shield makes ordinary discharge independent of
  the learned value;
- identify the exact shadow price of protection, \((A-\lambda(R))_+\);
- decompose the shielded value into unconstrained value minus protection cost;
- bound the shielded value gap by the value-function gap at the floor;
- extend the mechanism to a multi-threshold shield and a scenario-LP dual.

**It does not:**

- prove that the learning premium is monotone in \(R\) for every value function;
  that requires additional ordering assumptions;
- claim that the learned value is useless everywhere; it matters when the shield
  is slack and for charging/residual inventory;
- replace the full scenario-LP or market-clearing model;
- claim that the empirical V21/V24 windows are an independent statistical test
  of the theorem. They are a consistency check.

The empirical monotonic decline in the learning premium is therefore a
**consequence of the mechanism under the observed value functions**, not a
universal law. The theorem explains why the decline is possible and what its
shadow price is.

## References

1. D. P. Bertsekas. *Nonlinear Programming*, 2nd ed. Athena Scientific, 1999.
   KKT conditions and sensitivity analysis.
2. S. Boyd and L. Vandenberghe. *Convex Optimization*. Cambridge University
   Press, 2004. Lagrange duality and perturbation/sensitivity, §5.5–5.6.
3. R. T. Rockafellar and S. Uryasev. “Optimization of Conditional
   Value-at-Risk.” *Journal of Risk* 2(3):21–41, 2000.
4. D. P. Bertsekas. *Dynamic Programming and Optimal Control*, Vol. I.
   Athena Scientific.
5. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*,
   2nd ed. MIT Press, 2018.
6. V. Yinjun-Wang and M. Udell. “Battery Bidding under Price Uncertainty in
   Wholesale Electricity Markets.” arXiv:2606.14050, 2026.
7. Y. Wu, M. Yi, B. Xu and J. Anderson. “Online Energy Storage Arbitrage under
   Imperfect Predictions: A Conformal Risk-Aware Approach.” E-Energy ’26,
   arXiv:2511.01032, 2026.
8. N. Abudurexiti. “A Finite-Candidate Distributionally Robust Tri-Objective
   Newsvendor Model for Energy Storage Capacity Reservation.” arXiv:2607.05372,
   2026.
9. T. Tapia and Y. Dvorkin. “Reachability Guarantees for Energy Arbitrage.”
   arXiv:2601.12081, 2026.
10. P. Imannezhad, M. Soederberg, N. Todorova and P. Wild. “Risk-aware battery
    arbitrage optimization using quantile-based price forecast error
    adjustment.” *Applied Energy* 427:128794, 2027. DOI
    10.1016/j.apenergy.2026.128794.
