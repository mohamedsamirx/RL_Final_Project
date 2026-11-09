# V26: Protection caps the value of learning

**Status:** theory note. This note proves an exact band-level condition for the
six-band scenario LP with a nested price-contingent reserve ladder, and derives
the **protection–learning substitution cap**: the set of bid bands whose price
or quantity can depend on the continuation-value critic shrinks as the ladder
deepens. The result is a composition of LP duality, complementarity, and the
V22 band-conditional guarantee. It is not a global dynamic regret theorem.

## 1. Setup

The scenario LP maximizes, over discharge quantities \(q_{d,b}\ge0\), charge
quantities \(q_{c,b}\ge0\), hypograph variables \(z_s\), CVaR variables
\(\zeta,u_s\ge0\),

\[
\sum_s w_s\left[\sum_b C_{d,s,b}q_{d,b}+\sum_b C_{c,s,b}q_{c,b}+z_s\right]
-\beta\zeta-\frac{\beta}{\alpha S}\sum_s u_s,
\]

where \(C_{d,s,b}=(p_s-w)\Delta t\,\mathbf 1[p_s\ge p_{d,b}]\),
\(C_{c,s,b}=(-p_s-w)\Delta t\,\mathbf 1[p_s\le p_{c,b}]\),
\(w_s=1/S+\nu_s\), and \(\nu_s\ge0\) is the CVaR-row dual. The reserve ladder
imposes, for each threshold \(\tau_k\) and reserve \(R_k\),

\[
\frac{\Delta t}{\eta_d}\sum_{b:\,p_{d,b}<\tau_k}q_{d,b}\le E-R_k.
\]

The band incidence is strict: a band priced at \(p_{d,b}\) is masked by row
\(k\) only if \(p_{d,b}<\tau_k\). For the six-band grid
\(85,150,350,1500,5000,15000\) and thresholds \(350,1500,5000,15000\):

| discharge band | active reserve rows |
|---:|---|
| 85 | 350, 1500, 5000, 15000 |
| 150 | 350, 1500, 5000, 15000 |
| 350 | 1500, 5000, 15000 |
| 1500 | 5000, 15000 |
| 5000 | 15000 |
| 15000 | none |

The highest band is never protected. The 350 band is not in the 350 row. Both
are consequences of the band-conditional guarantee \(E_{t+1}\ge R_k\) only when
the realized price is below \(\tau_k\).

## 2. Exact band stationarity

Let \(\mu_k\ge0\) be the reserve-row multiplier,
\(\alpha_{s,k}\ge0\) the hypograph-cut multiplier, and
\(\kappa_d,\gamma_b,\rho_b\ge0\) the capacity, band-bound and reduced-cost
terms. Stationarity in \(q_{d,b}\) gives

\[
\boxed{
\sum_s w_s C_{d,s,b}
=
\underbrace{\frac{\Delta t}{\eta_d}\sum_{k:\,p_{d,b}<\tau_k}\mu_k}_{\mathcal R_b}
+
\underbrace{\frac{\Delta t}{\eta_d}\sum_{s,k}\alpha_{s,k}a_k
\mathbf 1[p_{d,b}\le p_s]}_{\Lambda_b}
+\kappa_d+\gamma_b-\rho_b,
}
\tag{1}
\]

with \(\rho_b q_{d,b}=0\). The first term is the **band-specific reserve
opportunity cost** in AUD/MW:

\[
\boxed{\mathcal R_b=\frac{\Delta t}{\eta_d}\sum_{k:\,p_{d,b}<\tau_k}\mu_k.}
\tag{2}
\]

The second term is the critic/cut term \(\Lambda_b\ge0\), assuming the
supporting-hyperplane slopes satisfy \(a_k\ge0\).

## 3. The band-zero proposition

**Proposition 1 (exact band-zero condition).** Fix an optimal dual. If

\[
\boxed{
\mathcal R_b+\Lambda_b+\kappa_d+\gamma_b
>
\sum_s w_s C_{d,s,b},
}
\tag{3}
\]

then \(q_{d,b}^*=0\) and the bid in band \(b\) is pinned by the constraints, not
by the critic.

*Proof.* Complementary slackness in \(q_{d,b}\) gives
\(q_{d,b}^*(\mathcal R_b+\Lambda_b+\kappa_d+\gamma_b-\rho_b-\sum_s w_s C_{d,s,b})=0\).
If the bracket is strictly negative, \(q_{d,b}^*=0\). \(\square\)

**Corollary 1 (reserve-only dominance).** If
\(\mathcal R_b>\sum_s w_s C_{d,s,b}\), then \(q_{d,b}^*=0\) for **every**
admissible critic with \(a_k\ge0\), because \(\Lambda_b\ge0\). The reserve
multiplier has priced the band out of the money before the critic is
consulted.

This corrects a natural but false statement: it is **not** true that
"reserve multipliers exceeding the critic's marginal value" pin the band. The
reserve cost and the critic cost are both nonnegative and **add** in (1). The
correct threshold is total opportunity cost versus gross marginal revenue.

**Corollary 2 (substitution cap).** Define the critic-sensitive band set

\[
B_{\mathrm{critic}}
=
\left\{
b:\ \mathcal R_b(\mu)+\Lambda_b(a)
<\sum_s w_s C_{d,s,b}-\kappa_d-\gamma_b
\right\}.
\tag{4}
\]

Then any band outside \(B_{\mathrm{critic}}\) has a zero optimal quantity
regardless of the critic. The economic value of any continuation-value model is
therefore confined to \(B_{\mathrm{critic}}\). The **prediction** is that a
deeper ladder binds more rows, raises \(\mathcal R_b\), and shrinks
\(B_{\mathrm{critic}}\). This monotonicity is not proved in general: changing
\(R\) can change the active set and the duals. It is an economic hypothesis
tested by the information and bid-invariance sweeps. The exact statement is the
band-zero condition (3); the substitution curve is its empirical consequence.

**Corollary 3 (one-step V24 reduction).** With one scenario, one discharge
band, no CVaR, and a binding shield below the power limit,
(1) becomes

\[
(p-w)\Delta t=\frac{\Delta t}{\eta_d}(\mu+\lambda),
\qquad
\mu=\eta_d(p-w)-\lambda=A-\lambda.
\]

If \(\lambda<A\), the shield binds and the action is
\(q^*=(E-R)\eta_d/\Delta t\), independent of the critic; the critic only
changes the multiplier. If \(\lambda\ge A\), the row is slack, \(\mu=0\), and
the critic determines the action. This is exactly the V24 substitution
identity, now embedded in the full LP.

## 4. What the cap does and does not say

- **Exact for a fixed dual and a stable active set.** The multiplier
  \(\mu_k\) is a local sensitivity. At an active-set change the linear formula
  fails by an oscillation term; the band-zero condition (3) is still exact for
  the optimal dual at that LP, but the comparative static "deepen \(R\)" is
  local.
- **Nonunique duals.** At a degenerate optimum the reserve multiplier is a
  convex set. The one-sided derivatives are \(-\max\mu_k\) (tightening) and
  \(-\min\mu_k\) (relaxing). HiGHS returns one vertex. The condition (3) is
  therefore a statement about the selected dual, not about every dual in the
  set.
- **No global dynamic regret.** The cap bounds the *one-LP* influence of the
  critic. A critic can still change the state of charge, and therefore future
  LPs. The correct cumulative statement is occupancy-weighted, not a count of
  updates:
  \[
  |J(\pi')-J(\pi)|
  \le
  \sum_t \mathbb E_{s_t\sim d_{\pi'}}
  \left[\sum_k|\Delta R_{k,t}|\,\mu_{k,t}^{\max}
  \mathbf 1\{k\in I_t\}\right]+\mathcal B,
  \]
  where \(I_t\) is the identified set (binding, above floor, power-unconstrained,
  nondegenerate) and \(\mathcal B\) collects active-set boundary terms.
- **The guarantee is safety, not performance.** The band-zero proposition says
  where the critic cannot act; it does not say the shield is revenue-optimal.

## 5. The identified set and the DC-PCIS null

Define

\[
I_t=\left\{k:\ \text{row }k\text{ tight},\ E_t>R_k,\ 
\frac{(E_t-R_k)\eta_d}{\Delta t}<\bar q_d,\ 
\mu_k\text{ unique/nonzero}\right\}.
\tag{5}
\]

Outside \(I_t\): a slack row has \(\mu_k=0\); below the floor the RHS
\(\max(0,E-R_k)\) is locally flat, so the right derivative is zero; a
power-limited row is slack because the power constraint binds first; a
degenerate row has a set-valued multiplier. The V25.3/V26 gate is exactly
(i)–(iii).

**Corollary 4 (DC non-attainability, heuristic).** A dual-calibrated fixed
point \(\pi_k=\kappa\sigma_k>0\) requires \(\pi_k>0\), hence row \(k\) binds,
hence \(\mathcal R_b>0\) for every band below \(\tau_k\). The reserve cost is
then already pricing those bands, so the critic's influence is reduced exactly
where the fixed point is supposed to operate. Moreover, \(\pi_k\) is piecewise
constant in \(R_k\) (a dual), while \(\kappa\sigma_k(R_k)\) varies continuously
with the critic; a positive intersection is non-generic. This is a
non-genericity argument, not a theorem: the active set can change, and the
critic can still act in the unmasked bands. The observed 26/2,304 activation
rate is consistent with this geometry, not a proof of it.

## 6. Empirical protocol

1. **Information–protection sweep.** For scalar \(R\in\{0,2,\ldots,20\}\),
   evaluate the same LP with no value, four hand values, a high-scarcity hand
   value, and the ten-critic ensemble. The spread across value models is the
   value of the continuation value at depth \(R\). Prediction: it shrinks with
   \(R\).
2. **Bid-invariance sweep.** At the same state (the hand controller's energy
   trajectory), compare the bid under the hand value and the learned ensemble.
   Measure the identical-bid fraction and the band distance as a function of
   \(R\). Prediction: identical fraction rises, band distance falls.
3. **Identified-set audit.** Perturb every reserve row across binding,
   above-floor, below-floor and power-limited states; compare the dual with
   left/right finite differences. V26 result: 767 cases, 448 identified, mean
   relative error \(4.6\times10^{-13}\), maximum \(8.4\times10^{-12}\), zero
   kinks. The bid-level sweep finds the deep-shield cap is exact (R=20 makes the
   generation bid identical across value models), but the approach is
   non-monotone at moderate depth because the active set changes. The cap is a
   set statement, not a monotone curve.
4. **Selection fragility.** On the three-event shield block, adding April flips
   the hand choice from 6/4/2/0 to 2/2/1/0; two of three leave-one-event-out
   pairs select the mild ladder. Severe validation is not sufficient. The
   selection bound below explains why three events cannot settle the choice.
5. **Selection bound.** The standard uniform bound at \(n=3\), \(K=24\),
   \(B=20{,}000\) is 42,792 AUD for a 1,567 AUD effect. The V26 shield block is
   not large enough to certify the effect; paired differences and a smaller
   candidate class are the practical levers. Report the bound, not a false
   claim of confirmation.

## 7. Classical versus project-specific

**Classical.** LP duality and envelope sensitivity (Bertsekas 1999;
Boyd & Vandenberghe 2004, §5.5–5.6); complementarity and active-set
partition (Rockafellar 1970); CVaR linearization (Rockafellar & Uryasev 2000);
cut-based storage value and SDDP (Pereira & Pinto 1991; Philpott & Guan 2008);
risk-averse DP (Ruszczyński 2010); commodity storage (Secomandi 2010); ADP
bidding (Jiang & Powell 2015); uniform convergence (Hoeffding 1963);
performance-difference/occupancy (Puterman 1994).

**Project-specific.** The nested price-contingent ladder on the **bid curve**
rather than a physical SOC floor; the strict band incidence table; the
identified set with the power-limit and below-floor cases in a five-minute NEM
LP; the empirical protection–learning substitution curve; and the
non-attainability of the dual-calibrated fixed point.

**Closest prior art.** Wu, Yi, Xu & Anderson (2026) calibrate a conformal set on
the learned marginal opportunity value and dispatch conservatively inside it;
Wang & Udell (2026) prove a mean–CVaR bid-curve condition comparing a
risk-adjusted conditional marginal value with an opportunity-cost dual on the
SoC row. The V26 contribution is not the value-matching idea; it is the
**band-level cap on where any critic can act**, its monotonicity in ladder
depth, and the measured substitution curve on NEM data.

## 8. References

1. D. P. Bertsekas. *Nonlinear Programming*, 2nd ed. Athena Scientific, 1999.
2. S. Boyd and L. Vandenberghe. *Convex Optimization*. Cambridge University
   Press, 2004, §5.5–5.6.
3. R. T. Rockafellar. *Convex Analysis*. Princeton University Press, 1970.
4. R. T. Rockafellar and S. Uryasev. “Optimization of Conditional
   Value-at-Risk.” *Journal of Risk* 2(3):21–41, 2000.
5. M. V. F. Pereira and L. M. V. G. Pinto. “Multi-stage stochastic optimization
   applied to energy planning.” *Mathematical Programming* 52:359–375, 1991.
6. A. B. Philpott and Z. Guan. “On the convergence of stochastic dual dynamic
   programming and related methods.” *Operations Research Letters*
   36(4):450–455, 2008.
7. A. Ruszczyński. “Risk-averse dynamic programming for Markov decision
   processes.” *Mathematical Programming* 125(2):235–261, 2010.
8. N. Secomandi. “Optimal commodity trading with a capacitated storage asset.”
   *Management Science* 56(3):449–467, 2010.
9. D. R. Jiang and W. B. Powell. “Optimal hour-ahead bidding in the real-time
   electricity market with battery storage using approximate dynamic
   programming.” *INFORMS Journal on Computing* 27(3):525–543, 2015.
10. V. Yinjun-Wang and M. Udell. “Battery Bidding under Price Uncertainty in
    Wholesale Electricity Markets.” arXiv:2606.14050, 2026.
11. Y. Wu, M. Yi, B. Xu and J. Anderson. “Online Energy Storage Arbitrage under
    Imperfect Predictions: A Conformal Risk-Aware Approach.” ACM e-Energy,
    arXiv:2511.01032, 2026.
12. W. Hoeffding. “Probability inequalities for sums of bounded random
    variables.” *JASA* 58(301):13–30, 1963.
13. M. L. Puterman. *Markov Decision Processes*. Wiley, 1994.
