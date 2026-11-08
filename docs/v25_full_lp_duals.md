# Full-LP dual sensitivity for price-contingent inventory shielding

**Status:** V25 theory note. This note extends the V24 one-step
reserve–learning substitution theorem to the actual six-band scenario LP used
in the experiments. It is deliberately split into three levels:

1. the **one-step mechanism** (classical KKT/envelope sensitivity);
2. the **single-scenario LP identity**, which is exact;
3. the **multi-scenario mean–CVaR LP**, where the reserve-row dual is a local,
   risk-weighted sensitivity rather than a scalar one-step formula.

The empirical duals are extracted from
`scipy.optimize.linprog(..., method="highs").ineqlin.marginals` on the actual
reserve rows. They are not reconstructed from the one-step formula.

## 1. One-step mechanism

For one interval, energy \(E\), price \(p\), wear \(w\), discharge efficiency
\(\eta_d\), interval \(\Delta t\), continuation value \(V\), and learned
marginal value \(\lambda(E')=V'(E')\), the controller solves

\[
\max_{0\le d\le \bar q_d}\quad
(p-w)d\Delta t+V\!\left(E-\frac{d\Delta t}{\eta_d}\right)
\quad\text{s.t.}\quad
d\le \frac{(E-R)\eta_d}{\Delta t}.
\]

Define the market marginal revenue per MWh of stored energy

\[
A\triangleq \eta_d(p-w).
\]

Let \(d^*\) be the unconstrained action (before the shield and power limit).
If the shield binds, \(E'=R\) and

\[
\pi_R\triangleq-\frac{\partial J_R}{\partial R}
=\max\{0,A-\lambda(R)\}.
\]

This is the V24 result. It is classical: a binding lower bound on ending
inventory fixes the action, and the marginal value of relaxing the bound is the
gap between current market marginal revenue and the continuation marginal
value. The same object appears as a base-stock floor, a newsvendor critical
fractile, or a reservoir water value.

### 1.1 Power-limited corollary

The V24 statement assumed that the only upper limit on discharge is the shield.
The actual battery also has a power limit \(\bar q_d\). The shielded action is

\[
d_R=\min\left\{d^*,\bar q_d,\frac{(E-R)\eta_d}{\Delta t}\right\}.
\]

If the shield limit is above the power limit,

\[
\frac{(E-R)\eta_d}{\Delta t}\ge \bar q_d,
\]

then the power limit binds before the shield and the reserve row is slack. In
that case the shadow price of protection is zero even if \(A>\lambda(R)\).
Conversely, if the positive part \((A-\lambda(R))_+\) is positive and the
continuation value is concave, the unconstrained action exceeds the shield
limit; the only additional condition for binding is the power-limit condition.
Therefore

\[
\boxed{
\pi_R
=
\bigl(A-\lambda(R)\bigr)_+
\cdot
\mathbf 1\!\left[
\frac{(E-R)\eta_d}{\Delta t}<\bar q_d
\right].
}
\]

For the experimental battery, \(\bar q_d=5\) MW, \(\Delta t=1/12\) h and
\(\eta_d=0.94868\), so the one-interval dischargeable energy is

\[
\bar q_d\frac{\Delta t}{\eta_d}
=
5\cdot\frac{1/12}{0.94868}
\approx 0.439\ \text{MWh}.
\]

A 6 MWh reserve therefore only binds when stored energy is within about
0.44 MWh of the floor. This is why the one-step illustrative shadow prices in
V24 (AUD 169/MWh and AUD 184/MWh) are not the duals observed at high SOC: at
high SOC the power limit, not the shield, is the binding constraint.

## 2. The full scenario LP

The controller solves a single-period, scenario-based mean–CVaR LP. The
decision variables are

- \(q_{d,b}\ge0\): offered discharge in candidate price band \(p_{d,b}\);
- \(q_{c,b}\ge0\): offered charging in candidate price band \(p_{c,b}\);
- \(z_s\): continuation-value epigraph variable for scenario \(s\);
- \(\zeta\): CVaR value-at-risk variable;
- \(u_s\ge0\): CVaR tail slacks.

Let \(S\) be the number of scenarios, \(\beta\) the CVaR weight and
\(\alpha\) the tail probability. The LP minimizes cost (negative profit):

\[
\min\;
-\frac1S\sum_s\left[
\sum_b C_{d,s,b}q_{d,b}+\sum_b C_{c,s,b}q_{c,b}
\right]
-\frac1S\sum_s z_s
+\beta\zeta+\frac{\beta}{\alpha S}\sum_s u_s,
\]

where

\[
C_{d,s,b}=(p_s-w)\Delta t\,\mathbf 1[p_s\ge p_{d,b}],
\qquad
C_{c,s,b}=(-p_s-w)\Delta t\,\mathbf 1[p_s\le p_{c,b}].
\]

The hypograph cuts for a concave piecewise-linear continuation value
\(V(E)=\min_k(a_kE+b_k)\) are

\[
z_s+a_k\frac{\Delta t}{\eta_d}\sum_{b:p_{d,b}\le p_s}q_{d,b}
-a_k\eta_c\Delta t\sum_{b:p_{c,b}\ge p_s}q_{c,b}
\le a_kE+b_k
\quad\forall s,k.
\]

The CVaR rows are

\[
-\sum_b C_{d,s,b}q_{d,b}-\sum_b C_{c,s,b}q_{c,b}
-z_s-\zeta-u_s\le0
\quad\forall s.
\]

The price-contingent reserve ladder adds, for each threshold \(\tau_k\) and
reserve \(R_k\),

\[
\boxed{
\sum_{b:p_{d,b}<\tau_k}\frac{\Delta t}{\eta_d}q_{d,b}
\le \max(0,E-R_k).
}
\]

The row is an energy-denominated restriction on the discharge offered below
the threshold. It is not a per-interval discharge limit: the LP can offer
energy in higher-priced bands even when the lower-band row is binding. This is
the precise sense in which the ladder is a **bid-curve** restriction.

## 3. Envelope theorem and dual sign

Let \(J(R)\) be the optimal **profit** of the LP (negative of the minimized
cost). For a reserve row \(k\) with right-hand side
\(b_k=\max(0,E-R_k)\), the LP sensitivity is

\[
\frac{\partial J}{\partial b_k}=\lambda_k\ge0,
\]

where \(\lambda_k\) is the KKT multiplier of the row. Since \(b_k=E-R_k\) when
\(E\ge R_k\),

\[
\boxed{
\frac{\partial J}{\partial R_k}=-\lambda_k,
\qquad
\pi_k\triangleq-\frac{\partial J}{\partial R_k}=\lambda_k\ge0.
}
\]

SciPy's HiGHS interface returns

\[
\texttt{ineqlin.marginals}[k]
=
\frac{\partial(\text{minimized cost})}{\partial b_k}
=
-\lambda_k.
\]

Therefore the economic shadow price of protection is

\[
\boxed{
\pi_k=-\texttt{ineqlin.marginals}[k].
}
\]

This is the sign convention used by the V25 diagnostics. It is validated in
two ways:

1. a single-scenario LP with a linear continuation value, where the dual equals
   \(A-\lambda\) exactly;
2. a finite difference of the full LP profit,
   \((\text{profit}(R-h)-\text{profit}(R))/h\), which matches the dual when the
   active set is stable.

The sign is nonnegative for a \(\le\) constraint in a minimization. A negative
raw marginal is expected; the economic shadow price is its positive negation.
Numerically small negative marginals can occur at a degenerate optimum; the
diagnostic clips them to zero and records the raw value.

**Boundary case \(R_k\ge E\).** The code uses
\(b_k=\max(0,E-R_k)=0\). If \(R_k>E\), the right-hand side is locally flat, so
the derivative of profit with respect to \(R_k\) is zero even when the
right-hand-side shadow price \(\pi_k\) is positive: the dual values the first
increment of feasible discharge, not an increment of the reserve. At
\(R_k=E\), the left derivative is \(-\pi_k\) and the right derivative is zero.
The integral decomposition should be truncated at \(\min(R,E)\):

\[
J(R)=J(0)-\int_0^{\min(R,E)}\pi_r\,dr.
\]

V25 records both the right-hand-side shadow price and a
`reserve_derivative_aud_mwh` that is zero when \(E\le R\). The report separates
intervals where the battery is already below its floor from intervals where the
floor is genuinely marginal.

## 4. Single-scenario exact reduction

Take \(S=1\), \(\beta=0\), a constant price \(p\), one active discharge band,
and a linear continuation value \(V(E')=\lambda E'\). The LP reduces to

\[
\max_{q_d,q_c}\;
(p-w)\Delta t\,q_d-(p+w)\Delta t\,q_c
+\lambda\left(E-\frac{\Delta t}{\eta_d}q_d+\eta_c\Delta t\,q_c\right)
\]

subject to

\[
\frac{\Delta t}{\eta_d}q_d\le E-R,
\qquad
q_d\le\bar q_d,
\qquad
q_c\le\bar q_c.
\]

For \(p>w\) and \(A=\eta_d(p-w)>\lambda\), charging is unprofitable and the
reserve row is the relevant discharge limit (assuming it is below the power
limit). The reduced cost of one MW of lower-band discharge is

\[
(p-w)\Delta t-\lambda\frac{\Delta t}{\eta_d}
=
\frac{\Delta t}{\eta_d}(A-\lambda).
\]

The reserve-row coefficient is \(\Delta t/\eta_d\), so the dual per MWh of
right-hand side is

\[
\boxed{
\pi=\frac{(p-w)\Delta t-\lambda\Delta t/\eta_d}{\Delta t/\eta_d}
=A-\lambda.
}
\]

If \(A\le\lambda\), the unconstrained discharge is zero, the reserve row is
slack, and \(\pi=0\). Hence

\[
\boxed{
\pi=(A-\lambda)_+.
}
\]

The V25 test
`test_single_scenario_dual_matches_one_step_formula` constructs this case with
\(p=300\), \(w=10\), \(\eta_d=0.94868\), \(\lambda=100\), \(E=6.2\) and
\(R=6\). The LP returns a dual of 175.1172 AUD/MWh, exactly
\(\eta_d(300-10)-100\).

## 5. Multi-scenario and mean–CVaR LP

In the full LP the reserve row is shared across scenarios. The dual is a local
sensitivity of the **whole** scenario problem. It is not generally equal to
the equal-weighted average of one-step gaps because:

- the bid quantities \(q_{d,b}\) are shared across scenarios;
- the CVaR term reweights the tail scenarios;
- the hypograph cuts and power limits can be binding at the same time;
- nested ladder rows can be degenerate;
- the active set can change when \(R_k\) is perturbed.

The envelope relation still holds:

\[
\frac{\partial J}{\partial R_k}=-\lambda_k,
\qquad \lambda_k\ge0.
\]

For a risk-neutral mean objective, \(\lambda_k\) can be represented as a
nonnegative weighted sum of scenario marginal costs, where the weights are the
dual variables of the scenario constraints. With mean–CVaR, let
\(\nu_s\ge0\) be the dual of the CVaR row for scenario \(s\). Stationarity in
\(z_s\) and \(\zeta\) gives nonnegative effective weights

\[
\boxed{
w_s=\frac1S+\nu_s\ge0,
\qquad
\sum_s w_s=1+\beta.
}
\]

The weights are nonnegative; the scenario **net gaps**
\(\eta_d(p_s-w)-\lambda_s(R)\) can be signed. The weights need not equal the
empirical scenario probabilities and need not be unique at a degenerate
optimum. The defensible statement is therefore:

> The full-LP reserve dual is a local, risk-weighted marginal cost of
> protection. Its sign and complementarity are exact; its decomposition into
> scenario one-step gaps is a diagnostic, not an identity.

This is why V25 reports three objects side by side:

1. the full-LP dual \(\pi_k^{\mathrm{LP}}\);
2. the one-step diagnostic \((A-\lambda(R_k))_+\);
3. the power-limited one-step diagnostic
   \((A-\lambda(R_k))_+\mathbf 1[(E-R_k)\eta_d/\Delta t<\bar q_d]\).

The first is the sensitivity of the actual optimizer. The second is the V24
illustration. The third is the closest one-step analogue once the battery's
power limit is included.

## 6. Nested rows and the active total floor

For thresholds \(\tau_1<\cdots<\tau_K\) and nonincreasing reserves
\(R_1\ge\cdots\ge R_K\), the row at \(\tau_k\) includes all discharge bands
with \(p_{d,b}<\tau_k\). For a scenario price \(p\), the active total floor is

\[
k(p)=\min\{k:p<\tau_k,\ R_k>0\},
\qquad R(p)=R_{k(p)}.
\]

Rows at lower thresholds do not include the bands that clear at \(p\); rows at
higher thresholds include more bands but have lower reserves. The first
threshold above \(p\) is therefore the most restrictive total floor. Lower
rows can tighten subsets further, so realized protection can be stronger than
\(R(p)\), but never weaker.

Above the highest threshold there is no threshold row above the price, but the
rows still constrain subsets of the cleared bands. The realized total floor is
then determined by the largest reserve whose masked bands actually clear; it
is not simply \(R(p)\). The price-band label \(k(p)\) is a heuristic for which
row is likely to be the total row, not a proof that it is the binding row.

Multiple rows can be binding simultaneously. A row can be tight with a zero
dual, and a positive dual can appear on a subset row rather than the total row.
The duals are local and may be non-unique. V25 records every row's dual, slack,
tight flag and binding flag, and uses the **maximum-dual row** for the one-step
comparison. It does not sum duals across nested rows as if they were
independent constraints.

The guarantee is **band-conditional**, not a physical state floor. The row at
threshold \(\tau_k\) protects the bands priced below \(\tau_k\); a band above
\(\tau_k\) can still clear and consume the reserve. Above the highest
threshold, no additional total floor is guaranteed. The V25 timeline for
January 2026 shows a continuous-shield max-dual floor near 2.7 MWh while the
battery falls to about 0.5 MWh during a spike above 15,000 AUD/MWh. That is the
band-conditional guarantee in action, not a solver error.

## 7. Interpretation for learned critics

The reserve dual answers a precise question:

> What is the marginal profit of relaxing the inventory floor by one MWh in the
> current scenario LP?

A positive dual means the floor is costly at the margin. In the substitution
language, the optimizer would like to discharge more than the floor allows. A
zero dual means the floor is slack: either the continuation value already
wants to retain the energy, or the power limit prevents the floor from
binding.

The dual is **not** by itself evidence that the learned critic underestimates
future scarcity. It is a local sensitivity of the current LP, with the current
scenario set and risk weights. A high dual can reflect a high current price, a
tail anchor in the scenario set, a low learned marginal value at the floor, or
a binding CVaR tail. V25 therefore reports the dual alongside the price, stored
energy, power-limit indicator, scenario one-step diagnostic and future price
outcome. The dual-calibrated controller suggested in the audit is left as
future work; V25 only establishes that the dual is measurable, sign-correct
and informative.

## 8. What is classical and what is project-specific

**Classical.**

- KKT complementarity and envelope sensitivity for a binding lower bound
  (Bertsekas, 1999; Boyd & Vandenberghe, 2004, §5.5–5.6).
- Base-stock/newsvendor interpretation of a binding inventory floor and the
  marginal value of relaxing it (Arrow, Harris & Marschak, 1951; Scarf, 1960;
  Clark & Scarf, 1960; Veinott, 1965; Zipkin, 2000; Porteus, 2002).
- CVaR reformulation (Rockafellar & Uryasev, 2000).
- Water-value/shadow-price interpretation of a reservoir or storage mass
  balance.

**Project-specific.**

- The nested, price-contingent floors on the **bid curve**, rather than a
  single physical inventory floor.
- The efficiency/degradation mapping \(A=\eta_d(p-w)\) in the one-step
  diagnostic.
- The power-limited corollary for a five-minute battery bid.
- The full-LP dual accounting in a receding-horizon NEM simulation.
- Using the dual to diagnose when a learned critic's marginal value is below
  the optimizer's shadow price of protection.

The one-step identity is therefore not a new general theorem. It is a
transparent KKT/envelope result, and the contribution is its use as a
controlled diagnostic for the price-contingent shield.

## 9. Numerical validation

The test file `tests/test_v25_duals.py` checks:

1. the single-scenario dual equals \((A-\lambda)_+\);
2. a slack reserve row has zero dual;
3. the power limit can make the reserve row slack;
4. a finite difference of the full LP profit matches the HiGHS dual;
5. a battery already below its floor has a positive right-hand-side shadow
   price but a zero derivative with respect to the reserve;
6. the V25 event roles are strictly chronological;
7. the quantile reserve uses only trailing prices.

The core numerical cases are summarised below. The frame has a constant price
of 300 AUD/MWh, a linear continuation value with slope 100 AUD/MWh, and a
single reserve row at \(R=6\) MWh.

| Case | Reserve-row dual (AUD/MWh) | Left finite difference | Interpretation |
|---|---:|---:|---|
| \(E=6.2\) | 175.1172 | 175.1172 | shield binds; dual equals \(A-\lambda\) |
| \(E=19.0\) | 0.0 | 0.0 | shield slack |
| \(E=7.0\) | 0.0 | 0.0 | power limit binds first |
| \(E=5.0\) | 175.1172 | 0.0 | below the floor; RHS dual is positive but the reserve derivative is zero |
| \(E=6.0\) | 175.1172 | left 175.1172, right 0.0 | one-sided derivative at the floor |

### 9.1 Empirical dual results

The empirical dual study is in `scripts/v25_dual_study.py`; the full results
are in `reports/v25_chronological/README.md`. The post-cutoff panel has 27,648
five-minute intervals per shield controller.

| Controller | Positive dual | Tight | Power-limited | Above floor | Mean dual (AUD/MWh) | Max dual |
|---|---:|---:|---:|---:|---:|---:|
| Tuned scalar R=16 | 34.3% | 34.3% | 65.7% | 1.5% | 63.9 | 883.3 |
| V25 continuous ladder | 12.6% | 12.6% | 87.4% | 8.1% | 12.8 | 1,040.6 |
| V25 discrete ladder | 4.5% | 7.4% | 92.6% | 0.4% | 3.3 | 539.8 |
| Fresh critic + shield | 17.3% | 20.3% | 79.7% | 3.2% | 8.1 | 808.3 |

The aggressive scalar is the most frequently marginal, but the battery is above
its floor in only 1.5% of intervals. Most of its positive right-hand-side dual
therefore occurs while \(E\le R\), where the reserve derivative is zero. The
mild ladders are power-limited in 87–93% of intervals and bind in only
4.5–12.6%. This is the empirical version of the power-limited corollary.

The full-LP dual is compared with two one-step diagnostics. The current-price
diagnostic uses the interval price. The scenario-average diagnostic evaluates
\((A_s-\lambda(R))_+\) across the trailing scenario set at the max-dual floor.
Pearson correlations with the full-LP dual are:

| Controller | Current-price one-step | Scenario-average one-step |
|---|---:|---:|
| Tuned scalar R=16 | 0.108 | **0.933** |
| V25 continuous ladder | 0.094 | **0.811** |
| V25 discrete ladder | 0.099 | **0.658** |
| Fresh critic + shield | 0.090 | **0.701** |

The current-price one-step formula is a poor proxy for the actual LP dual. The
scenario-average diagnostic is much better, which supports the multi-scenario
extension: the reserve row is shared across the scenario set, not priced by the
current interval alone.

The finite-difference validation uses 12 scalar-reserve intervals. The mean
relative error between the HiGHS dual and the finite difference of LP profit is
\(8.3\times10^{-12}\), the maximum is \(2.0\times10^{-11}\), and the
correlation is 1.0. The sign convention and row mapping are therefore validated
on the actual optimizer.

The forward-looking diagnostic is weaker: the reserve dual ranks future
six-hour spike probability with AUC 0.56–0.59, versus 0.59 for the current
price. The dual is a local sensitivity, not a standalone spike forecast. This
is why V25 does not yet implement a dual-calibrated controller.

## References

1. K. J. Arrow, T. Harris and J. Marschak. “Optimal Inventory Policy.”
   *Econometrica* 19(3):250–272, 1951.
2. H. Scarf. “The Optimality of (S,s) Policies in the Dynamic Inventory
   Problem.” In *Mathematical Methods in the Social Sciences*, 1960.
3. A. Clark and H. Scarf. “Optimal Policies for a Multi-Echelon Inventory
   Problem.” *Management Science* 6(4):475–490, 1960.
4. A. Veinott. “Optimal Policy for a Multi-Product, Dynamic, Nonstationary
   Inventory Problem.” *Management Science* 12(3):206–222, 1965.
5. D. P. Bertsekas. *Nonlinear Programming*, 2nd ed. Athena Scientific, 1999.
6. S. Boyd and L. Vandenberghe. *Convex Optimization*. Cambridge University
   Press, 2004, §5.5–5.6.
7. R. T. Rockafellar and S. Uryasev. “Optimization of Conditional
   Value-at-Risk.” *Journal of Risk* 2(3):21–41, 2000.
8. P. H. Zipkin. *Foundations of Inventory Management*. McGraw-Hill, 2000.
9. E. L. Porteus. *Foundations of Stochastic Inventory Theory*. Stanford
   University Press, 2002.
10. M. Jansen, J. J. de Jong, J. P. C. Kleijnen and A. A. N. Ridder.
    “Sensitivity of the Optimum of a Linear Programming Problem.” *European
    Journal of Operational Research* 101(1):15–28, 1997.
11. V. Yinjun-Wang and M. Udell. “Battery Bidding under Price Uncertainty in
    Wholesale Electricity Markets.” arXiv:2606.14050, 2026.
12. X. Guo, Y. Gao and Y. Chen. “Optimal Battery Bidding in Wholesale
    Electricity Markets.” arXiv:2409.04128, 2024.
13. Q. Girard. “Exact Storage Value Functions and Sensitivities via Fast
    Legendre Transforms.” arXiv:2610.31213, 2026.
14. Y. Wu, M. Yi, B. Xu and J. Anderson. “Online Energy Storage Arbitrage
    under Imperfect Predictions: A Conformal Risk-Aware Approach.” ACM
    e-Energy, arXiv:2511.01032, 2026.
15. P. Imannezhad, M. Soederberg, N. Todorova and P. Wild. “Risk-aware battery
    arbitrage optimization using quantile-based price forecast error
    adjustment.” *Applied Energy* 427:128794, 2027.
16. T. Tapia and Y. Dvorkin. “Reachability Guarantees for Energy Arbitrage.”
    arXiv:2601.12081, 2026.
17. C. Chen, Y. Kuo and T. Ou. “PPO with Action Masks and Projection for
    Battery Storage.” IEEE IECON, arXiv:2609.23590, 2026.
18. N. Abudurexiti. “A Finite-Candidate Distributionally Robust Tri-Objective
    Newsvendor Model for Energy Storage Capacity Reservation.”
    arXiv:2607.05372, 2026.
19. R. T. Rockafellar. *Convex Analysis*. Princeton University Press, 1970.
20. M. Jansen, J. J. de Jong, J. P. C. Kleijnen and A. A. N. Ridder.
    “Sensitivity of the Optimum of a Linear Programming Problem.” *European
    Journal of Operational Research* 101(1):15–28, 1997.
