# Dual-calibrated price-contingent inventory shielding (DC-PCIS)

**Status:** V25.3 theory note. This note defines the DC-PCIS calibration rule,
derives its fixed point and trust-region projection, and states precisely what
it does and does not claim. The rule is a projected fixed-point/KKT calibration
applied to the price-contingent ladder; it is **not** a new general theorem.

## 1. Objects and units

Let \(E_t\) be stored energy (MWh), \(\tau_1<\cdots<\tau_K\) price thresholds
(AUD/MWh), and \(R=(R_1,\dots,R_K)\) protected reserves (MWh of stored energy).
The implemented reserve row is

\[
\frac{\Delta t}{\eta_d}\sum_{b:\,p_{d,b}<\tau_k}q_{d,b}
\le \max(0,E_t-R_k).
\]

Let \(J(R)\) be the optimal **full-LP profit** (AUD), with the critic's
continuation cuts inside the LP. The reserve-row dual is

\[
\pi_k(R)\triangleq-\frac{\partial J}{\partial R_k}\ge0
\qquad(\text{AUD/MWh of stored energy}),
\]

and the normalized discharge multiplier is
\(\mu_k=(\Delta t/\eta_d)\pi_k\) in AUD/MW. HiGHS returns
\(\partial(\text{min cost})/\partial b_k=-\pi_k\), so
\(\pi_k=-\texttt{ineqlin.marginals}[k]\).

Let \(\lambda_k(R_k)\) be the ensemble-mean critic marginal value (AUD/MWh),
\(\sigma_k(R_k)\ge0\) its ensemble standard deviation (same units),
\(\kappa\ge0\) a dimensionless risk price, and \(\gamma\ge0\) a trust-region
weight (AUD/MWh\(^2\)). The feasible ladder set is

\[
C=\{R:\ \bar R\ge R_1\ge\cdots\ge R_K\ge0\},
\]

and \(P_C\) is the exact bounded isotonic projection (pool-adjacent-violators
in \(O(K)\)).

## 2. The double-count correction

The full-LP dual already contains the critic mean. In the single-scenario,
unique-active-cut case,

\[
J(R)=J_m(R)+V(R),
\qquad
\pi_k(R)=\pi^m_k(R)-\lambda_k(R),
\]

where \(J_m\) is the market-only profit and
\(\pi^m_k=-\partial J_m/\partial R_k\). Therefore comparing the **full-LP**
dual with \(\lambda_k+\kappa\sigma_k\) double-counts \(\lambda_k\):
the fixed point would require \(A-\lambda=\lambda+\kappa\sigma\), i.e.
\(A=2\lambda+\kappa\sigma\), rather than the intended
\(A=\lambda+\kappa\sigma\).

V25.3 uses one of two consistent accountings:

1. **Full-LP dual, risk-only value:** compare \(\pi_k\) with
   \(\kappa\sigma_k\). The critic mean enters through the LP dual. The gap is
   \[
   g_k=\kappa\sigma_k-\pi_k-\gamma(R_k-R^0_k).
   \]
2. **Price/reference signal, mean value:** compare the market opportunity or
   another explicit reference \(A_k\) with
   \(\lambda_k+\kappa\sigma_k\). The gap is
   \[
   g_k=\lambda_k+\kappa\sigma_k-A_k-\gamma(R_k-R^0_k).
   \]

The first is the theoretically clean DC-PCIS; the second is the price-only
ablation. The implementation exposes this as `dc_value_mode="risk_only"` or
`"mean"`.

## 3. Update and fixed point

The update is

\[
\boxed{
R^{n+1}=P_C\!\left(R^n+\eta\,\Delta R\,
\tanh\!\left(\frac{g(R^n)}{\varsigma}\right)\right),
}
\]

with step cap \(\Delta R\), scale \(\varsigma>0\), and a one-sided scarcity
override: if the interval price is at or above the spike threshold, the update
is \(\max(\delta,0)\), so protection may be tightened or frozen but never
relaxed. A hard trust region keeps
\(R^n\in[R^0-\Delta_{\max},R^0+\Delta_{\max}]\).

At an interior fixed point with \(\gamma=0\),

\[
\boxed{
\pi_k(R^*)=\kappa\sigma_k(R^*)
}
\]

for the full-LP/risk-only accounting, and

\[
\boxed{
\lambda_k(R^*)+\kappa\sigma_k(R^*)=A_k
}
\]

for the price/reference accounting. Both sides are AUD per MWh of stored
energy. The left side is the marginal profit forgone by protecting the \(k\)-th
MWh; the right side is the risk-adjusted marginal value of keeping it.

With the trust term, the fixed point is

\[
\pi_k(R^*)=\kappa\sigma_k(R^*)-\gamma(R^*_k-R^0_k),
\]

or, in the price/reference accounting,
\(\lambda_k+\kappa\sigma_k=A_k+\gamma(R^*-R^0)\). The trust term is a
**penalty** for deviating from the validated baseline; it moves the fixed point
toward \(R^0\). The code uses the gap
\(g=\kappa\sigma-\pi-\gamma(R-R^0)\), which is the negative of the residual
\(\pi-\kappa\sigma+\gamma(R-R^0)\); because \(\tanh\) is odd, the update
direction is consistent. What matters is that the trust term opposes
deviation from \(R^0\), not that one particular sign convention is used.

## 4. What the fixed point means

The fixed point is a **value-matching / variational-inequality condition**:

\[
\bigl\langle \pi(R^*)-v(R^*)+\gamma(R^*-R^0),\,R-R^*\bigr\rangle\ge0
\quad\forall R\in C.
\]

It says that the marginal cost of protection equals the risk-adjusted marginal
value of protected inventory, up to the trust penalty. It is a **consistency
condition**, not a proof of global optimality:

- The full-LP value \(J\) is piecewise linear; the dual is a local subgradient.
- The ensemble standard deviation is an epistemic heuristic, not a calibrated
  probability. The derivative of \(\kappa\,\mathrm{Std}\) is not
  \(\kappa\sigma_k\) unless \(\sigma_k\) is defined as a marginal risk.
- The active set can change when \(R\) changes; the dual is only valid locally.
- The fixed point may be non-unique or unidentified when the dual is zero,
  power-limited, or below the floor.

This is why the implementation uses a trust region, a one-step/periodic update,
an active-row gate, and a scarcity override. It is a **tracking calibration**,
not a convergent optimal-control algorithm.

The active gate is important. V25.3 updates a row only when it is binding, the
battery is above the floor (\(E_t>R_k\)), and the power limit does not bind
first: \((E_t-R_k)\eta_d/\Delta t<\bar q_d\). A slack, below-floor, or
power-limited row is left unchanged. The baseline ladder keeps a small positive
0.25 MWh floor at the highest threshold so that row exists in the LP
diagnostics; a zero row is skipped by the current LP interface and cannot be
revived by the update. This is a conservative implementation choice, not a
claim that proactive protection is never useful.

The ensemble standard deviation is **seed dispersion**, not a calibrated
probability. It measures initialization/optimization variability on the same
training data and architecture; it does not capture data uncertainty, model
misspecification, or regime shift. The risk premium \(\kappa\sigma\) is a
heuristic pessimism term. V25.3 reports \(\kappa\) and ensemble-size
sensitivity and does not claim coverage.

### The cadence no-op and the identification problem

The gate above has a sharp practical consequence. At the start of an event the
battery is at its initial 10 MWh and the baseline ladder is 6/4/2/0.25 MWh, so

\[
(E_t-R_k)\eta_d/\Delta t \;=\; (10-6)(0.94868)/0.0833 \approx 45.5\ \text{MW},
\]

far above the 5 MW power limit. The same holds for every lower row. A
24-hour recalibration therefore samples only times at which no reserve row is
power-unconstrained, so every row is gated off and the ladder never moves. In
the V25.3 grid this is exact: **all 24 h dual configurations reproduce the
static-ensemble validation score to machine precision**, while the hourly
configurations move.

This is not a bug; it is the identification failure predicted by the theory
note. The dual is a local sensitivity that is zero or degenerate when the
reserve row is slack, below the floor, or power-limited. A calibration rule
that only acts on identified rows is silent most of the time. The honest
conclusion is that the *signal* is measurable and sign-correct, but a
dual-calibrated feedback policy built on it does not dominate a static
validated shield out of period. The hourly cadence is retained as the operating
design because it is the only arm that actually exercises the rule; the 24 h
arm is reported as a frequency ablation, not as a competing policy.

## 5. Band-conditional guarantee

The V22 guarantee is conditional on the realized price being below the
threshold. If \(E_t\ge R_k\), every clearing band is below \(\tau_k\), and
charging is nonnegative, then \(E_{t+1}\ge R_k\). If \(E_t<R_k\), no band below
\(\tau_k\) can discharge and \(E_{t+1}\ge E_t\).

The projection \(P_C\) preserves the ladder ordering \(R_1\ge\cdots\ge R_K\ge0\).
The re-solved LP therefore contains a valid monotone ladder, and the guarantee
holds at the updated level \(R^{n+1}_k\). This is exact and pathwise; it does
not require the scenarios to be correct. It is **band-conditional**, not a
physical SOC floor: a band above \(\tau_k\) can still clear and consume the
reserve. If the claim is that the *baseline* \(R^0\) guarantee is preserved, use
the baseline-preserving projection \(C_0=C\cap\{R\ge R^0\}\).

## 6. Special cases

| Case | Fixed point | Status |
|---|---|---|
| \(\kappa=0\), full-LP dual | \(\pi_k=0\) on active rows; relaxation-only | exact for the risk-only accounting |
| \(\kappa=0\), price reference | \(\lambda_k=A_k\) (Euler condition) | exact for the one-step model |
| \(\gamma\to\infty\) | \(R\to R^0\) (static shield) | exact limit |
| No uncertainty, fixed \(R\) | no update; V24 one-step \(\pi=(A-\lambda)_+\) | exact sensitivity, not a fixed-point theorem |
| Scarcity override | \(R^{n+1}\ge R^n\) | safety constraint, not a gradient step |
| \(R_k\ge E_t\) | RHS dual may be positive, reserve derivative zero | use the reserve derivative/left derivative |

## 7. What is classical and what is project-specific

**Classical.** The envelope/KKT identity \(\partial J/\partial R=-\pi\), the
sensitivity interpretation of the dual (Bertsekas, 1999; Boyd & Vandenberghe,
2004, §5.5–5.6), projection onto a convex set and projected fixed-point
iteration (Bertsekas, 1999; Nocedal & Wright, 2006), CVaR linearization
(Rockafellar & Uryasev, 2000), cut-based piecewise-linear value functions and
SDDP (Pereira & Pinto, 1991; Philpott & Guan, 2008), ADP (Bertsekas &
Tsitsiklis, 1996; Powell, 2011), and the base-stock/newsvendor marginal-value
interpretation of a binding floor (Arrow–Harris–Marschak, 1951; Scarf, 1960;
Clark–Scarf, 1960; Veinott, 1965; Zipkin, 2000).

**Project-specific.** The nested, price-contingent floors on the bid curve
rather than a single physical SOC floor; the use of the full-LP reserve-row
dual as the calibration signal in a trailing-scenario NEM simulation; the
ensemble standard deviation of the marginal critic value as a risk premium; the
band-conditional guarantee and the power-limited one-step corollary; and the
six-band scenario LP with tail anchors.

The fixed point \(\pi=v\) is a standard value-matching/VI condition. The
closest 2026 precedent is Yinjun-Wang and Udell's comparison of a risk-adjusted
conditional expected marginal value with the opportunity-cost dual on the SoC
row. V25.3's narrow contribution is the **reserve-row dual of the nested
price-contingent ladder** and the empirical test of whether a dual-calibrated
feedback rule improves the frontier. It should not be presented as a new
general theory.

## 8. Numerical tests

1. **Synthetic LP with known dual:** reproduce the V25 one-step cases. Check
   \(\pi=\eta_d(p-w)-\lambda\), the sign of `ineqlin.marginals`, and the left
   finite difference. Include slack, power-limited, below-floor and \(R=E\)
   cases.
2. **Projection:** random ladders; check feasibility, idempotence,
   nonexpansiveness, and the baseline-preserving set.
3. **Risk-only fixed point:** with a constant \(\sigma\), verify
   \(\pi(R^*)=\kappa\sigma\) and the trust-region shift.
4. **Mean/price fixed point:** with a synthetic linear critic, verify
   \(\lambda(R^*)+\kappa\sigma=A\).
5. **Ablations:** \(\kappa=0\) (relaxation-only), price-only, static ensemble,
   and the scarcity override; verify the update directions and the no-relaxation
   property during a spike.
6. **Ensemble uncertainty:** estimate \(\hat\sigma\) from \(M=1,3,5,10\)
   synthetic members and check the \(1/\sqrt M\) shrinkage and the fixed-point
   shift. This is a diagnostic, not a coverage proof.

## References

1. D. P. Bertsekas. *Nonlinear Programming*, 2nd ed. Athena Scientific, 1999.
2. D. P. Bertsekas and J. N. Tsitsiklis. *Neuro-Dynamic Programming*. Athena
   Scientific, 1996.
3. S. Boyd and L. Vandenberghe. *Convex Optimization*. Cambridge University
   Press, 2004, §5.5–5.6, §9.3.
4. R. T. Rockafellar and S. Uryasev. “Optimization of Conditional
   Value-at-Risk.” *Journal of Risk* 2(3):21–41, 2000.
5. M. V. F. Pereira and L. M. V. G. Pinto. “Multi-stage stochastic optimization
   applied to energy planning.” *Mathematical Programming* 52:359–375, 1991.
6. A. B. Philpott and Z. Guan. “On the convergence of stochastic dual dynamic
   programming and related methods.” *Operations Research Letters*
   36(4):450–455, 2008.
7. W. B. Powell. *Approximate Dynamic Programming*, 2nd ed. Wiley, 2011.
8. J. Nocedal and S. J. Wright. *Numerical Optimization*, 2nd ed. Springer, 2006.
9. V. Yinjun-Wang and M. Udell. “Battery Bidding under Price Uncertainty in
   Wholesale Electricity Markets.” arXiv:2606.14050, 2026.
10. X. Guo, Y. Gao and Y. Chen. “Capturing Opportunity Costs of Batteries with a
    Staircase Supply-Demand Function.” arXiv:2409.04128, 2024.
11. Q. Girard. “Exact Storage Value Functions and Sensitivities via Fast
    Legendre Transforms.” arXiv:2610.31213, 2026.
12. Y. Wu, M. Yi, B. Xu and J. Anderson. “Online Energy Storage Arbitrage under
    Imperfect Predictions: A Conformal Risk-Aware Approach.” ACM e-Energy,
    arXiv:2511.01032, 2026.
13. P. Imannezhad, M. Soederberg, N. Todorova and P. Wild. “Risk-aware battery
    arbitrage optimization using quantile-based price forecast error
    adjustment.” *Applied Energy* 427:128794, 2027.
