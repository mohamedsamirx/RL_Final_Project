# V18 numerical correctness, causal isolation, and fresh evaluation

**Status:** V18 research note. This document records what was corrected,
what was independently verified, what remains non-unique, and how the V18
experiments are separated from the frozen V17 artifacts.

**Frozen predecessor:** commit `644faa4` (V17). No V17 checkpoint, benchmark
CSV, or reported number is overwritten by V18.

---

## 1. Why V18 is a correctness milestone, not another architecture

V17 produced a reproducible five-seed advantage of Method C over Method A, but
the three-way comparison changed several mechanisms at once. The V18 audit
asked for four P0 corrections:

1. never pair an LP forward solution with QP KKT gradients;
2. validate the full QP KKT residuals, not only primal feasibility;
3. test the implicit gradient against an independent solver on a diverse
   matrix of active sets, charging, discharging, and binding limits;
4. train and evaluate from identical initialization checkpoints.

It also asked for a controlled factorial study of the decision gradient, the
hand-designed co-state cap, and detached-backbone calibration.

The V18 response is organized around those requirements.

---

## 2. The QP and its certified forward solve

The layer solves

$$
\min_x\ \tfrac12 x^\top H x + c^\top x
\quad\text{s.t.}\quad A x \le b,
\qquad H=\operatorname{diag}(h),\ h_i>0 .
$$

The primal variables are discharge bids \(q_d\), charge bids \(q_c\), scenario
continuation values \(z_s\), the CVaR auxiliary \(u\), and shortfalls \(v_s\).
The non-negativity constraints, power capacities, scenario energy limits,
hypograph cutting planes, and CVaR constraints are all rows of \(A\).

The KKT system is

$$
H x + c + A^\top \mu = 0,\qquad
A x \le b,\qquad
\mu \ge 0,\qquad
\mu_i(b_i-A_i x)=0 .
$$

A forward point is accepted only if four scale-aware residuals are below
`kkt_tol` (default \(10^{-6}\)):

- primal feasibility \(\max(0,-(b-Ax)_{\min})/\|b\|_\infty\);
- dual feasibility \(\max(0,-\mu_{\min})\);
- stationarity \(\|Hx+c+A^\top\mu\|_\infty/\|c\|_\infty\);
- complementarity \(\max_i|\mu_i(b_i-A_ix)|/(\|b\|_\infty\|\mu\|_\infty)\).

The default forward solver is Clarabel. The SciPy path uses SLSQP with an LP
only as a warm start. An LP point is never returned as the final primal point
and is never paired with QP KKT derivatives. If no solver satisfies the full
KKT tolerance, `QPKKTCertificationError` is raised; the alternative
`on_kkt_failure="zero"` records the sample and returns zero parameter
gradients explicitly.

### Why the old fallback was invalid

The old code accepted SLSQP statuses 4, 8, and 9 when the primal violation was
small, and otherwise returned the HiGHS LP solution. Primal feasibility alone
does not imply QP optimality, and the backward always differentiated the
regularized QP. The corrected layer removes that path.

---

## 3. Implicit derivative and the exact statement of the gradient

Let \(A_a\) be the active rows and \(\mu_a\) their multipliers. Differentiating
the KKT system for a parameter \(\theta\) gives

$$
\begin{bmatrix} H & A_a^\top \\ A_a & 0 \end{bmatrix}
\begin{bmatrix} dx \\ d\mu_a \end{bmatrix}
=
\begin{bmatrix}
-\left(\frac{\partial H}{\partial\theta}x+\frac{\partial c}{\partial\theta}
+\left(\frac{\partial A_a}{\partial\theta}\right)^\top\mu_a\right)\\
\frac{\partial b_a}{\partial\theta}
-\left(\frac{\partial A_a}{\partial\theta}\right)x
\end{bmatrix}.
$$

For a downstream loss with \(g_x=\partial L/\partial x\), the code solves the
adjoint system with right-hand side \([-g_x;0]\). The intercept gradient is
\(dL/db=-\lambda\), and the slope gradient is

$$
\frac{\partial L}{\partial a_k}
=
\sum_s\left[
\frac{\partial L}{\partial b_{s,k}}
\left(E_0-\frac{\Delta t}{\eta_d}d_s+\eta_c\Delta t\,c_s\right)
+\mu_{s,k}
\left(\frac{\Delta t}{\eta_d}v_d^{(s)}-\eta_c\Delta t\,v_c^{(s)}\right)
\right],
$$

where \(v_d,v_c\) are the primal components of the adjoint solution. This is
the VJP implemented in the corrected layer.

### The crease-crossing explanation was not general

The V17 report claimed that KKT gradients are nonzero only when the
post-dispatch energy crosses a crease between two tangent cuts. That is not
generally true. In a one-cut interior region \(V(E)=aE+b\), consider the
regularized discharge problem

$$
\min_{0\le q\le P}\ \frac{\epsilon}{2}q^2+
\left(\frac{a\Delta t}{\eta_d}-p\Delta t\right)q .
$$

The interior optimum is

$$
q^*=\frac{\Delta t}{\epsilon}\left(p-\frac{a}{\eta_d}\right),
\qquad
\boxed{\frac{\partial q^*}{\partial a}
=-\frac{\Delta t}{\eta_d\epsilon}\ne0 } .
$$

No crease is crossed. Sparse gradients can instead arise from binding power
or energy limits, from degenerate active sets, or from market clearing that
selects no band. V18 measures those causes directly.

### The 20% active-cut figure is an artifact

With \(K\) cuts per scenario, the hypograph value is the minimum of \(K\)
affine functions. Generically exactly one cut attains the minimum, so
\(1/K=20\%\) of cuts are active by construction for \(K=5\). This is not a
measure of how many cuts influence the bids. The relevant object is

$$
\left\|\frac{\partial q^*}{\partial(a,b)}\right\|,
$$

not the active-cut fraction.

---

## 4. Independent solver validation

`tests/test_kkt_independent_solver.py` now rebuilds each reference QP
independently with CVXPY/Clarabel and compares:

- primal \(q_d,q_c,z\);
- gradients with respect to slopes, intercepts, initial energy, discharge
  power, and charge power;
- central finite differences of the independent solver;
- full KKT residuals from the custom layer.

The matrix covers nine problem families: interior discharge, binding discharge
power, binding discharge energy, negative-price charging, binding charge
capacity, bidirectional charging/discharging, slice limits, many scenarios,
and a degenerate identical-cut case. The corrected suite passes 38/38 cases
with absolute/relative gradient tolerance \(2\times10^{-4}\). The old test used
two scenarios, two bands, no charging, and \(10^{-3}/10^{-2}\) tolerances; the
draft's \(10^{-7}\) claim was not supported by that test and is not made here.

---

## 5. What the training states actually show

The diagnostic samples 48 training states from the V17 combined seed-42
checkpoint. Every forward problem was KKT-certified.

| Quantity | Result |
|---|---:|
| Legacy active-cut fraction | \(0.200\pm0.000\) |
| Samples with any nonzero \(\partial q^*/\partial a\) | 12.5% |
| Nonzero cut-slope parameters | 2.5% |
| Samples with any nonzero \(\partial q^*/\partial b\) | 4.2% |
| Active-set rank-deficient samples | 70.8% |
| Mean rank deficiency | 12.1 |
| Singular KKT matrix | 77.1% |

The active-cut fraction is exactly \(1/K\). The direct cut-to-bid sensitivity
is nonzero on only an eighth of sampled states. The realized-bid VJP
(discharge or charge quantities that actually clear) was zero on every sampled
state, while the continuation-value \(z\) VJP was nonzero on all 48 states.
The V17 decision loss does not use `z_opt`; it uses the cleared cash flow and
the target-critic continuation. This is a more precise explanation of sparse
decision gradients than crease crossings: **the bid quantities are often
locally pinned by other active constraints, and the continuation path is often
clamped or insensitive at the sampled SOC.**

The rank statistics matter for the claim of "exact" KKT gradients. When the
active constraint matrix is rank-deficient, the KKT matrix is singular and the
adjoint system has a family of solutions. The layer uses `lstsq`, i.e. the
minimum-norm generalized derivative. The forward primal and dual residuals are
still certified, but the derivative is not unique. This is a property of
differentiating degenerate convex programs, not a bug that a tighter solver
tolerance removes.

The practical consequences are:

1. V17's "exact KKT gradient" language should be read as "certified QP
   residual plus a minimum-norm implicit VJP."
2. The sparse-gradient phenomenon is real, but its cause is bid insensitivity
   and degeneracy, not the absence of a crease crossing.
3. A future layer should either remove redundant active constraints, use a
   finite-barrier interior-point derivative, or add a calibrated proximal term
   that makes the QP strictly convex without distorting the economic
   continuation value.

### Literature context

The KKT adjoint implemented here is the standard OptNet construction for a
strictly convex QP with a unique KKT point (Amos & Kolter, 2017). Differentiable
convex optimization layers generalize the same idea to cone programs (Agrawal
et al., 2019), and decision-focused learning motivates differentiating a
downstream decision loss rather than only a prediction loss (Donti et al., 2017;
Elmachtoub & Grigas, 2022).

The degeneracy finding is not an implementation detail that a tighter solver
tolerance removes. When the active constraint matrix is rank-deficient, the
dual solution is not unique and the classical KKT adjoint is set-valued.
Sensitivity analysis for degenerate nonlinear programs with non-unique duals
requires additional theory (e.g., Pacaud et al., 2025), and recent black-box QP
differentiation work (NeurIPS 2025) explores differentiating through solver
outputs rather than assuming a unique active set. V18 reports the minimum-norm
generalized VJP as a documented limitation, not as an exact derivative.

---

## 6. Co-state cap as a surrogate gradient

Method C replaces the exact target-critic continuation with

$$
V_{\mathrm{cont}}
=V_{\bar\phi}(x_{t+1},E_{t+1})_{\text{detached}}
+\hat\lambda\left(E_{t+1}-E_t\right),
\qquad
\hat\lambda=\min\left(\lambda_{\bar\phi},\lambda_{\mathrm{env}}+10\right).
$$

The local derivative is the float \(\hat\lambda\). It is a legitimate custom
surrogate gradient, but it is not the exact derivative of
\(V_{\bar\phi}\). The cap binds when
\(\lambda_{\bar\phi}>\lambda_{\mathrm{env}}+10\). In the controlled
all-discharge diagnostic it binds on 25% of sampled states. The exact and
capped gradients are identical on states where the continuation path is
inactive or the bid is insensitive; the factorial study is the empirical test
of whether the cap matters on average.

The function `compute_24h_diurnal_costate_knots()` is a causal trailing-price
quantile prior, not a solved Bellman operator. V18 refers to it as a
**trailing-price costate prior**.

---

## 7. Initialization-matched training deltas

V17's random baseline used seeds 942–946, while the trained models started from
seeds 42–46. V18 reconstructs the exact initial critic for each training seed
and evaluates it on the same weeks.

The matched-initial results are reported in
`reports/v18_validation/initialization/`. On the combined December 2025 +
July 2025 incremental battery value:

- all three methods improve over their own initialization on 5/5 seeds;
- the initial critic is not a weak baseline: the matched initial critics
  average a higher six-regime incremental value than the old mismatched random
  critics, so the old random baseline was slightly optimistic.

The exact means and confidence intervals are in
`initialization_summary.json`.

---

## 8. Factorial causal isolation

The 2×2×2 factorial toggles:

- **D**: differentiable decision gradient on/off;
- **C**: capped continuation surrogate on/off;
- **B**: detached backbone for the scalar level loss on/off.

The training data, epochs, optimizer, seeds, and scalar TD target are fixed.
The TD target is the full target-critic continuation in every cell, so the cap
only affects the decision gradient. Cells with D=off and C=on/off are
implementation-equivalent and serve as a determinism check.

The primary outcome is combined incremental battery value on the two V17
development weeks. The cell means span 40,598-41,337 AUD. No main effect is
statistically significant with five seeds:

| Effect | Mean (AUD) | 95% CI | Positive seeds |
|---|---:|---:|---:|
| Decision gradient | +190 | [-400, +781] | 4/5 |
| Co-state cap at D=1 | +368 | [-233, +969] | 5/5 |
| Detached backbone at D=1 | -371 | [-976, +234] | 0/5 |
| Detached backbone at D=0 | +78 | [-1, +158] | 4/5 |

The cap is the most consistent positive factor, but its interval includes zero.
The detached backbone is negative under the decision gradient, contrary to the
V17 three-way attribution. The D=off cap-on and cap-off cells are bit-identical,
which confirms that the cap only affects the decision gradient. These weeks are
development periods, not fresh holdouts.

---

## 9. Robustness and fresh evaluation protocol

The frozen V17 checkpoints are evaluated on the six V14 regimes:

| Regime | Window start | Steps |
|---|---|---:|
| December 2025 | row 8064 | 2016 |
| July 2025 | row 6048 | 2016 |
| October 2026 | row 6048 | 2016 |
| August 2026 | row 4032 | 2016 |
| March 2026 | row 4032 | 2016 |
| November 2025 | row 4032 | 2016 |

A genuinely untouched window was acquired **before any V18 model result**:
November 1–6, 2026. November 1 is warm-up and terminal-mark data; the scored
window is November 2–6 (1,440 five-minute intervals). The source URLs, byte
counts, SHA256 hashes, and protocol are frozen in
`reports/v18_validation/fresh_window_spec.json`.

The six-regime and fresh evaluations use an explicit causal terminal mark.
The V17 evaluator's default `frame.RRP.iloc[:4032].median()` is causal for the
V17/V14 starts because all are at or after row 4032, but it would leak future
data for a fresh window starting at row 0. The V18 evaluator never uses that
default implicitly.

Across the six V14 regimes, Method C averages 59,167 ± 596 AUD versus Method A
57,756 ± 974 and Method B 58,828 ± 1,236. The paired C-A advantage is +1,411
AUD (4/5 seeds; 95% CI -471 to +3,294), and C-B is +340 AUD (3/5; 95% CI
-1,689 to +2,368). The two-week C-A advantage is therefore not robust to the
four additional regimes.

The fresh November 2-6, 2026 window is calm: mean RRP 92.60 AUD/MWh, maximum
206.79, minimum -23.50, and 3.0% negative intervals. All three V17 methods
improve over their identical initialization on 5/5 seeds (A +680, B +732,
C +690 AUD). The method ranking does not transfer: C-A is +10 AUD (2/5) and
C-B is -42 AUD (2/5). The cap-on minus cap-off contrast is +151 AUD (4/5; 95%
CI -225 to +527). The deterministic SOC heuristic is competitive at 2,630 AUD.
Training adds value; the December/July Method C advantage does not replicate.

---

## 10. What V18 can and cannot claim

**Supported by V18:**

- the forward problem is a certified QP, and the LP-as-gradient path is gone;
- the implicit gradient matches an independent solver on a diverse,
  nondegenerate test matrix;
- the three V17 methods improve over identical initialization on all five
  seeds on the two development weeks and on the fresh window;
- the 20% active-cut figure is an artifact and the crease-crossing story is not
  general;
- the training-state QP active sets are frequently degenerate, so the VJP is a
  minimum-norm generalized derivative;
- the co-state cap is a custom surrogate, not an exact Bellman gradient;
- the V17 Method C advantage over A and B does not replicate on the fresh calm
  window.

**Not established by V18:**

- that the capped surrogate is better than the exact continuation gradient on
  average (the factorial and fresh point estimates are positive but the
  intervals include zero);
- that Method C reliably beats Method B;
- that any method generalizes to untouched market regimes (the fresh calm
  window did not reproduce the development ranking);
- that the minimum-norm VJP is the unique derivative of the degenerate QP.

**Do not claim:**

- \(10^{-7}\) gradient agreement in all conditions;
- "exact KKT gradients" without the degeneracy qualification;
- that the December/July weeks are untouched holdouts.
