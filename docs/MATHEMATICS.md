# Mathematical formulation and claim boundaries

This document states the control formulation for **Joint Solar + Battery Energy & 4-FCAS Co-Optimization** alongside the earlier **5 MW Standalone-Battery Mechanistic Reserve-Boundary & Inverse Certificates**.

---

## Part A · Joint Solar, Storage & 4-FCAS Co-Optimization

### A.1 State, Observations, Controls, and Disturbance ($x_{t+1} = f(x_t, u_t, w_t)$)

Consider a co-located **20 MW PV solar array** and **20 MWh / 10 MW battery** behind a **15 MW shared grid connection** participating simultaneously in AEMO NEM spot energy and four FCAS contingency/regulation markets ($\mathcal{K} = \{\mathrm{R6}, \mathrm{L6}, \mathrm{RReg}, \mathrm{LReg}\}$), with 5-minute dispatch step $\Delta t = 1/12\text{ h}$, symmetric efficiency $\eta_c = \eta_d = 0.95$, max FCAS enablement $R_{\max} = 4\text{ MW}$ per market, and wear cost $c_{\text{wear}} = 10\text{ AUD/MWh}$.

1. **Physical & information state** $x_t = (E_t, z_t^{\text{causal}})$ where $E_t \in [0, E_{\max}] = [0, 20]\text{ MWh}$ is battery stored energy and $z_t^{\text{causal}} \in \mathbb{R}^{33}$ collects strictly causal observations up to $t-1$ (diurnal harmonics, trailing arcsinh-scaled spot/FCAS lags and rolling extrema, solar lags/ramps). **No future market realization at interval $t$ or later enters $x_t$.**
2. **Pre-clearing control** $u_t$ consists of either direct dispatch $(d_t, c_t)$ (for MPC/Oracle) or price-contingent BDU stack bids $q_t^d \in \mathbb{R}_{\ge 0}^6$ on discharge bands $p^d = (75, 140, 300, 800, 2000, 5000)$ AUD/MWh and $q_t^c \in \mathbb{R}_{\ge 0}^4$ on charge bands $p^c = (-1000, -20, 20, 55)$ AUD/MWh, together with FCAS offers $(r_t^{\mathrm{R6}}, r_t^{\mathrm{L6}}, r_t^{\mathrm{RReg}}, r_t^{\mathrm{LReg}}) \in [0, 4]^4$. Notice $\max(p^c) = 55 < 75 = \min(p^d)$ guarantees $c_t \cdot d_t = 0$ identically for every spot price.
3. **Exogenous disturbance** $w_t = (\pi_t^{\mathrm{E}}, \pi_t^{\mathrm{FCAS}}, s_t, a_t^{\mathrm{FCAS}})$: realized 5-minute RRP, four FCAS prices, available PV generation $s_t \in [0, 20]\text{ MW}$, and realized per-unit FCAS activations $a_t^k \in [0, 1]$ (expected regulation duty $\bar{a}_{\text{reg}} = 0.12$, contingency $\bar{a}_{\text{cont}} = 0.005 \times 0.25 = 0.00125$).
4. **Online behind-the-meter solar recourse**:
   \[
   s_t^{\text{used}} =
   \begin{cases}
   0, & \pi_t^{\mathrm{E}} \le 0, \\
   \min\!\bigl(s_t,\ \max(0,\, P_{\text{conn}} - d_t + c_t - r_t^{\mathrm{R}})\bigr), & \pi_t^{\mathrm{E}} > 0,
   \end{cases}
   \]
   where $r_t^{\mathrm{R}} = r_t^{\mathrm{R6}} + r_t^{\mathrm{RReg}}$. When solar would otherwise be clipped at $P_{\text{conn}} = 15\text{ MW}$, battery charging $c_t > 0$ expands behind-the-meter absorption headroom 1-for-1 at zero marginal grid cost.
5. **Dynamics** $E_{t+1} = f_E(E_t, u_t, w_t)$:
   \[
   E_{t+1} = E_t + \eta_c \Delta t \bigl(c_t + a_t^{\mathrm{L6}} r_t^{\mathrm{L6}} + a_t^{\mathrm{LReg}} r_t^{\mathrm{LReg}}\bigr) - \frac{\Delta t}{\eta_d}\bigl(d_t + a_t^{\mathrm{R6}} r_t^{\mathrm{R6}} + a_t^{\mathrm{RReg}} r_t^{\mathrm{RReg}}\bigr).
   \]

### A.2 Hard Feasibility Theorem (Zero Constraint Violations)

Enforce before clearing:
\[
d_t + r_t^{\mathrm{R}} \le P_{\max},\qquad
c_t + r_t^{\mathrm{L}} \le P_{\max},\qquad
E_t - \frac{\Delta t}{\eta_d}(d_t + r_t^{\mathrm{R}}) \ge E_{\min},\qquad
E_t + \eta_c \Delta t(c_t + r_t^{\mathrm{L}}) \le E_{\max}.
\]
Because $P_{\max} = 10 < P_{\text{conn}} = 15$ and online solar recourse caps $s_t^{\text{used}} \le P_{\text{conn}} - d_t + c_t - r_t^{\mathrm{R}}$, every realization $a_t \in [0,1]^4$ and $s_t \in [0, 20]$ satisfies $E_{t+1} \in [0, 20]$ and $|\text{net grid export}| \le P_{\text{conn}} = 15\text{ MW}$ with **zero violations** (verified empirically: `0 / 29,664` unseen intervals across all policies).

### A.3 Horizon Objective, SDP, Neural-ADP, and Learned-MPC

The episode return relative to terminal inventory mark $\bar{\pi} = 76.72\text{ AUD/MWh}$ (training median RRP) is
\[
J(\pi) = \sum_{t=t_0}^{T-1} \Bigl[\Delta t\,\pi_t^{\mathrm{E}} g_t^{\text{net}} + \Delta t \sum_{k\in\mathcal{K}}\max(\pi_t^k,0) r_t^k - c_{\text{wear}}\Delta t(c_t + d_t + c_t^{\mathrm{FCAS}} + d_t^{\mathrm{FCAS}})\Bigr] + \bar{\pi}(E_T - E_{t_0}),
\]
with passive solar baseline $J_{\text{PV}} = \sum_t \Delta t\,\pi_t^{\mathrm{E}} \min(s_t, P_{\text{conn}})$.

- **Stationary Diurnal SDP (Zheng et al. 2023 baseline):** Periodic Bellman fixed point $V^{\text{SDP}}(\tau, E)$ over 288 time-of-day buckets × 21 SOC knots ($\gamma = 0.9965$).
- **Concave Residual Neural-ADP ($V_\phi(x_t, \tau_t, E)$):** Predicts context-conditioned slope adjustments $\Delta_\phi(\phi_t)$ ($\phi_t \in \mathcal{F}_{t-1}$) around $V^{\text{SDP}}(\tau_t, E)$ trained on approximate hindsight-DP slopes from a discretized model (note: pre-Feb 2025 backward-DP training targets were computed across the full pre-Feb 2025 series before its 85/15 chronological critic fit/val split, whereas all 15 external test windows are strictly disjoint), $\operatorname{PAVA}_\downarrow$-projected onto non-increasing slopes $\lambda_0 \ge \dots \ge \lambda_{K-1}$ and embedded via exact hypograph cuts $v_s \le V_\phi(E_k) + \lambda_k(E'_s - E_k)$ inside `solve_joint_bdu_fcas_lp`.
- **Causal Learned-MPC + $V_\phi$:** Combines `CoOptDynamicsForecaster` (strictly causal multi-horizon HistGradientBoosting forecasts over $H=12$ steps using $\phi_t \in \mathcal{F}_{t-1}$) with causal terminal value cuts $V_\phi(x_t, \tau_{t+H}, E_H)$ inside `solve_horizon_joint_milp`, evaluating $\Delta_\phi(\phi_t)$ strictly on current causal features $\phi_t \in \mathcal{F}_{t-1}$ paired with deterministic future clock bucket $\tau_{t+H} = (\tau_t + H_{\mathrm{rem}})\bmod 288$ (zero future market look-ahead).

---

## Part B · Mechanistic Reserve-Boundary & Inverse Certificates (5 MW Standalone Battery)

*(The foundational single-battery derivations below explain why learned value approximation succeeds where ad-hoc local reserve rules and shadow duals fail.)*

## 1. Battery state and dispatch (5 MW single-battery audit model)

Let `E_t` be stored energy in MWh. The battery has capacity `E_max = 20 MWh`,
power limit `P_max = 5 MW`, charge/discharge efficiency `η_c = η_d = 0.94868`,
and a five-minute interval `Δt = 1/12 h`. With charge `c_t` and discharge `d_t`
in MW, the transition is

\[
E_{t+1}=E_t+\eta_c c_t\Delta t-\frac{d_t\Delta t}{\eta_d}.
\]

The physical power limits are

\[
0\le c_t\le P_{\max},\qquad 0\le d_t\le P_{\max}.
\]

At the simulated state, the available discharge and charge are additionally
bounded by stored energy and free capacity:

\[
d_t\le \frac{\eta_d E_t}{\Delta t},\qquad
c_t\le \frac{E_{\max}-E_t}{\eta_c\Delta t}.
\]

## 2. Price-contingent bid LP

The controller submits six discharge bands with prices

\[
p^d=(85,150,350,1500,5000,15000)\ \text{AUD/MWh}
\]

and four charge bands with prices

\[
p^c=(-450,-25,15,45)\ \text{AUD/MWh}.
\]

Let `q^d_b ≥ 0` and `q^c_b ≥ 0` be the offered quantities. A band clears in
scenario `s` according to the scenario price, so define the clearing masks

\[
m^d_{s,b}=\mathbf 1\{\pi_s\ge p^d_b\},\qquad
m^c_{s,b}=\mathbf 1\{\pi_s\le p^c_b\}.
\]

The scenario-cleared discharge and charge are

\[
d_s(q)=\sum_b q^d_b m^d_{s,b},\qquad
c_s(q)=\sum_b q^c_b m^c_{s,b}.
\]

The scenario post-dispatch energy and cash flow are

\[
E'_s(q)=E_t-\frac{\Delta t}{\eta_d}d_s(q)
+\eta_c\Delta t\,c_s(q),
\]

\[
C_s(q)=\Delta t\left[
(\pi_s-c_{\rm wear})d_s(q)
-(\pi_s+c_{\rm wear})c_s(q)
\right],
\]

with wear `c_wear = 10 AUD/MWh`.

The continuation value is part of the objective, not a post-processing term.
With concave `V`, define the scenario return

\[
G_s(q;V)=C_s(q)+V(E'_s(q)).
\]

The bid LP solves

\[
\boxed{
\max_{q\in\mathcal Q(R)}
\mathbb E_s[G_s(q;V)]
-\beta\,\operatorname{CVaR}_\alpha\!\left(-G_s(q;V)\right)
}
\]

with `β = 0.05` and `α = 0.20`. The feasible set `Q(R)` includes the band
power limits, the scenario energy feasibility and the reserve row.

In the implementation, `V` is represented by supporting hyperplanes
`V(E)=min_k(a_kE+b_k)`. The LP introduces a scenario continuation variable
`z_s` with

\[
z_s\le a_kE'_s(q)+b_k\quad\text{for every supporting line }k,
\]

so at the optimum `z_s=V(E'_s(q))` for the hypograph formulation. Setting
`V=0` removes continuation value while retaining CVaR risk sensitivity. The
risk-neutral, no-continuation baseline additionally sets `β=0`. This is the
term that the learned critic modifies and the inverse certificates test.

## 3. Reserve row and effective allowance

The only reserve-dependent row is

\[
\frac{\Delta t}{\eta_d}\sum_{b:p^d_b<5000}q^d_b
\le \max\{0,E_t-R(E_t)\}.
\]

Because the physical power row bounds the left side by

\[
\delta=\frac{P_{\max}\Delta t}{\eta_d}
=\frac{5(1/12)}{0.94868}
=0.43920675745948756\ \text{MWh},
\]

define the **effective protected allowance**

\[
a_R(E)=\min\{\delta,\max(0,E-R(E))\}.
\]

### Proposition (effective-constraint equivalence)

If two reserve curves satisfy `a_{R_1}(E)=a_{R_2}(E)` for every `E`, the
reserve rows are identical in effect and the feasible bidding sets coincide.

This is a sufficient condition. A different right-hand side can still produce
the same feasible set if another constraint binds.

### Adaptive reserve rule and corrected layer

The adaptive reserve rule (`scripts/v47_*`) is

\[
R_{\mathrm{adapt}}(E)=\operatorname{clip}(16-4\max(0,E-16),0,20).
\]

The scalar baseline is `R=16`. Using the actual efficiency:

| Quantity | Value |
|---|---:|
| Layer width `δ` | **0.4392067575 MWh** |
| Fraction of 20 MWh | **2.196%** |
| Scalar row redundant at | **16.4392067575 MWh** |
| Adaptive row redundant at | **16.0878413515 MWh** |
| Maximum effective difference | **0.3513654060 MWh** |

Thus `R_adapt` differs from `R=16` only on

\[
16<E<16.4392067575.
\]

A boundary-local policy that equals `R_adapt` inside this layer and `R=16` outside
reproduces `R_adapt` exactly on all 14 evaluated events.

## 4. Economic value and counterfactual advantage

For a policy trajectory, define terminal-adjusted net value

\[
J=\sum_t r_t+\bar\pi\,(E_T-E_0),
\]

where `\bar\pi` is the event's causal terminal mark. The paired event gain is
`J_adapt - J_base`. The headline comparison against `R=16` is **+147.218
AUD/event**, but the tuned constant `R=15.80` captures **90.1%** of the total
gain. The residual feedback advantage is `+14.55 AUD/event`, with 5/14 wins.

At a matched state, the one-step counterfactual compares:

- **reference:** scalar bid at the state, then scalar policy afterward;
- **intervention:** `R_adapt` bid at the same state, then the same scalar policy.

The realized advantage is

\[
A=\sum_t r_t^{\rm int}-\sum_t r_t^{\rm ref}
+\bar\pi\,(E_T^{\rm int}-E_T^{\rm ref}).
\]

In 28 audited states the reserve shadow is positive everywhere, but
`A` ranges from **−584.50 to +833.91 AUD**, with Spearman correlation
**−0.098**. The local dual is not a sequential value function.

## 5. Inverse optimization: one common value function

The inverse question is whether a target bid `q_i^*` at each inventory level
`E_i` is optimal for the unconstrained LP under one common concave,
nondecreasing continuation value `V`:

\[
\exists V\in\mathcal V_{\rm concave}\quad\text{such that}\quad
q_i^*\in\arg\max_{q\in\mathcal Q}J(E_i,q;V)
\quad\forall i.
\]

The inverse LP represents `V` by supporting hyperplanes and checks the normal
cone/KKT conditions for the target bid. A positive inverse slack is a
fixed-weight nonrepresentability certificate. A zero slack is only a
certificate if the reconstructed forward LP reproduces the target objective
within tolerance.

### Mechanistic audit corrections

1. **Supporting-hyperplane reconstruction.** The old forward check appended a
   flat left line at the minimum value, which forced the reconstructed
   function to a constant. The corrected reconstruction uses the inverse
   supergradients:

   \[
   V(E)=\min_s\{V(E_s)+g_s(E-E_s)\}.
   \]

   All three single-state full certificates then reproduce the target bid with
   objective regret below **3×10⁻⁸ AUD**.

2. **CVaR fixed point.** The weights actually used in the inverse LP must
   minimize weighted payoff over the lower-tail CVaR risk envelope:

   \[
   w_{\rm LP}\in\operatorname{argmin}_{w\in W}w^\top y,\qquad W=\{w:0\le w_i\le 1/(\alpha S),\ \sum_i w_i=1\}.
   \]

   Equality with one particular deterministic weight selection is stronger
   than necessary when worst scenarios are tied.

### Certificate status

| Test | Result |
|---|---|
| Reduced three-state, risk-neutral | Nonrepresentable; slacks **17.577 / 10.223 / 6.558 AUD** |
| Single-state full CVaR/charging | Forward-verified; objective regret < **3×10⁻⁸ AUD** |
| Joint three-state main | **13/18 converged** certificates, **5 unresolved**, 0 representable |
| Joint three-state robust | **49/63 converged**, **14 unresolved**, 0 representable |

The joint result is a fixed-weight numerical certificate across tested
initializations, not a universal theorem over every CVaR subgradient.

## 6. Reduced-model CVaR certificate

The finite-candidate reduced model has value

\[
t_{\rm finite}=382/21=18.1904761905\ \text{AUD}.
\]

The continuous reduced-model value is

\[
t_{\rm continuous}=24.7065155\ \text{AUD},
\]

with bracket `[24.7065155467, 24.7065155772]` and width `3.05×10⁻⁸ AUD`.
The old `315.09` witness is withdrawn. The worst continuous bid is

\[
q=(0,0.57,4.43,0,0,5)\quad\text{at }E=4\ \text{MWh}.
\]

Scope: three scenarios, two energies, six bands, mean-CVaR `β=0.5`,
`α=0.2`. This is not a full-market certificate.

## 7. What is claimed and what is not

**Claimed:**

- exact zero-violation physical and 4-FCAS reserve sustainment for the co-located 20 MW PV + 20 MWh/10 MW BESS behind a 15 MW connection;
- chronological NSW1 generalization of strictly causal `Learned-MPC + V_phi` (`57.0%` of benchmark incremental value, `+79,792 AUD/win`, `7/7` wins over Rolling MILP MPC with CI `[+2,437, +32,526]`), controlled causal terminal-critic ablation (`+17,055 AUD/win` `7/7` in NSW1; `+11,385 AUD/win` `13/15` across all 15 windows over linear-terminal 12-step L-MPC with CI `[+4,107, +20,590]`), and `Neural-ADP` (`+2,987 AUD/win`, `12/15` wins over Stationary SDP);
- cross-region transfer limitation on zero-shot SA1 alongside measured pre-2026 SA1 adaptation gains (`SA1-Adapted Neural-ADP` `+37,072 AUD/win`, `8/8` wins `+18,678` over zero-shot);
- exact effective-boundary equivalence (`0.4392 MWh`), tuned-constant challenge (`90.1%`), local shadow vs long-term advantage failure (`−0.098`), single-state representability (`<3×10⁻⁸`), fixed-weight joint nonrepresentability (`49/63`), and reduced CVaR certificate (`24.7065155`).

**Not claimed:**

- cross-region SA1 zero-shot superiority without regional fine-tuning;
- price-impact modeling (dispatch is evaluated in a price-taking proxy);
- universal spread over every unenumerated CVaR subgradient.

## 8. Key artifacts

- `reports/v50_coopt/v50_coopt_summary.json` & `website/v50_coopt.json`
- `website/downloads/v50_coopt_events15.csv` & `v50_coopt_verification.json`
- `reports/v47/v47_scalar_challenge.json`, `reports/v47/v47_boundary.json`
- `reports/v49/v49_advantage.json`, `v49_representability*.json`, `v49_3_2_audit.md`
