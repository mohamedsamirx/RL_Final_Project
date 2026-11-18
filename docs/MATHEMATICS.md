# Mathematical formulation and claim boundaries

This document collects the mathematical objects used by the V49.3.2 release.
It is not a substitute for the experiment reports, but it states the model,
the boundary theorem, the inverse certificates and the exact scope of the
claims.

## 1. Battery state and dispatch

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

Let `q^d_b ≥ 0` and `q^c_b ≥ 0` be the offered quantities. For scenario `s`
with price `π_s`, the scenario cash flow is

\[
\Pi_s(q)=\Delta t\sum_b q^d_b(\pi_s-c_{\rm wear})_+{}
+\Delta t\sum_b q^c_b(-\pi_s-c_{\rm wear})_+,
\]

with wear `c_wear = 10 AUD/MWh`. The scenario post-dispatch energy is

\[
E'_s(q)=E_t-\frac{\Delta t}{\eta_d}\sum_b q^d_b
+\eta_c\Delta t\sum_b q^c_b.
\]

The bid LP maximizes

\[
\max_{q\in\mathcal Q(R)}
\mathbb E[\Pi_s(q)]
-\beta\,\operatorname{CVaR}_\alpha\bigl(-\Pi_s(q)\bigr),
\]

with `β = 0.05` and `α = 0.20`. The feasible set `Q(R)` includes the band
power limits, the scenario energy feasibility and the reserve row.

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

### V46 rule and corrected layer

The V46 rule is

\[
R_{\mathrm{V46}}(E)=\operatorname{clip}(16-4\max(0,E-16),0,20).
\]

The scalar baseline is `R=16`. Using the actual efficiency:

| Quantity | Value |
|---|---:|
| Layer width `δ` | **0.4392067575 MWh** |
| Fraction of 20 MWh | **2.196%** |
| Scalar row redundant at | **16.4392067575 MWh** |
| V46 row redundant at | **16.0878413515 MWh** |
| Maximum effective difference | **0.3513654060 MWh** |

Thus V46 differs from `R=16` only on

\[
16<E<16.4392067575.
\]

A boundary-local policy that equals V46 inside this layer and `R=16` outside
reproduces V46 exactly on all 14 evaluated events.

## 4. Economic value and counterfactual advantage

For a policy trajectory, define terminal-adjusted net value

\[
J=\sum_t r_t+\bar\pi\,(E_T-E_0),
\]

where `\bar\pi` is the event's causal terminal mark. The paired event gain is
`J_V46 - J_base`. The headline comparison against `R=16` is **+147.218
AUD/event**, but the tuned constant `R=15.80` captures **90.1%** of the total
gain. The residual feedback advantage is `+14.55 AUD/event`, with 5/14 wins.

At a matched state, the one-step counterfactual compares:

- **reference:** scalar bid at the state, then scalar policy afterward;
- **intervention:** V46 bid at the same state, then the same scalar policy.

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

### V49.3.2 corrections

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
   belong to the CVaR subdifferential at the resulting payoff:

   \[
   w_{\rm LP}\in\partial\,\operatorname{CVaR}(\text{payoff}).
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

The V45 finite-candidate reduced model has value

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

- exact effective-boundary equivalence and V46 boundary locality;
- the tuned-constant challenge;
- local shadow vs long-term advantage failure on the audited sample;
- single-state full representability after the reconstruction repair;
- fixed-weight joint nonrepresentability for the converged tests;
- the reduced-model finite/continuous CVaR certificate.

**Not claimed:**

- a universal adaptive-controller superiority;
- a fresh holdout or FWER-corrected significance;
- a universal spread of full-model CVaR subgradients;
- representability implies profitability;
- a deployable decision-point controller;
- a full-market continuous CVaR certificate.

## 8. Key artifacts

- `reports/v47/v47_scalar_challenge.json`
- `reports/v47/v47_boundary.json`
- `reports/v49/v49_advantage.json`
- `reports/v49/v49_representability.json`
- `reports/v49/v49_representability_full.json`
- `reports/v49/v49_representability_joint.json`
- `reports/v49/v49_representability_joint_robust.json`
- `reports/v49/v49_3_2_audit.md`
