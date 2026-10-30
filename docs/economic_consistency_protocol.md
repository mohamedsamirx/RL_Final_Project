# Economic consistency and control-mechanism audit

**Status: post-outcome audit protocol.** Frozen 2026-10-29 after the V6 review
identified a large block-1 passive-solar gap. This is a supplementary diagnostic:
it changes no frozen controller, date, model, seed, activation path or blocked
calendar result. It is not a new policy study and does not reopen the failed
learner-promotion gate. August 2025 remains unacquired.

## Question

Why does the fixed joint-MPC block of October 22–28, 2026 earn substantially
less than a passive-solar reference, and is that gap unusual across previously
evaluated periods? Decompose the gap into battery trading cash, curtailment,
reserve activation, capacity income, wear and terminal inventory; separate
grid-headroom curtailment from additional planned curtailment; compare issued
and realized solar/price signals; and quantify cycling and wear sensitivity on
fixed trajectories.

## Passive-solar reference

For a test week, with battery idle, reserve disabled and solar export capped at
the shared connection:

\[
V_{\rm passive}=\sum_t p_t\min(z_t,\bar z)\Delta,
\]

where \(p_t\) is the realized energy price, \(z_t\) realized solar, \(\bar z\)
the connection limit (15 MW), and \(\Delta=1/12\) hour. The reference has zero
wear, zero reserve revenue and constant SOC. It is a comparison benchmark, not
a deployable strategy: it ignores battery arbitrage, reserve obligations and
the controller's information set.

For each saved trajectory, marked value is

\[
V_{\rm marked}=\sum_t r_t + v\,(E_T-E_0),
\]

where \(r_t\) is saved simulated cash less wear, \(v\) the period's first-14-day
median price, and \(E_0,E_T\) starting and ending SOC. Define
\(\Delta V=V_{\rm marked}-V_{\rm passive}\).

## Waterfall identity

For the joint energy/reserve schema, let \(c_t,d_t,r_t\) be charge, discharge
and enabled reserve, \(a_t\) actual curtailment, \(\bar a_t=\max(z_t-\bar z,0)\)
passive-only curtailment, and \(u_t\) activation energy. Then

\[
\Delta V =
\underbrace{\sum_t p_t(d_t-c_t)\Delta}_{\text{battery trade}}
+\underbrace{\sum_t p_t(\bar a_t-a_t)\Delta}_{\text{curtailment effect}}
+\underbrace{\sum_t p_t u_t}_{\text{activation energy}}
+\underbrace{\sum_t q_t r_t\Delta}_{\text{capacity}}
-\underbrace{\sum_t w[(c_t+d_t)\Delta+u_t]}_{\text{wear}}
+\underbrace{v(E_T-E_0)}_{\text{terminal}}.
\]

For the energy-only seasonal schema, activation is zero and the reserve term is
the saved reserve revenue. The audit must reconcile every trajectory to
\(10^{-8}\) AUD. Passive solar cash is common across controllers within a week
and cancels in controller-versus-controller differences.

## Curtailment split

At each interval define

\[
h_t=\max(z_t+d_t-c_t+r_t-\bar z,0),
\qquad
e_t=\max(a_t-h_t,0).
\]

\(h_t\) is the curtailment required by the realized connection headroom;
\(e_t\) is additional planned curtailment beyond that requirement. For the
joint schema the saved curtailment fraction \(f_t\) must satisfy
\(a_t=\max(h_t,z_t f_t)\) within numerical tolerance. The additional value at
actual prices is \(\sum_t p_t e_t\Delta\); it is a **counterfactual solar
revenue loss**, not guaranteed recoverable profit, because changing curtailment
changes later SOC, reserve feasibility and prices paid.

Report total, headroom, additional and passive-only curtailment MWh; additional
value; and the share of additional curtailment at intervals where the issued
current price forecast is negative versus nonnegative. Compare issued and
realized solar/price errors (MAE, RMSE, bias) for the block-1 forecast.

## Wear and cycling

For fixed saved actions, define throughput
\(T=\sum_t[(c_t+d_t)\Delta+u_t]\) and equivalent full cycles
\(T/(2C)\), with \(C=20\) MWh. Recompute marked value under counterfactual
uniform wear rates \(w\in\{1,5,10,20,50\}\) AUD/MWh:

\[
V_{\rm marked}(w)=V_{\rm marked}(1) + (1-w)T.
\]

This is **accounting-only sensitivity**: actions, SOC, reserves and prices are
unchanged. It is not a reoptimization and cannot establish the best wear rate or
a new policy ranking. Report every period/method/seed/path and equal means.

## Strict control validation

The existing executor clips curtailment fractions into \([0,1]\). The audit
does not modify that frozen executor, because changing it would invalidate
source locks and prior results. Instead, add an independent strict validator
and test it on a deliberately out-of-range control. The audit also checks every
saved joint control for finite values, nonnegative charge/discharge/reserve,
binary mode, power/energy/reserve headroom, connection limits and curtailment
fraction bounds. Any material violation is reported; no saved value is repaired.

## Panel

Include existing saved trajectories from:

- Fresh calendar block 1 (October 22–28, 2026): joint, FQI, advantage FQI and
  Q24 ranker, all seeds/paths.
- July 2025 development: joint and the three learned families, all seeds/paths.
- Reserve-validation January/April/July 2025: joint, energy-only, persistence
  and fixed-mark experts, all saved IID paths.
- Expanded seasonal January/April/July 2026: rule, persistence variants,
  ridge-default, ridge-selected, seasonal and the oracle diagnostic.

Period and method means are descriptive; seeds and synthetic paths are not
independent market weeks. Overlapping July periods are labeled as the same
market week. No p-values, significance-driven stopping or policy selection.

## Preservation

The eight-block calendar study remains frozen at 1/8 completed. This audit must
not change its runner, verifier, dates, policies or primary analysis. Any
feedback-curtailment model or reoptimization under different wear would be a new
control-information experiment, not part of this audit.

## Outputs

`reports/economic_consistency/` will contain the waterfall, panel summary,
curtailment split, forecast diagnostic, wear sensitivity, strict-validation
report, independent verification and README. Source hashes and input paths are
frozen before computation. Do not overwrite previous study outputs.
