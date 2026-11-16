# V45: exact mixed-CVaR certificate and day-level threshold audit

**Status:** completed. The V38 CVaR case is **certified** for the finite
17-candidate reduced model at **382/21 = 18.1904761905 AUD**. The old 14.82
figure and the “open” status are withdrawn. The continuous extension is larger
and is certified in V46 at **24.7065155 AUD**. The threshold-corrected 627/16
ladder is **not** an economic improvement: its event-level gain does not
survive the day-level paired audit.

## 1. The corrected mixed-CVaR inverse problem

For a bid \(q\), scenario \(e\), production cash \(c_e(q)\), post-energy
\(e_e(q)\), and a common nondecreasing concave continuation value \(V\), the
mean-CVaR objective is

\[
J(q;V)=\frac1S\sum_{e=1}^{S}\bigl[c_e(q)+V(e_e(q))\bigr]
+\beta\min_{e}\bigl[c_e(q)+V(e_e(q))\bigr],
\qquad \beta=0.5 .
\]

CVaR minimises **each payoff vector over its own worst scenario**. The
V38 implementation instead modelled the difference of two CVaRs with one
shared selector, i.e. \(\min_s A_s-\min_s B_s\) computed as
\(\min_s(A_s-B_s)\), and it omitted the mean continuation value. Both errors
are corrected here.

The inverse problem is the disjunctive MILP

\[
\max_{V,t}\;t
\quad\text{s.t.}\quad
J(q^\star;V)-J(q;V)\ge t
\quad\forall q\in\mathcal Q\setminus\{q^\star\},
\]

with one auxiliary \(m_k\) and one binary selector per bid \(k\), so that
\(m_k=\min_e[c_e(q_k)+V(e_e(q_k))]\). The big-M lower bound is
\(m_k\ge c_e+V(e_e)-M(1-z_{k,e})\), i.e. **minus** \(M z\). The earlier
\(+Mz\) sign made the selector nonbinding and returned \(t=0\).

## 2. Exact finite-candidate result

The reduced model is the V38 three-band/three-scenario model:
\(p_d=(100,300,15000)\), \(p_c=(10,50,200)\), \(\pi=(150,500,20000)\),
\(\beta=0.5\), \(\alpha=0.2\), \(E\in\{4,8\}\), and the cap target
\(q_d^\star=(0.57,0,4.43)\), \(q_c^\star=0\).

The candidate set is the 16 \(0/q_{\max}\) discharge/charge patterns plus the
target. The exact MILP returns

\[
t^\star=\frac{382}{21}=18.19047619047619\ \text{AUD},
\]

attained at state 1 by the alternative `d050c500`; state 0 attains the same
gap through several charging-assisted alternatives. Consequently, **no common
nondecreasing concave \(V\) makes the cap target optimal** over this candidate
set; every \(V\) has a violated alternative with objective advantage at least
18.190476 AUD.

### Independent checks

| Check | Result |
|---|---|
| Fixed-selection LP (no binaries, no big-M) | \(t=18.19047619054056\), difference \(6.8\times10^{-14}\) |
| True objective at the returned \(V\) | \(18.190476190539812\le t+10^{-6}\) |
| Big-M stability, \(M=10^4,10^5,10^6\) | all valid, same \(t\) to \(10^{-6}\) |
| Mean cross-check, \(\beta=0\) | \(18.414742952064728\), matches V38 |
| Binding alternative | state 1, `d050c500` |

The fixed-selection LP fixes the worst scenario selected by the MILP and
re-solves a pure LP. Its agreement to \(6.8\times10^{-14}\) shows the
certificate does not depend on the MILP auxiliary construction.

### Why mixed risk weights do not change the evaluation

For \(S=3\) and \(\alpha=0.2\), \(1/(\alpha S)=5/3>1\), so the CVaR dual set is
the full simplex. The minimum of a linear function over the simplex is attained
at a one-hot vertex. Thus mixed CVaR weights are irrelevant for evaluating a
fixed bid; the remaining difficulty is only the per-bid worst-scenario
disjunction, which the MILP handles exactly. The earlier “mixed-weight
saddle-point” concern is resolved, not assumed away.

### Scope limit

This is a **finite 17-candidate certificate**, not a continuous-model
certificate. Fractional band splits attain larger violations at the returned
\(V\): the exact continuous separator finds
\(q=(0,0.57,4.43,0,0,5)\) at \(E=4\) with a **25.8244 AUD** violation, so the
finite 18.190476 does not extend. The continuous cutting-plane certificate is
**24.7065155 AUD**, bracketed to about \(3\times10^{-8}\) AUD, in V46
(`reports/v46/v46_cvar_continuous.json`). The earlier claim that
\(q=(0,0.57,0,0,0,5)\) has a 315.09 AUD violation is **withdrawn**: that bid is
below the target at both the finite and continuous \(V\).

## 3. Threshold audit: 627/16 is not an economic improvement

The one-row ladder `[(627.0421789801134, 16.0)]` was the only candidate that
beat the scalar R=16 at event level: +2,198.001 AUD/event over the five reused
V27 validation events, with no event-level loss. That gain does **not** survive
a day-level paired audit.

| Level | Estimate | 95% interval |
|---|---:|---|
| Event mean gain | +2,198.001 AUD/event | — |
| Day mean gain | +314.000 AUD/day | iid bootstrap \([-607.457, 1436.863]\) |
| Day mean gain | +314.000 AUD/day | event-cluster \([-0.000, 633.969]\) |
| Day-level CVaR95 | \(-4{,}685.037\) AUD/day | — |
| Worst day | \(-9{,}365.103\) AUD | — |

Only 3 of 35 day blocks are positive, 29 are zero, and 3 are negative. The
positive mass is three days; the event-cluster interval touches zero. No
economic improvement is certified.

### Bid-equivalence

On the deployed six-band grid
\(\text{GRID6}=(85,150,350,1500,5000,15000)\), the reserve row counts only
bands priced **below** the threshold. Hence every threshold in
\((350,1500]\) produces the identical bid. The audit confirms that 351, 627,
and 1500 give exactly the same event revenues (maximum absolute difference
0.0). The 627 value is the V42 certificate inside that equivalence class; it
is not a unique economic threshold.

### Higher reserve

The `r20_t627` variant has a larger day mean (+591.607 AUD/day) but a negative
event-level loss on at least one event (\(-472.365\) AUD), a worst day of
\(-1{,}074.238\) AUD, and both 95% intervals include zero
(\([-151.207,1623.341]\), cluster \([-276.540,1785.510]\)). It is not
certified either.

### Mechanism

The scalar wins because it owns the spike option. Every winning alternative in
the event forensics has zero change in spike revenue; losers lose spike
capture. The apparent option-decay rule (release the reserve in the last 24h)
is end-of-window liquidation known ex post, not a causal spike improvement,
and is rejected. Pre-event features do not identify the 2024-05 loss week.

## 4. What this establishes

- The V38 CVaR impossibility claim is replaced by an **exact finite-candidate
  certificate** of 18.190476 AUD. The continuous extension is larger:
  **24.7065155 AUD** (V46).
- The certificate is independently verified by a fixed-selection LP and a
  mean-objective cross-check.
- The 627/16 threshold ladder and the 20 MWh variant are **negative** results:
  no day-level-certified gain over scalar R=16.
- Representation and economic improvement remain separate questions.

## 5. Caveats

- The panel is reused (five V27 validation events, 35 day blocks); no FWER
  claim and no fresh holdout.
- The finite certificate is 18.190476 AUD; the continuous value is
  24.7065155 AUD (V46), not the finite number.
- The day-level bootstrap treats correlated day blocks as independent; the
  event-cluster interval is the more conservative check.
- The December 2026 window remains frozen and prospective.

## 6. Files

- `scripts/v45_cvar_exact.py` — exact mixed-CVaR MILP, fixed-selection LP,
  mean cross-check, big-M variants.
- `scripts/v45_threshold_audit.py` — five-event threshold experiment and
  day-level bootstrap.
- `reports/v45/v45_cvar_exact.json` — certificate, selected scenarios,
  per-state gaps, checks.
- `reports/v45/v45_threshold_audit.json` — event/day summaries, equivalence,
  conclusion.
- `reports/v45/v45_threshold_events.csv`, `v45_threshold_days.csv`,
  `v45_threshold_gains.csv` — raw event/day revenues and paired gains.
- `tests/test_v45.py` — nine regression tests, including a from-scratch MILP
  rerun that guards the \(-Mz\) sign convention.
