# V49: Identifiable reserve decisions, corrected boundary, and long-term advantage

**Status:** completed (V49.3.2 inverse-certificate repair). V49 corrects the V47 efficiency constant, proves the
effective-constraint equivalence, decomposes the delayed-spike loss, and tests
whether the reserve shadow price predicts the realized long-term advantage of a
boundary intervention.

The headline result is negative and useful:

> The reserve shadow price is a local marginal value. It is positive at every
> boundary state we examined, but it does not rank the realized long-term
> advantage. In the 28 largest action-differing states the Spearman
> correlation is **−0.098**; the same event contains a **+833.9 AUD** and a
> **−584.5 AUD** intervention, both with positive shadow prices.

The V49.3.2 audit note is `reports/v49/v49_3_2_audit.md`; it records the
supporting-hyperplane and CVaR fixed-point corrections in detail.

The controlled joint representability test has **no representable case** in 18
configurations: **13/18** are converged fixed-weight certificates and **5/18**
are unconverged. The robust 63-run audit gives **49/63** converged
certificates, **14/63** unconverged and **0** representable. The earlier
single-state full result survives the repaired forward check: the single-state
full 10-band CVaR/charging bids are representable for the tested CVaR weights.
This closes the V47 empirical stage and supports a sharper research story:
**constraint relevance, decision representability, and long-term value are
three different questions.**

---

## 1. Efficiency correction: \(\delta=0.4392067575\), not 0.438596

The actual simulator battery (`scripts/v25_common.py`) uses
`eta_discharge=0.94868`, not 0.95. Therefore

\[
\delta=\frac{P_{\max}\Delta t}{\eta_d}
=\frac{5(1/12)}{0.94868}
=0.43920675745948756\text{ MWh}.
\]

| Quantity | Old V47 | Corrected |
|---|---:|---:|
| Layer width | 0.4385964912 | **0.4392067575** |
| Fraction of capacity | 2.1929% | **2.1960%** |
| Scalar redundant at | 16.4385964912 | **16.4392067575** |
| V46 redundant at | 16.0877192982 | **16.0878413515** |
| Max effective difference vs scalar | 0.3508771930 | **0.3513654060** |

The previously reported 12 bid differences at \(E=16.439152\) are **inside**
the corrected layer. They were not solver degeneracy. After the correction the
matched-state audit gives:

| SOC band | States | Bid differences |
|---|---:|---:|
| \(E\le16\) | 16,834 | **0** |
| \(16<E<16.439207\) | 1,294 | **1,294** |
| \(E\ge16.439207\) | 1,360 | **0** |

All 1,294 boundary states have a positive protected-discharge difference:
mean +1.543 MW, maximum +3.999 MW. The boundary-local policy still reproduces
V46 exactly on all 14 events (max revenue and spike difference 0.0).

---

## 2. Effective-constraint equivalence

The only reserve-dependent constraint in the bid LP is

\[
\frac{\Delta t}{\eta_d}\sum_{b:p_b<5000}q_b
\le \max(0,E-R(E)).
\]

The physical power row implies the left-hand side is at most \(\delta\).
Define the **effective protected allowance**

\[
a_R(E)=\min\{\delta,\max(0,E-R(E))\}.
\]

**Proposition.** If \(a_{R_1}(E)=a_{R_2}(E)\) for every \(E\), then the two
reserve rows are identical in effect and the feasible bidding sets coincide.
The condition is sufficient, not necessary: a different right-hand side can
still produce the same feasible set if other constraints bind.

**Corollary (identifiability).** Any two reserve curves with the same
\(a_R\) are observationally equivalent in the bid LP. The portion of a reserve
curve above the saturation point cannot affect bids.

Verified classes:

- **V46 \(\equiv\) boundary-local slope −4.** Both have
  \(a(E)=\min\{\delta,5(E-16)_+\}\).
- **V46 \(\ne\) scalar \(R=16\).** They differ exactly on
  \((16,16.439207)\).
- **V46 \(\ne\) constant 15.80.** They cross at **16.05 MWh** and rejoin at
  **16.239207 MWh**:
  - \(15.8<E<16.05\): the constant is more permissive;
  - \(16.05<E<16.239207\): V46 is more permissive;
  - \(E\ge16.239207\): both are unrestricted.

Allowance table (MWh):

| \(E\) | Scalar 16 | V46 | Constant 15.80 |
|---:|---:|---:|---:|
| 15.80 | 0 | 0 | 0 |
| 15.90 | 0 | 0 | 0.100 |
| 16.00 | 0 | 0 | 0.200 |
| 16.05 | 0.050 | 0.250 | 0.250 |
| 16.10 | 0.100 | 0.439 | 0.300 |
| 16.20 | 0.200 | 0.439 | 0.400 |
| 16.25 | 0.250 | 0.439 | 0.439 |
| 16.44 | 0.439 | 0.439 | 0.439 |

The V46 and constant policies are not just different parameterizations of the
same curve. They make **opposite trades at low versus high inventory**: the
constant sells more aggressively below 16.05, V46 above it. That is the entire
remaining behavioral difference.

Artifacts: `reports/v49/v49_equivalence.json`,
`v49_allowance_table.csv`, `v49_allowance_grid.csv`.

---

## 3. Spike decomposition: the inserted spike is not the loss

V47's 24 h delayed-spike case reported a 1,636.33 AUD loss and a 1,792.61 AUD
spike-revenue loss. Interval-by-interval decomposition shows the aggregate
figure is misattributed if read as the inserted spike's value.

| Component | AUD |
|---|---:|
| Inserted spike interval (t=773) | **0.000** |
| Other spike intervals | **−1,792.614** |
| Non-spike intervals | +174.918 |
| All rewards | −1,617.696 |
| Terminal adjustment | −18.631 |
| Total | **−1,636.327** |

The inserted spike clears **5 MW under both policies**, so its own revenue
difference is zero at 5,000, 10,000 and 20,000 AUD/MWh. The entire spike loss
appears at a **later historical spike** at t=832 (10,031 AUD/MWh), where the
scalar discharges 2.147 MW and the rule discharges 0. The inserted spike
changes the subsequent trajectory and leaves the rule empty at that later
scarcity interval. The 5k/10k/20k invariance is therefore expected: the
inserted interval clears the same quantity at all three prices.

This is a more precise statement:

> A delayed spike can change the trajectory so that a **later** scarcity
> interval is missed. The aggregate spike metric measures that downstream
> effect, not the inserted interval itself.

Artifact: `reports/v49/v49_spike_decomposition.json`.

---

## 4. Counterfactual advantage: local shadow is not enough

At each selected boundary state we compare two branches:

- **reference:** scalar bid at the state, then scalar policy afterward;
- **intervention:** V46 bid at the same state, then scalar policy afterward.

The realized advantage is

\[
A(s,a_{\mathrm{V46}})
=\sum_t r_t^{\mathrm{intervention}}
-\sum_t r_t^{\mathrm{reference}}
+\text{terminal}\cdot(E_T^{\mathrm{intervention}}-E_T^{\mathrm{reference}}).
\]

Future prices are used to **measure** consequences, not to choose actions.

### 4.1 Most bid differences do not clear

In the one-state-per-event pilot, 11 of 14 sampled boundary states had **zero
realized discharge difference**: the extra protected bid did not clear at the
actual price. The bid-feasible difference is not the same as an action
difference. This is the decision-point phenomenon: only states where the
extra quantity clears matter.

A scan of all 1,294 boundary states found **100** states with a nonzero
cleared discharge difference. The counterfactual below is run on the **28**
with the largest cleared difference per event (top two per event). The
selection is deterministic and does not use future advantage.

### 4.2 Results

| Statistic | Value |
|---|---:|
| Counterfactual states (of 100 action-differing) | **28** |
| Mean advantage | **+61.91 AUD** |
| Median advantage | +32.41 |
| Min / max | **−584.50 / +833.91** |
| Positive / negative | **21 / 7** |
| Mean reserve shadow | 67.70 AUD/MWh |
| Pearson(shadow, advantage) | 0.330 |
| Spearman(shadow, advantage) | **−0.098** |

The shadow price is positive at **all 28** states. It still fails to rank the
realized advantage. The clearest pair is inside `v27_val_2024_02_cluster`:

| t | Price | Cleared Δ MW | Shadow | Local estimate | Realized advantage |
|---:|---:|---:|---:|---:|---:|
| 443 | 300 | 3.306 | 72.09 | +20.93 | **−584.50** |
| 516 | 3027 | 3.806 | 172.63 | +57.71 | **+833.91** |

Both have positive shadow; one loses 584 AUD and the other gains 834 AUD. The
local estimate (shadow × released MWh) is not just noisy; it is an order of
magnitude too small and cannot distinguish the sign.

Other examples:

- `v27_val_2024_11_long` t=2216: shadow 98.32, realized **−55.32**.
- `v27_val_2025_04_short` t=1073: shadow 62.19, realized **+212.42**.
- `v27_val_2025_02_short` t=2153: shadow 48.57, realized **+17.40**.

The local dual measures the marginal value of relaxing the reserve row at the
current LP. It does not account for the future price path, the option value of
stored energy, or the later clearing opportunities. A positive shadow is a
necessary local condition for a beneficial release, not a sufficient one.

Artifact: `reports/v49/v49_advantage.json`, `v49_advantage.csv`,
`v49_action_states.csv`.

### 4.3 What this establishes

This is the RL diagnostic the V38 note asked for:

> A large reserve shadow price does **not** predict a positive long-term
> intervention advantage.

It connects the KKT/local-sensitivity mathematics to the central RL problem of
long-term consequences. It also explains why the fine-constant and spike
results are not contradictory: the policy's mean gain and its tail loss both
come from a small number of states where the extra protected bid actually
clears, and the sign depends on what happens afterward.

**Caveat:** the counterfactual branch changes one interval and then follows the
scalar reference. It is not a full dynamic-programming advantage. The 28-state
sample is selected from 100 action-differing states and comes from the reused
V27 events. The result is a simulator diagnostic, not a theorem.

---

## 5. V48 pre-data amendment

V48's original freeze is preserved. A pre-data amendment (`V48-A1`) corrects
two implementation details before any 2026-12 data exist:

1. **Bootstrap rule made explicit.** The original prose said a bootstrap
   interval containing zero is inconclusive, but the implementation's support
   rule did not check the interval. The effective rule requires both 95% day
   bootstrap lower bounds > 0.
2. **Boundary diagnostic corrected.** The secondary occupancy diagnostic now
   uses `eta_discharge=0.94868`, giving \(16<E<16.439207\).
3. **Runtime dependencies pinned.** The effective runner and imported
   simulation/LP dependencies are SHA256-pinned.

Original protocol hash:
`9ac6a3f1ce86cde0c9c6f0c27ac84e325e0b4b9b48eaf64c9d25ee94c6001a92`

Amendment hash:
`99da7f99f601b7ced1a2444faa545d5d5bd4dff2f56198ab0153188ec3e2de61`

Effective protocol hash:
`13c8f0a40e2089cde9005a169d9de7a37b313e33a9f4cc0b0abb01f5b17688bf`

Effective runner: `scripts/v48_prospective_eval_v2.py`

The effective status remains **pending**; all 16 archive URLs returned 404 on
2026-11-16. No data were evaluated. The prospective branch is **not pursued**
in the current research path; the frozen and amended files remain for
provenance only. No shortening or partial-data substitution is made.

---

## 6. Repositioned research narrative

The V46/V47 results do **not** establish a superior learned adaptive
controller. The tuned constant \(R=15.80\) captures:

- **83.2%** of the V46 panel gain;
- **92.3%** of the complement gain;
- **90.1%** of the total 14-event gain over \(R=16\).

The residual SOC-feedback advantage is small, event-concentrated, and not
statistically strong. The correct narrative is:

> We study when price-contingent inventory constraints change the
> representational capabilities of battery-bidding optimizers. We identify the
> narrow SOC region where reserve changes affect feasible bids, characterize
> the effective-constraint equivalence class, and show that local constraint
> sensitivity does not predict the long-term economic value of exercising that
> flexibility.

This unifies the project:

\[
\boxed{
\begin{aligned}
\text{Constraint change}
&\longrightarrow \text{feasible-action change}
\quad\text{(V49 §2)}\\
&\longrightarrow \text{realized action change}
\quad\text{(V49 §4.1)}\\
&\longrightarrow \text{long-term advantage}
\quad\text{(V49 §4.2)}.
\end{aligned}
}
\]

Not every constraint change changes actions; not every action change is
profitable; not every profitable local relaxation has a positive shadow price
that ranks it. That is a stronger and more defensible contribution than
another reserve-parameter search.

---

## 7. Representability (Experiment F): the joint requirement

We ran two inverse tests on the same three action-differing boundary states.

### 7.1 Reduced risk-neutral discharge-only test

The V38-recommended reduced model uses six discharge bands, a risk-neutral
mean objective, and the unconstrained simplex. The V42 normal-cone LP gives:

| Event | t | Slack (AUD) | Representable? |
|---|---:|---:|---|
| `v27_val_2024_02_cluster` | 516 | **17.577** | No |
| `v27_val_2024_11_long` | 2216 | **10.223** | No |
| `v27_val_2025_04_short` | 1073 | **6.558** | No |

In this class, no common concave \(V\) can generate the V46 target bids
without the reserve relaxation. A positive slack is an impossibility
certificate.

### 7.2 Single-state full KKT is a valid certificate after repair

The full model has 6 discharge bands, 4 charge bands, 52 scenarios, scenario
energy feasibility, and the mean-CVaR objective. A single-state normal-cone LP
with a CVaR-subgradient fixed point returns zero slack for all three states.

The earlier V49.3 checkpoint reported a 5 MW forward mismatch. That was a
reconstruction bug: the forward value function appended a flat left line at
the minimum saved value. Because the forward LP takes the minimum over
supporting lines, that line forced the reconstructed value to the minimum
everywhere above the first knot.

The repaired reconstruction uses the inverse solution's own supergradients,

\[
V(E)=\min_s\{V(E_s)+g_s(E-E_s)\},
\]

with no flat left extension. The forward LP then reproduces the target bid and
objective:

| State | Slack (AUD) | Max q difference | Objective regret |
|---|---:|---:|---:|
| cluster t=516 | 0.000 | **3.6×10⁻¹⁴ MW** | **2.6×10⁻⁸ AUD** |
| 2024-11 t=2216 | 0.000 | **3.5×10⁻⁹ MW** | **2.8×10⁻⁸ AUD** |
| 2025-04 t=1073 | 0.000 | **3.8×10⁻⁹ MW** | **9.0×10⁻⁹ AUD** |

The single-state full model is representable for the tested fixed CVaR
weights. Optimality is judged by objective regret as well as bid equality,
since an LP can have multiple optimal bids.

### 7.3 Controlled joint three-state full test

V49.2 compared a three-state reduced problem against a single-state full
problem. V49.3 fixes the design: the same three energies per event, one common
concave \(V\), the full 10-band CVaR/charging model, and a damped fixed-point
search for the CVaR weights.

A run is counted as a certificate only if the weights actually used in the
inverse LP belong to the CVaR subdifferential at the resulting payoff. This is
weaker than requiring equality with one deterministic subgradient selection:
when worst scenarios are tied, several weight vectors are valid.

No tested configuration is representable. **13/18** converge to valid
fixed-weight certificates and **5/18** remain unconverged:

| Cap | Feb 24 | Nov 24 | Apr 25 |
|---|---:|---:|---:|
| 150 | 7.170 C | 3.653 C | 2.351 C |
| 500 | 4.804 C | 2.422 C | 1.458 U |
| 1,000 | 4.002 C | 2.422 C | 1.473 U |
| 5,000 | 4.002 C | 2.423 U | 1.473 C |
| 10,000 | 4.002 C | 2.448 U | 1.473 C |
| Unbounded | **4.002 C** | **2.422 C** | **1.473 U** |

`C` = converged certificate, `U` = unconverged. The gap persists under the
hand-value slope range (cap 150) and under much larger caps. It is not an
artifact of extremely large supergradients.

**Subgradient robustness.** We repeated the joint test from seven CVaR
initializations — hand (110/40), zero, constant 100, and linear slopes
50/100/150/500 — at caps 150, 500 and unbounded. **49/63 are converged
nonrepresentability certificates**, **14/63 are unconverged**, and **0 are
representable**. All 63 report positive tested slack. This is robustness
evidence across the tested weights, not an exhaustive enumeration of every
CVaR extreme point.

### 7.4 The joint requirement is the result

The controlled comparison isolates the cause:

- reduced **three-state** discharge-only: nonrepresentable;
- full **single-state** CVaR/charging: representable, forward-verified;
- full **three-state** CVaR/charging: no representable case, 13/18 converged
  certificates and 5/18 unconverged.

The difference is not charging or CVaR by itself. It is the requirement that
**one common concave \(V\) rationalize an entire inventory-dependent family of
bids**.

> A bid can look rationalizable in isolation while the inventory-dependent
> policy may fail to be representable by one common continuation value.

Individual bids may satisfy a KKT residual; the family may not. This is
exactly the separation phenomenon from V33/V42, now in the full model. The
joint evidence is strong across the tested CVaR initializations and slope
caps, but it is not a universal full-model impossibility theorem: the
unconverged runs and the unexhausted CVaR subgradient space are disclosed.

### 7.5 Implementability is still not economic value

The economic advantages of the three states remain different:

| State | Joint full result | Realized advantage (V49 §4) |
|---|---|---:|
| cluster t=516 | No representable case; all six caps converged | **+833.91 AUD** |
| 2024-11 t=2216 | No representable case; 4/6 caps converged | **−55.32 AUD** |
| 2025-04 t=1073 | No representable case; 3/6 caps converged | **+212.42 AUD** |

The single-state certificates show that each bid is implementable in
isolation. The joint failure, where certified, says the family is not
implementable by one common \(V\). Neither statement says that exercising the
action is profitable: the realized signs still differ.

Artifacts: `reports/v49/v49_representability.json` (reduced),
`reports/v49/v49_representability_full.json` (single-state KKT and repaired
forward check), `reports/v49/v49_representability_joint.json` (controlled joint
test), and `reports/v49/v49_representability_joint_robust.json` (multi-init
robustness).

### 7.6 Interactive communication

The final one-page website is the primary public explanation of the research.
It combines an exact boundary lab, a three-policy replay of saved V27 traces,
and the two February counterfactual forks. `scripts/export_v49_website.py`
writes `website/v49_data.json`; the browser only selects precomputed arrays.
The earlier V21–V25 experiments move to `website/archive.html`. The editorial
report and deck use the same ink/teal/rust visual language.

The replay exports three events × three policies × 2,016 five-minute intervals,
plus 288-interval reference/intervention branches for `t=443` and `t=516`.
`tests/test_v49_website.py` checks the event accounting, counterfactual offsets,
interactive controls, and style constraints.

---

## 8. Decision-point gate: a diagnostic, not a controller

The natural decision-point criterion is

\[
G(s)=1
\iff
\Delta q_{\text{cleared}}(s)\ne0
\;\land\;
\mathrm{LCB}_{95}\!\left[A^{\pi_0}(s,a_{\text{release}})\right]>0
\;\land\;
\text{reserve shadow}>0.
\]

The 28-state audit shows why this is not yet a trained controller:

- The shadow is positive at all 28 states, so it does not discriminate.
- The mean realized advantage is +61.91 AUD, but its normal 95% lower bound is
  **−12.74 AUD** (t lower bound −31.20). A conservative gate on the pooled
  sample would not certify a positive mean.
- Each state has one counterfactual observation, not a distribution; a
  per-state LCB is not identified.
- Event-level means are positive in 13/14 events, but the within-event
  variation is large and contains both signs.

The 28-state audit is therefore a **diagnostic**: it identifies where the
action changes and shows that the local shadow does not rank value. It is not a
trained policy. A real decision-point method needs repeated/within-state
samples, a calibrated advantage model, and a pre-registered gate. That remains
future work; the current result is the negative feasibility check.

---

## 9. Next stage

The empirical policy search is closed for the course project. The remaining
work should be one of:

1. **V48 prospective branch: not pursued.** The frozen and amended files
   remain for provenance only. No new retrospective sweeps.
2. **Representability (Experiment F).** The controlled joint three-state full
   CVaR/charging test has **no representable case in 18 configurations**:
   **13/18 are converged fixed-weight certificates** and **5/18 are
   unconverged** (slacks 4.00, 2.42, 1.47 at the converged unbounded runs).
   The robust audit gives **49/63 converged certificates**, **14/63
   unconverged**, and **0 representable** across seven CVaR initializations and
   three slope caps. The single-state full model is a valid certificate after
   repairing the supporting-hyperplane reconstruction; the earlier 5 MW
   forward mismatch was a reconstruction bug, not a property of the
   certificate. The V49.2 “model-class reversal” remains withdrawn. The joint
   result is a family-level representability failure where certified, not a
   universal theorem over every CVaR subgradient. Enumerating every CVaR
   extreme point remains open.
3. **Decision-point policy improvement.** A future method that uses the
   intersection of (i) a cleared-action difference, (ii) a positive
   counterfactual advantage estimate, and (iii) a conservative lower bound.
   The 28-state audit is a diagnostic, not a trained controller; the pooled
   lower bound is negative and each state has only one counterfactual
   observation. A real method needs repeated/within-state samples, calibrated
   uncertainty, and pre-registration.

No new reserve sweep is justified. The V48 prospective branch remains not
pursued; its files are provenance only.

---

## 10. Reproduction

```bash
cd /home/anovate/Master/Fall2026/reinforcement_learning/Final_Project_Reinforcment_Learning
export PYTHONPATH=src:scripts:.

# corrected boundary and matched-state audit
python scripts/v47_boundary.py --workers 8
python scripts/v47_matched_state.py --workers 8

# effective-constraint equivalence
python scripts/v49_equivalence.py

# delayed-spike interval decomposition
python scripts/v49_spike_decompose.py

# counterfactual advantage (scan all boundary states, select clearing states)
python scripts/v49_advantage.py --workers 8 --scan

# inverse representability of the actual V46 boundary bids
python scripts/v49_representability.py          # reduced risk-neutral 6-band
python scripts/v49_representability_full.py     # single-state full + repaired forward check
python scripts/v49_representability_joint.py    # controlled joint three-state
python scripts/v49_representability_joint_robust.py  # multi-init robustness

# V48 pre-data amendment and effective pending status
python scripts/v48_amend_01.py
python scripts/v48_prospective_eval_v2.py --status
```

Artifacts:

- `reports/v49/v49_equivalence.json`, `v49_allowance_table.csv`,
  `v49_allowance_grid.csv`.
- `reports/v49/v49_spike_decomposition.json`, `v49_spike_decomposition.csv`.
- `reports/v49/v49_advantage.json`, `v49_advantage.csv`,
  `v49_action_states.csv`.
- `reports/v49/v49_representability.json`, `v49_representability.csv`.
- `reports/v49/v49_representability_full.json`,
  `v49_representability_full.csv`.
- `reports/v49/v49_representability_joint.json`,
  `v49_representability_joint.csv`.
- `reports/v49/v49_representability_joint_robust.json`,
  `v49_representability_joint_robust.csv`.
- `reports/v48/v48_amendment_01.json`,
  `reports/v48/v48_prospective_status_v2.json`.

---

## 11. Literature note

The relevant prior work cited in the V38 note is verified:

- Ren, Mohajerin Esfahani & Georghiou (2025), *Inverse Optimization via
  Learning Feasible Regions*, ICML 2025, PMLR 267:51471–51488.
- Sharma, Benac, Parbhoo & Doshi-Velez (2025), *Decision-Point Guided Safe
  Policy Improvement*, AISTATS 2025, PMLR 258:2935–2943.

The effective-constraint equivalence is a battery-specific specialization of
feasible-region inverse optimization, not a claim that inverse constraints or
observational identifiability are new. The decision-point result is used as
motivation for restricting the intervention to cleared-action states, not as a
novelty claim over DPRL.

---

*V49 corrects the physics, proves the equivalence, decomposes the tail, and
shows that local reserve sensitivity does not rank long-term value. The
economic story is now a frontier, not a dominance claim.*
