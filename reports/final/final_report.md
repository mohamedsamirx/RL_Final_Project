<table class="cover"><tr><td>
<p class="cover-kicker">IFT6162 · Reinforcement Learning &amp; Optimal Control · Mila / Université de Montréal</p>
<h1>Learning to Co-Optimize<br><em>Solar, Storage &amp; Reserves</em></h1>
<p class="cover-sub">Value-function approximation, receding-horizon MPC, and mechanistic reserve-boundary diagnostics on real Australian NEM Energy &amp; 4-FCAS markets.</p>
<table class="cover-metrics">
<tr>
<td><strong>57.2% Oracle</strong><br><span>Learned-MPC + V<sub>φ</sub> wins 7/7 unseen NSW1 weeks (+80,018 AUD/wk; 0 / 29,664 violations).</span></td>
<td><strong>+8,337 AUD</strong><br><span>Weekly gain of Residual Concave Neural-ADP over Stationary Diurnal SDP on NSW1 (6/7 wins).</span></td>
<td><strong>−0.098 · 90.1%</strong><br><span>V49 diagnostic proof: local shadows fail long-run ranking &amp; tuned R=15.80 captures 90.1% of heuristic rule.</span></td>
</tr>
</table>
<p class="cover-note">Strict pre-Feb 2025 training · 15 unseen NSW1 &amp; SA1 weeks (29,664 intervals) · V50 + V49.3.2 release</p>
<p class="cover-authors">Mohamed Samir · November 2026 · Public code: github.com/mohamedsamirx/RL_Final_Project</p>
</td></tr></table>

<div class="pagebreak" style="height:1px"></div>

## Abstract

Grid-scale solar-plus-storage plants must bid simultaneously into spot energy and multiple Frequency Control Ancillary Services (FCAS) markets before clearing prices and solar irradiance are known. This report unifies two tightly coupled contributions built on five-minute Australian National Electricity Market (AEMO NEM) data:

1. **Joint Solar, Storage &amp; 4-FCAS Co-Optimization (V50).** We formulate a behind-the-meter **20 MW PV + 20 MWh / 10 MW BESS** plant behind a **15 MW shared grid connection** bidding into spot energy plus four FCAS reserves (`R6`, `L6`, `RReg`, `LReg`) as an explicit discrete-time stochastic optimal control problem $x_{t+1} = f(x_t, u_t, w_t)$. Enforcing inverter trapezium limits, mutually exclusive bid bands, worst-case reserve sustainment, and online solar curtailment recourse guarantees **0 constraint violations across all 29,664 unseen intervals**. Trained strictly on pre-February 2025 NSW1 data (44,064 intervals), a **Residual Concave Neural-ADP** critic $V_\phi(x_t, E)$ improves over **Stationary Diurnal SDP** on **12/15 unseen weeks** (`+8,337 AUD/wk` in NSW1, 95% CI `[+1,032, +17,621]`), while pairing a **learned 12-step HistGradientBoosting dynamics forecaster with $V_\phi$ inside receding-horizon MPC (`Learned-MPC + V_phi`)** achieves **`+80,018 AUD/wk` (`57.2%` of hindsight oracle)** across **7 strictly unseen NSW1 weeks** — winning **7/7 weeks** over Rolling-Horizon MILP MPC (`+16,149 AUD/wk`), Stationary SDP (`+25,321 AUD/wk`), and Myopic control (`7.4×`). We also isolate co-location synergy (`+7,979 AUD/wk` super-additive PV+storage gain) and transparently report the zero-shot cross-region boundary on South Australia (SA1 2026), where region-agnostic Rolling MPC (`+27,289`) outperforms NSW1-trained models zero-shot.

2. **Mechanistic Reserve-Boundary &amp; Inverse-Optimization Diagnostics (V49.3.2).** Why do learned value functions outperform ad-hoc local reserve constraints? Our exact V49 audit decomposes constraint relevance, cleared-action relevance, policy representability, and long-horizon value on a single 20 MWh / 5 MW battery:

- **The corrected boundary layer is exact.** With the simulator's actual discharge efficiency (`δ = 0.4392067575 MWh`), the adaptive reserve rule `R(E) = clip(16 − 4 max(0, E − 16), 0, 20)` differs from scalar `R = 16` only on `16 < E < 16.439207` (**2.20%** of capacity). Across 19,488 matched states, **1,294** produce bid differences and **100** change cleared dispatch.
- **Most of the heuristic rule's gain is a lower reserve level (+147.218 AUD/event vs R=16), not feedback:** a tuned constant `R = 15.80` captures **90.1%** of the total 14-event gain (`+14.55 AUD/event` residual, 5/14 wins, CI includes zero).
- **Local reserve sensitivity does not rank long-term value:** in 28 boundary counterfactuals, local shadow prices are positive everywhere while realized full-event advantage ranges from **−584.50** to **+833.91 AUD** (Spearman correlation **−0.098**).
- **Inverse-optimization representability (`49/63` converged certificates):** Single-state full 10-band CVaR/charging certificates forward-verify with **<3×10⁻⁸ AUD** objective regret; in the controlled three-state test, **13/18** main (**49/63** robust) configurations yield converged fixed-weight nonrepresentability certificates (**5/18** and **14/63** unconverged). The reduced CVaR minimax value is certified at **24.7065155 AUD** (finite **18.1904761905 AUD**; old **315.09** witness withdrawn).

---

## Part I · Joint Solar, Storage &amp; 4-FCAS Co-Optimization (V50)

### 0.1 Problem Formulation, Literature Grounding, and Control Physics

Following Professor P.-L. Bacon's project specification and recent electricity-storage bidding literature (Li et al., 2024a `arXiv:2402.19110`; Li et al., 2024b `arXiv:2401.15853`; Zheng et al., 2023; Yinjun-Wang &amp; Udell, 2026 `arXiv:2606.14050`), we model a co-located **20 MW solar PV array** and **20 MWh / 10 MW Li-ion battery** ($\eta_c = \eta_d = 0.95$, $c_{\text{wear}} = 10\text{ AUD/MWh}$) sharing a **15 MW grid connection** and co-optimizing 5-minute energy and 4 FCAS reserve markets (`RAISE6SEC`, `LOWER6SEC`, `RAISEREG`, `LOWERREG`, max 4 MW each).

- **State &amp; Strictly Causal Observations:** $x_t = (E_t, z_t^{\text{causal}})$ where $E_t \in [0, 20]\text{ MWh}$ and $z_t^{\text{causal}} \in \mathbb{R}^{33}$ uses exclusively indices `&lt; t` (no current/future lookahead, verified by a bit-identical future-mutation unit test) plus deterministic calendar harmonics.
- **Control &amp; Online Solar Recourse:** Disjoint energy bid bands (`max p_chg = 55 &lt; min p_dis = 75`) guarantee $c_t \cdot d_t = 0$. When $\pi_t^{\text{E}} \le 0$, online solar recourse curtails PV to 0; when $\pi_t^{\text{E}} &gt; 0$ and PV exceeds $P_{\text{conn}} = 15\text{ MW}$, battery charging $c_t$ absorbs otherwise-clipped PV at zero marginal grid cost.
- **Why Solving Each Step Independently Fails:** Myopic control ($H=1, V=0$) liquidates stored energy whenever spot price exceeds variable wear and misses clipped-solar charging before evening scarcity peaks, capturing only **7.4%** of the hindsight oracle (+10,777 AUD/wk vs +80,018 AUD/wk for `Learned-MPC + V_phi` on NSW1).

### 0.2 Controller Ladder, Internal Validation Ablation &amp; Learning Architecture

All causal controllers receive identical 5-minute observations and identical exogenous activation seeds:
1. **Myopic Co-Opt (`H=1, V=0`)** — zero continuation value inside `solve_joint_bdu_fcas_lp`.
2. **Stationary Diurnal SDP (Zheng et al., 2023 baseline)** — periodic Bellman value iteration across 288 time-of-day buckets × 21 SOC knots ($\gamma = 0.9965$) trained strictly on `v26_train_pre_feb_2025` (44,064 steps, Sep 2024–Jan 2025).
3. **Rolling-Horizon MILP MPC (`H=36`, Li et al., 2024 baseline)** — 3-hour MILP with causal persistence-to-diurnal forecast and fixed median terminal mark ($\bar{\pi} = 76.72\text{ AUD/MWh}$).
4. **Residual Concave Neural-ADP (`3 seeds: 42, 43, 44`)** — GPU MLP predicting context-conditioned adjustments around $V^{\text{SDP}}(\tau_t, E)$ trained with Huber loss on exact hindsight backward-DP marginal slopes and PAVA-projected onto non-increasing concave slopes embedded as exact hypograph LP cuts.
5. **Learned-MPC + $V_\phi$ (`3 seeds: 42, 43, 44`)** — causal multi-horizon HistGradientBoosting forecasters (`H=12` steps for spot energy, PV, and 4 FCAS prices) paired with the Residual Concave Neural-ADP terminal critic $V_\phi(x_{t+H}, E_H)$ inside HiGHS MILP.
6. **Perfect-Foresight Joint MILP Oracle** — full-episode hindsight upper bound.

*Internal Validation Discipline (pre-Feb 2025 split, 6,610 steps):* An internal validation ablation BEFORE unlocking the 15 test weeks caught that ad-hoc spike-tail anchor inflation hurt (`149,490` vs `152,359 AUD` for SDP) and log1p-FCAS Jensen downward bias reduced FCAS capture (`152,329` vs `154,963 AUD`). Removing those distortions isolated pure value-function gain (`Residual Neural-ADP = 154,963 AUD` vs `SDP = 152,359` vs `Myopic = 95,276`, and `Learned-MPC + V_phi = 153,518 AUD`).

### 0.3 Unseen 15-Week Evaluation (7 NSW1 + 8 SA1 Cross-Region, 29,664 Intervals)

| Controller | All 15 Wks Inc (AUD/wk) | % Oracle | NSW1 7 Wks Inc (AUD/wk) | % Oracle NSW1 | SA1 8 Wks Inc (AUD/wk) | 4-FCAS (AUD/wk) | Clipped PV (MWh/wk) | Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Passive Solar | +0 | 0.0% | +0 | 0.0% | +0 | 0 | 0.0 | **0** |
| Neg-Price Curtail Only | +4,850 | 3.3% | +2,687 | 1.9% | +6,742 | 0 | 0.0 | **0** |
| Myopic Co-Opt (`H=1`) | +10,777 | 7.4% | +10,748 | 7.7% | +10,803 | 90 | 0.0 | **0** |
| Stationary Diurnal SDP | +36,239 | 25.0% | +54,696 | 39.1% | +20,088 | 204 | 9.0 | **0** |
| Neural-ADP (3 seeds) | +39,226 | 27.0% | +63,034 | 45.1% | +18,394 | 229 | 8.1 | **0** |
| Rolling MILP MPC (`H=36`) | +44,359 | 30.6% | +63,869 | 45.7% | **+27,289** | **3,760** | 28.7 | **0** |
| **Learned-MPC + V<sub>φ</sub> (3 seeds)** | **+49,398** | **34.0%** | **+80,018** | **57.2%** | +22,606 | 3,725 | **35.0** | **0** |
| Hindsight MILP Oracle | +145,156 | 100.0% | +139,900 | 100.0% | +149,755 | 5,219 | 39.4 | **0** |

![Controller ladder across unseen NSW1, SA1, and all 15 weeks](figures/v50_controller_ladder.png)

*Controller ladder across unseen chronological NSW1 and cross-region SA1 evaluation sets (incremental storage + FCAS + curtailment value above passive solar).*

- **In-Region Chronological NSW1 Dominance (`7/7` sweeps, 3-seed std `35.6 AUD/wk`):** `Learned-MPC + V_phi` defeats EVERY causal controller on all **7/7** unseen NSW1 weeks: `+69,270 AUD/wk` vs Myopic (CI `[+32,682, +110,167]`), `+25,321 AUD/wk` vs Stationary SDP (CI `[+7,167, +47,126]`), `+16,149 AUD/wk` vs Rolling MILP MPC (CI `[+2,548, +33,350]`), and `+16,984 AUD/wk` vs Neural-ADP. Pure value-function learning (`Neural-ADP`) also beats Stationary SDP in **6/7** NSW1 weeks (`+8,337 AUD/wk`, CI `[+1,032, +17,621]`) and **12/15** weeks overall (`+2,987 AUD/wk`).
- **Value Stacking & Co-Location Synergy:** Across 15 weeks, Neural-ADP Joint (`76,221` total = `36,995` passive PV + `39,226` incremental) beats Standalone Battery (`31,247`) + Passive PV (`36,995`) by **`+7,979 AUD/wk` (+11.7%)** super-additive synergy; in NSW1, `Learned-MPC + V_phi` recovers **54.3 MWh/wk** of clipped solar and earns **+5,626 AUD/wk** from 4-FCAS.
- **Zero-Shot Cross-Region Transfer Boundary (SA1 2026):** Without any SA1 training data, SA1's extreme 26.2% negative-price frequency and 20k spike structure favour region-agnostic `Rolling MILP MPC` (`+27,289`) over NSW1-fitted `Learned-MPC + V_phi` (`+22,606`), demonstrating clearly where regional fine-tuning is needed next.

![Value stacking and co-location ablation across 15 unseen weeks](figures/v50_value_stacking.png)

*Value stacking decomposition over passive solar across controllers and ablations.*

![Dispatch trajectory for Learned-MPC + V_phi on unseen June 2025 NSW1](figures/v50_trajectory_dispatch.png)

*Closed-loop dispatch of `Learned-MPC + V_phi` during an unseen high-volatility June 2025 NSW1 day (+74,335 AUD week): midday solar charging + PV curtailment + Raise/Lower FCAS stacking followed by full 10 MW discharge into the 17,026 AUD/MWh scarcity peak, with zero violations.*

### 0.4 Unit, Physics & Limiting-Case Verification (`tests/test_joint_coopt.py`)

All 7 analytical and unit verification suites pass (`531` total suite passing): exact 1e-12 energy balance, strict mutual exclusivity across all prices, extremal-activation 100% sustainment feasibility, flat-price zero-arbitrage limit ($\le 10^{-6}$ AUD), zero-FCAS-price zero-enablement limit, 1-step DP=MILP agreement ($\le 10^{-3}$ AUD), oracle upper bound, and bit-identical future-mutation anti-leakage check.

---

## Part II · Mechanistic Reserve-Boundary & Inverse Diagnostics (V49.3.2)

Grid-scale batteries bid price-contingent charge and discharge curves into wholesale electricity markets. A battery that withholds energy from low-price intervals can preserve it for scarcity; a battery that releases too early may miss a later spike. The operator's problem is therefore an inventory-control problem with an explicit price-contingent feasible set.

The project's scenario LP chooses six discharge bands and four charge bands under a finite set of trailing price scenarios, a mean-CVaR objective, power limits, scenario energy feasibility, and a reserve row that protects inventory below a price threshold. The reserve row is the object of study.

Three questions motivate the work.

1. **Constraint relevance.** Does changing the reserve curve `R(E)` actually change the optimizer's feasible actions?
2. **Decision representability.** Can the resulting bids be generated by one common concave continuation value without the reserve relaxation?
3. **Economic value.** Does the induced action difference improve realized long-term revenue, and at what tail risk?

These questions are distinct. A constraint change may be redundant; a feasible change may not clear; a cleared action may lose money later; and an action may be implementable in one model class but not in another.

### Contributions

- An exact effective-constraint characterization and boundary-layer theorem for the reserve row.
- A corrected physical boundary using the actual battery efficiency.
- A fine-grained constant-reserve challenge that repositions the economic claim.
- A matched-state audit of where bids actually change.
- A counterfactual long-term-advantage audit comparing local shadow prices with realized value.
- A controlled joint three-state full CVaR/charging inverse test with a convergence-aware CVaR-subgradient criterion, supporting-hyperplane forward verification, and slope-bound robustness.
- A corrected continuous CVaR certificate for the reduced model.

---

## 2. Model and experimental design

### 2.1 Battery and market model

| Component | Setting |
|---|---|
| Battery | 20 MWh, 5 MW, 10 MWh initial |
| Charge/discharge efficiency | 0.94868 |
| Degradation | 10 AUD/MWh |
| Connection | 5 MW |
| Market | NSW1, 5-minute dispatch |
| Scenarios | 48 trailing + 4 tail anchors |
| Objective | mean profit − β · CVaR, β = 0.05 |
| CVaR level | α = 0.20 |
| Discharge bands | 85, 150, 350, 1,500, 5,000, 15,000 AUD/MWh |
| Charge bands | −450, −25, 15, 45 AUD/MWh |
| Reserve threshold | 5,000 AUD/MWh |

The reserve row is

`(Δt / η_d) Σ_{b: p_b < 5000} q_b ≤ max(0, E − R(E))`.

The battery cannot discharge more than `δ = P_max Δt / η_d = 0.4392067575 MWh` through protected bands in one interval.

### 2.2 Data and evaluation

The evaluation uses the V27 validation panel:

- **Selection panel (5 events):** May 2024 long high-opportunity, June 2024 calm, September 2024 single 15k, November 2024 long, June 2025 long high-opportunity.
- **Complement (9 events):** January 2024 long moderate, February 2024 cluster, August 2024 high-opportunity, December 2024 short, February 2025 short, March 2025 cluster, April 2025 short, May 2025 long, October 2025 single 20k.

The panel is **reused**. The complement is out-of-sample with respect to parameter selection only; it is not a fresh data holdout. No FWER claim is made. December 2026 is excluded.

The primary economic statistic is the paired event gain over the scalar `R = 16`, with a day-level event-cluster bootstrap. The primary tail statistic is day-level CVaR95.

### 2.3 Policies

| Name | Reserve |
|---|---|
| Scalar | `R = 16` |
| V46 rule | `R(E) = clip(16 − 4 max(0, E − 16), 0, 20)` |
| Tuned constant | `R = 15.80` |

The constant 15.80 is selected on the five-event panel by the predeclared criterion: positive mean gain with no event-level loss.

---

## 3. Economic result and the tuned-constant challenge

### 3.1 The V46 result against `R = 16`

| Statistic | Value |
|---|---:|
| Mean event gain | **+147.218 AUD/event** |
| Event minimum | +9.994 |
| Event wins | **14/14** (13/13 informative) |
| Day mean gain | **+21.031 AUD/day** |
| Event-cluster 95% CI | **[+12.924, +30.567] AUD/day** |
| Day CVaR95 | −11.323 AUD/day |
| Total gain / revenue | +2,061.046 AUD / 0.2376% |
| Operating gain | +160.476/event (14/14) |
| Terminal adjustment | −13.258/event |

The gain is operating revenue, not a terminal mark. Spike revenue is exactly unchanged in the 14 historical events because the 5,000 AUD/MWh threshold already frees the reserve at spike prices. The worst first-spike SOC deficit is 0.232 MWh.

### 3.2 The fine constant challenge

The original V46 constant sweep used reserves spaced 2 MWh apart. A fine grid from 15.00 to 17.00 MWh was run on the five selection events. The best constant is **`R = 15.80`**, not 16.00.

| Policy | Panel mean | Panel min | Complement mean | Complement min |
|---|---:|---:|---:|---:|
| V46 rule | **+101.135** | +18.556 | **+172.819** | +9.994 |
| Constant 15.80 | +84.159 | +14.302 | +159.614 | +30.535 |
| Constant 15.90 | +55.578 | +8.658 | +69.969 | +15.267 |
| Constant 15.95 | +27.792 | +4.329 | +33.416 | +7.634 |
| Constant 16.00 | 0 | 0 | 0 | 0 |
| Constant 16.05 | −22.119 | −39.352 | −31.332 | −92.066 |
| Constant 15.75 | +7.678 | −404.135 | +206.766 | +38.168 |

The constant captures:

- **83.2%** of the V46 panel mean gain;
- **92.3%** of the complement mean gain;
- **90.1%** of the total 14-event gain over `R = 16`.

The residual rule advantage is:

| Comparison | Mean | Wins |
|---|---:|---:|
| Rule − const, panel | **+17.0** | 2/5 |
| Rule − const, complement | **+13.2** | 3/9 |
| Rule − const, all events | +14.6 | 5/14 |
| Rule − const, day mean | +2.1 | CI [−3.3, 8.0] |

The complement and all-event minimum is −128.2 AUD; the panel minimum is −14.3 AUD.

The rule's absolute panel day CVaR95 is better than the constant's (**−11.203 vs −61.178**); the complement tails are similar (**−9.350 vs −9.101**). The honest interpretation is a **mean-versus-tail tradeoff**, not uniform dominance.

![Economic result](figures/fig1_economic.png)

*Figure 1. The V46 rule and the tuned constant against the scalar baseline. Most of the V46 gain is the lower reserve level.*

![Constant challenge](figures/fig3_constant_challenge.png)

*Figure 2. Fine constant sweep. `R = 15.80` is the best panel constant; the rule still wins on mean but only by +16.98 AUD/event.*

**Claim correction.** The 14/14 result against `R = 16` stands, but it is not evidence that state feedback beats a properly tuned constant. The correct baseline is `R = 15.80`.

---

## 4. What the reserve constraint actually changes

### 4.1 The effective allowance

The only reserve-dependent constraint is the protected-band row. Since the physical power row bounds its left-hand side by `δ`, define

`a_R(E) = min{δ, max(0, E − R(E))}`.

If `a_R1(E) = a_R2(E)` for all `E`, the two reserve rows are identical in effect and the feasible bidding sets coincide.

This is a **sufficient** condition. A different right-hand side can still produce the same feasible set if other constraints bind.

### 4.2 The corrected boundary

Using the actual `η_d = 0.94868`:

| Quantity | Value |
|---|---:|
| Boundary width `δ` | **0.4392067575 MWh** |
| Fraction of capacity | **2.196%** |
| Scalar row redundant at | **16.4392067575** |
| V46 row redundant at | **16.0878413515** |
| Maximum effective difference vs scalar | **0.3513654060** |

The V46 reserve row is already redundant at `E = 16.087841`, not at 20 MWh. The `R(20) = 0` zero crossing is algebra, not the operational mechanism.

### 4.3 Equivalence classes

Verified exactly:

- **V46 ≡ boundary-local slope −4**, where the local policy equals V46 inside `(16, 16.439207)` and `R = 16` outside.
- **V46 ≠ scalar 16**; they differ exactly on `(16, 16.439207)`.
- **V46 and constant 15.80 cross at 16.05** and rejoin at **16.239207**:
  - `15.8 < E < 16.05`: constant is more permissive;
  - `16.05 < E < 16.239207`: V46 is more permissive;
  - `E ≥ 16.239207`: both are unrestricted.

![Effective allowance](figures/fig2_allowance.png)

*Figure 3. Effective protected allowance. The shaded region is the only SOC interval where the scalar and V46 reserve rows differ.*

### 4.4 Matched-state audit

At the same battery energy and market history, the scalar and V46 bid LPs were solved on 19,488 states.

| SOC band | States | Bid differences |
|---|---:|---:|
| `E ≤ 16` | 16,834 | **0** |
| `16 < E < 16.439207` | 1,294 | **1,294** |
| `E ≥ 16.439207` | 1,360 | **0** |

All 1,294 boundary states have a positive protected-discharge difference: mean **+1.543 MW**, maximum **+3.999 MW**. Total discharge and charge are identical to machine precision; the rule reallocates the same total into protected low-price bands. The reserve shadow price is lower under the rule (mean −43.19 AUD/MWh).

The boundary-local policy reproduces V46 exactly on all 14 events: maximum revenue difference **0.0**, spike difference **0.0**, cycle difference **0.0**.

### 4.5 Slope sensitivity and the cliff

The exact slope inside the layer matters:

| Local policy | Mean difference vs V46 | Max absolute difference |
|---|---:|---:|
| Slope −4 | **0.000000** | **0.000000** |
| Slope −3 | −27.154 | 79.890 |
| Slope −5 | −10.448 (11/14 wins) | **424.659** (cliff) |
| Slope −10 | −90.481 | 1,929.665 |
| Full release | −82.328 | 1,878.829 |

Slope −5 improves 11 of 14 events but loses **424.66 AUD** on `v27_val_2025_06_long_highopp`. The cliff is a **boundary-layer intertemporal sensitivity**, not a consequence of the region above 20 MWh. Slope −4 is a compromise; the full-family empirical cliff begins at −4.5.

---

## 5. Local shadow versus long-term advantage

### 5.1 Method

At selected matched boundary states, we compare two branches:

- **reference:** take the scalar bid at the state, then follow the scalar policy for the rest of the event;
- **intervention:** take the V46 bid at the same state, then follow the same scalar policy.

The realized advantage is

`A = Σr_intervention − Σr_reference + terminal · ΔE_end`.

Future prices are used to **measure** consequences, not to choose actions.

### 5.2 Results

A scan of 1,294 boundary states found **100** states with a nonzero cleared discharge difference. The counterfactual is run on the **28 largest** (top two per event).

| Statistic | Value |
|---|---:|
| Mean / median advantage | **+61.91 / +32.41 AUD** |
| Min / max advantage | **−584.50 / +833.91 AUD** |
| Positive / negative states | **21 / 7** |
| Mean shadow / Spearman | 67.70 AUD/MWh / **−0.098** |
| Pearson(shadow, advantage) | 0.330 |

The shadow price is positive at **all 28** states, yet it does not rank the realized advantage. The clearest pair is inside `v27_val_2024_02_cluster`:

- **t = 443:** price 300 AUD/MWh, cleared Δ 3.306 MW, shadow 72.09, advantage **−584.50 AUD**.
- **t = 516:** price 3,027 AUD/MWh, cleared Δ 3.806 MW, shadow 172.63, advantage **+833.91 AUD**.

Both have positive shadow; one loses 584 AUD, the other gains 834 AUD. The local estimate (shadow × released MWh) is an order of magnitude too small and cannot distinguish the sign.

![Advantage](figures/fig4_advantage.png)

*Figure 4. Realized one-step advantage versus the reserve shadow price. The shadow is positive everywhere; the advantage is not.*

### 5.3 Decision-point gate

The natural gate is

`G(s) = 1` iff the cleared action differs, the 95% lower confidence bound on the long-term advantage is positive, and the shadow is positive.

The 28-state audit shows why this is not yet a controller:

- shadow is positive at all 28 states, so it does not discriminate;
- mean advantage is +61.91, but the normal 95% lower bound is **−12.74 AUD** (t lower bound −31.20);
- each state has one counterfactual observation, so a per-state lower bound is not identified.

A real method needs repeated or within-state counterfactuals, a hierarchical advantage model, a calibration/validation split, and a pre-registered gate. The 28-state audit is a **diagnostic**, not a trained policy.

---

## 6. Representability: can one common value function rationalize the policy?

### 6.1 The question

Given the actual V46 bids at three inventory levels, does there exist one common nondecreasing concave continuation value `V` that makes all three bids optimal in the **unconstrained** model?

### 6.2 Reduced test

The reduced model is six-band, discharge-only, risk-neutral, with three states per event.

| State | Slack (AUD) | Representable? |
|---|---:|---|
| Feb 24 | 17.577 | No |
| Nov 24 | 10.223 | No |
| Apr 25 | 6.558 | No |

The reduced three-state policy is nonrepresentable.

### 6.3 Single-state full KKT is a valid certificate after correct reconstruction

A single-state full 10-band CVaR/charging normal-cone LP returns zero KKT slack for all three states. The earlier audit reported a 5 MW forward mismatch, but that mismatch came from the reconstruction, not from the certificate. The old code appended a flat left line at the minimum saved value, `L(E) = V(15.6657) = −45.43`. Because the forward LP evaluates `V` as the minimum over supporting lines, that line forced `V_forward = V_min` at every higher energy and the forward test evaluated a different function.

The corrected reconstruction uses the inverse solution's own supergradients:

`V(E) = min_s { V(E_s) + g_s (E − E_s) }`.

No flat left extension is added. On this function the forward LP reproduces the target bid and the inverse objective:

| State | KKT slack | Max q difference | Objective regret |
|---|---:|---:|---:|
| Feb 24 | 0.000 | **3.6×10⁻¹⁴ MW** | **2.6×10⁻⁸ AUD** |
| Nov 24 | 0.000 | **3.5×10⁻⁹ MW** | **2.8×10⁻⁸ AUD** |
| Apr 25 | 0.000 | **3.8×10⁻⁹ MW** | **9.0×10⁻⁹ AUD** |

The single-state full model is therefore representable for the tested fixed CVaR weights. The corrected test also checks objective regret, because an LP can have multiple optimal bid vectors.

### 6.4 Controlled joint three-state full test

The controlled test uses the same three energies per event, one common `V`, the full 10-band CVaR/charging model, and a damped fixed-point search for the CVaR weights. A run counts as a certificate only if the weights actually used in the inverse LP belong to the CVaR subdifferential at the resulting payoff. Equality with one particular deterministic weight selection is not required; with tied worst scenarios, several subgradients are valid.

No tested configuration is representable. **13/18** configurations converge to valid fixed-weight certificates; **5/18** remain unconverged:

| Cap | Feb 24 | Nov 24 | Apr 25 |
|---|---:|---:|---:|
| 150 | 7.170 C | 3.653 C | 2.351 C |
| 500 | 4.804 C | 2.422 C | 1.458 U |
| 1,000 | 4.002 C | 2.422 C | 1.473 U |
| 5,000 | 4.002 C | 2.423 U | 1.473 C |
| 10,000 | 4.002 C | 2.448 U | 1.473 C |
| Unbounded | **4.002 C** | **2.422 C** | **1.473 U** |

`C` = converged fixed-weight certificate; `U` = unconverged, positive tested slack but not counted as a certificate. The largest inferred slopes are 816.7, 384.1 and 379.4 AUD/MWh respectively.

The membership test follows the CVaR subdifferential characterization of Rockafellar and Uryasev (2000) and the inverse-optimization requirement that a certificate satisfy the forward KKT system, not only a stored residual (Chan, Mahmood and Zhu, 2025).

**Robustness:** repeating from seven CVaR initializations (hand, zero, constant 100, linear 50/100/150/500) and three caps gives **49/63 converged certificates**, **14/63 unconverged**, and **0 representable**. Every one of the 63 runs reports positive tested slack. The full CVaR subgradient space is not exhausted, so this is strong numerical evidence and a set of fixed-weight impossibility certificates, not a universal theorem over all risk weights.

![Representability](figures/fig5_representability.png)

*Figure 5. Reduced and joint full inverse slacks. Filled markers are converged certificates; open markers are unconverged fixed-weight runs.*

### 6.5 Interpretation

The controlled comparison isolates the cause:

- reduced **three-state** discharge-only: nonrepresentable;
- full **single-state** CVaR/charging: representable, forward-verified;
- full **three-state** CVaR/charging: no representable case in the tested configurations, with 13/18 converged certificates and 5/18 unconverged.

The difference is not charging or CVaR by itself. It is the requirement that **one common `V` rationalize an entire inventory-dependent family of bids**.

> A bid can look rationalizable in isolation while the inventory-dependent policy may fail to be representable by one common continuation value.

This is the V33/V42 separation phenomenon in the full model. The joint evidence is strong across the tested CVaR initializations and slope caps, but the unconverged runs are disclosed and the claim is not a universal full-model impossibility theorem.

### 6.6 Implementability is not economic value

| State | Joint full result | Realized advantage |
|---|---|---:|
| cluster t=516 | No representable case; all six caps converged | **+833.91 AUD** |
| 2024-11 t=2216 | No representable case; 4/6 caps converged | **−55.32 AUD** |
| 2025-04 t=1073 | No representable case; 3/6 caps converged | **+212.42 AUD** |

The single-state certificates show that each bid is implementable in isolation. The joint failure, where certified, says the family is not implementable by one common `V`. Neither statement says that exercising the action is profitable: the realized advantage signs still differ.

---

## 7. CVaR certificate for the reduced model

The V45 finite-candidate certificate is

`t_finite = 382/21 = 18.1904761905 AUD`

over the 17-candidate reduced model. The continuous extension was resolved in V46:

- finite value: **18.1904761905 AUD** (strict lower bound);
- continuous value: **24.7065155 AUD**, bracket `[24.7065155467, 24.7065155772]`, width `3.05×10⁻⁸ AUD`;
- the earlier claimed witness `q = (0, 0.57, 0, 0, 0, 5)` / 315.09 AUD is **invalid and withdrawn**; the actual worst continuous bid is `q = (0, 0.57, 4.43, 0, 0, 5)` at `E = 4`.

Scope: three scenarios, two energies, six bands, mean-CVaR with β = 0.5 and α = 0.2. It is not a full-market certificate.

---

## 8. Negative results and boundaries of the claims

The project deliberately retains negative results.

| Family | Result |
|---|---|
| Threshold changes (627 / 1500) | +1,567.859 in-sample, **−984.686** on complement, min −23,079.978 |
| Window release 85–5,000 | +103.240 panel, 170.157 complement (below base 172.819) |
| Floors 2/4/8 | identical to base |
| Curvature power p=1 | panel optimum 101.135; complement prefers p=2 (+228.173) but panel collapses (−211.023) |
| Gate-passers out-of-sample | all below base |
| Baseline-anchored hybrids | panel −229 to −328 AUD/event |
| Delayed-spike 24 h | rule − scalar −1,636.33 AUD; inserted spike 0; later historical spike −1,792.61 |
| Decision-point controller | not calibrated; pooled 95% LCB negative |
| Joint representability | no representable case in 18; 13 converged certificates, 5 unconverged; robust 49/63 converged, 14 unconverged |

What is **not** claimed:

- No fresh holdout; the panel is reused; no FWER correction.
- No universal spike-safety theorem; historical spike revenue is unchanged, but a delayed spike can leave the rule empty at a later scarcity interval.
- No adaptive-controller superiority over the tuned constant.
- No full-market continuous CVaR certificate.
- No universal full-model CVaR-subgradient impossibility theorem; 5/18 main and 14/63 robustness runs are unconverged.
- No decision-point controller; the 28-state audit is a diagnostic.
- No claim that representability implies profitability.

---

## 9. Lessons and research narrative

The project began as a search for a better reserve curve. The strongest result is a decomposition of what “better” means:

`constraint change → feasible-action change → realized-action change → long-term value`.

Each arrow can fail.

- A constraint change may be redundant: the reserve row saturates at 16.087841, so the line above it does not change bids.
- A feasible change may not clear: 11 of 14 pilot boundary states had zero realized action difference.
- A cleared change may lose money: the same event contains a +833.91 and a −584.50 intervention.
- A policy family may fail joint representability even when each individual bid satisfies KKT. The full single-state certificates survive the repaired forward check; the three-state family has no representable case, with 13/18 converged certificates and 5/18 unconverged.

The practical lesson is that local LP sensitivity is not a sufficient statistic for intervention. A principled method would combine:

1. a cleared-action difference,
2. a counterfactual advantage estimate with a conservative lower bound,
3. an implementability certificate for the relevant value-function class,
4. a pre-registered evaluation on fresh data.

The current project supplies the first three as diagnostics and the fourth as a negative feasibility check. It does not supply a deployable controller.

---

## 10. Reproducibility

### Key scripts

- `scripts/v47_boundary.py` — corrected boundary, boundary-local equivalence, local slopes.
- `scripts/v47_matched_state.py` — matched-state LP audit.
- `scripts/v47_scalar_challenge.py` — fine constant challenge.
- `scripts/v49_equivalence.py` — effective-constraint equivalence.
- `scripts/v49_spike_decompose.py` — delayed-spike interval decomposition.
- `scripts/v49_advantage.py` — counterfactual advantage scan.
- `scripts/v49_representability.py` — reduced inverse test.
- `scripts/v49_inverse_common.py` — CVaR subdifferential membership, projection, and supporting-hyperplane reconstruction.
- `scripts/v49_representability_full.py` — single-state full KKT + corrected forward check.
- `scripts/v49_representability_joint.py` — controlled joint three-state test.
- `scripts/v49_representability_joint_robust.py` — multi-initialization robustness.
- `scripts/final_assets.py` — figures for this report.

### Verification

- Full test suite: **531 passed** (`524` V49 + `7` V50 unit/physics/limiting-case/causality tests).
- Provenance manifest: verified in `reports/v27/v27_manifest.json` + V50 verification JSON in `website/downloads/v50_coopt_verification.json`.
- Public code & site: `https://github.com/mohamedsamirx/RL_Final_Project` and `https://mohamedsamirx.github.io/rl-final-project-site/`.
- Research releases: **`v50`** (Joint Solar + Battery + 4-FCAS Co-Opt) and **`v49.3.2`** (inverse-certificate & boundary audit).

### Reproduction

```bash
cd <repo-root>
export PYTHONPATH=src:scripts:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

pytest -q
python scripts/run_joint_coopt_study.py --run-full
python scripts/v47_boundary.py --workers 8
python scripts/v47_matched_state.py --workers 8
python scripts/v47_scalar_challenge.py --workers 8
python scripts/v49_equivalence.py
python scripts/v49_spike_decompose.py
python scripts/v49_advantage.py --workers 8 --scan
python scripts/v49_representability.py
python scripts/v49_representability_full.py
python scripts/v49_representability_joint.py
python scripts/v49_representability_joint_robust.py
python scripts/final_assets.py
```

---

## References

1. Li, S., et al. (2024a). *Battery Storage Bidding in Energy and Reserve Markets.* arXiv:2402.19110.
2. Li, S., et al. (2024b). *Co-Optimized Solar-Storage Bidding in Real-Time Electricity Markets.* arXiv:2401.15853.
3. Zheng, N., Qin, X., Wu, D., Marnell, K., &amp; Kirschen, D. S. (2023). *Energy Storage Arbitrage in Real-Time Markets via Analytical Stochastic Dynamic Programming.* IEEE Transactions on Power Systems.
4. Yinjun-Wang, V., &amp; Udell, M. (2026). *Battery Bidding under Price Uncertainty in Wholesale Electricity Markets.* arXiv:2606.14050.
2. Ren, K., Mohajer Esfahani, P., & Georghiou, A. (2025). *Inverse Optimization via Learning Feasible Regions.* ICML 2025, PMLR 267:51471–51488.
3. Sharma, A., Benac, L., Parbhoo, S., & Doshi-Velez, F. (2025). *Decision-Point Guided Safe Policy Improvement.* AISTATS 2025, PMLR 258:2935–2943.
4. Prinster, D., Fannjiang, C., Park, J. W., Cho, K., Liu, A., Saria, S., & Stanton, S. D. (2026). *Conformal Policy Control.* ICML 2026, PMLR 306:99772–99824.
5. Wu, Y., Yi, M., Xu, B., & Anderson, J. (2026). *Online Energy Storage Arbitrage under Imperfect Predictions: A Conformal Risk-Aware Approach.* ACM e-Energy 2026, pp. 408–423.
6. Tapia, T., & Dvorkin, Y. (2026). *Reachability Guarantees for Energy Arbitrage.* arXiv:2601.12081.
7. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of Conditional Value-at-Risk.* Journal of Risk 2(3), 21–42.
8. Chan, T. C. Y., Mahmood, R., & Zhu, I. Y. (2025). *Inverse Optimization: Theory and Applications.* Operations Research 73(2), 1046–1074. arXiv:2109.03920.
9. Li, J. Y.-M. (2021). *Inverse Optimization of Convex Risk Functions.* Management Science 67(11), 7113–7141.
10. Mannor, S., Rubinstein, R. Y., & Gat, Y. (2003). *The Cross Entropy Method for Fast Policy Search.* ICML 2003.
11. Goschin, S., Weinstein, A., & Littman, M. (2013). *The Cross-Entropy Method Optimizes for Quantiles.* ICML 2013, PMLR 28(3):1193–1201.
12. Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization.* Cambridge University Press.

---

*Final report, November 2026. The results are conditional on the reused V27 validation panel; the economic claim is a frontier, not a dominance claim. The joint representability result is a fixed-weight numerical certificate with disclosed unconverged runs, not a universal theorem over every CVaR subgradient, and the decision-point gate remains a diagnostic.*
