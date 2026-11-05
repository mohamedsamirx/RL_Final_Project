# Strategic Research Plan: Joint Energy and 10-FCAS Market Co-Optimization (P2)
**Target Venue:** *IEEE Transactions on Power Systems* / *Nature Energy*  
**Regulatory Framework:** AEMO Integrating Energy Storage Systems (IESS) Rule & NEMDE FCAS Trapezium Architecture  
**Date:** November 5, 2026  
**Document Status:** Approved Architecture Specification (V15 Compliant)  

---

## 1. Executive Vision and Economic Motivation

In modern renewable-dominated wholesale grids—exemplified by the Australian National Electricity Market (NEM)—utility-scale battery energy storage systems (BESS) do not operate in energy spot markets alone. Storage assets derive between **35% and 65% of their total merchant operating profit from Frequency Control Ancillary Services (FCAS)**:
- Rapid contingency response during sudden generator or interconnector trip events,
- Continuous automated frequency regulation governed by Automatic Generation Control (AGC).

Following AEMO's **Integrating Energy Storage Systems (IESS)** market reforms and the **October 2023 introduction of Very Fast FCAS**, Scheduled Bidirectional Units (BDUs) can co-bid across **eleven simultaneous wholesale markets** (1 Energy + 10 FCAS services):
1. **Wholesale Energy:** 10-band price–quantity pairs for consumption (charging) and generation (discharging)
2. **Very Fast Raise (VF-R):** 1-second contingency frequency arrest
3. **Very Fast Lower (VF-L):** 1-second contingency over-frequency arrest
4. **Fast Raise (F-R):** 6-second contingency response
5. **Fast Lower (F-L):** 6-second contingency response
6. **Slow Raise (S-R):** 60-second contingency stabilization
7. **Slow Lower (S-L):** 60-second contingency stabilization
8. **Delayed Raise (D-R):** 5-minute contingency recovery
9. **Delayed Lower (D-L):** 5-minute contingency recovery
10. **Regulation Raise (Reg-R):** Continuous 5-minute AGC secondary frequency control
11. **Regulation Lower (Reg-L):** Continuous 5-minute AGC secondary frequency control

### The Scientific Challenge: The Multi-Market Opportunity Cost Trade-off
Allocating power to FCAS markets locks inverter capacity and state-of-charge away from the wholesale energy market:
- An asset that enables 5 MW into Regulation Raise cannot simultaneously discharge 5 MW into a sudden \$20,300/MWh energy spike without committing a physical market breach and incurring severe causer-pays penalties.
- Conversely, hoarding energy inventory exclusively for hypothetical price spikes forfeits deterministic, high-probability capacity availability payments in regulation and contingency FCAS markets.

This project outlines **`DABNet-Joint`**, a structured **neuro-symbolic control architecture for BESS multi-market bidding** that co-optimizes 10-pair energy curves and 10-market FCAS offers while mathematically enforcing AEMO NEMDE trapezoidal capability constraints and energy sustain requirements.

---

## 2. Mathematical Formulation: The NEMDE Multi-Market Capability Trapezium

In AEMO's National Electricity Market Dispatch Engine (NEMDE), ancillary services and energy dispatch are not combined via a naive additive scalar bound. Instead, dispatch is governed by **service-specific capability trapeziums** and coupled inverter capability envelopes.

### A. Decision Variables per Dispatch Interval $t$
1. **Energy Supply Curves:**
   $$\{(p_{d,b}, q_{d,b})\}_{b=1}^{B_d}, \quad \{(p_{c,b}, q_{c,b})\}_{b=1}^{B_c}$$
2. **Contingency FCAS Capacity Offers (8 Services):**
   $$r_k \ge 0 \quad \forall k \in \mathcal{K}_{\text{cont, raise}} = \{\text{VF-R}, \text{F-R}, \text{S-R}, \text{D-R}\}$$
   $$l_k \ge 0 \quad \forall k \in \mathcal{K}_{\text{cont, lower}} = \{\text{VF-L}, \text{F-L}, \text{S-L}, \text{D-L}\}$$
3. **Regulation FCAS Capacity Offers (2 Services):**
   $$r_{\text{reg}} \ge 0 \quad (\text{Reg-R}), \qquad l_{\text{reg}} \ge 0 \quad (\text{Reg-L})$$

### B. NEMDE Operational Capability Trapeziums
For each registered service $k \in \mathcal{K}$, AEMO defines a dispatch capability trapezium parameterized by:
- $LEL_k$: Low Enablement Limit (MW)
- $LUL_k$: Low Utility Limit (MW)
- $ULL_k$: Upper Utility Limit (MW)
- $UEL_k$: Upper Enablement Limit (MW)
- $MaxE_k$: Maximum Enablement Capability (MW)

The enabled capacity for service $k$ given active energy dispatch $d_t$ is bounded by:
$$0 \le r_k \le \max\left(0, \min\left(MaxE_k, \; \frac{MaxE_k}{LUL_k - LEL_k}(d_t - LEL_k), \; \frac{MaxE_k}{UEL_k - ULL_k}(UEL_k - d_t)\right)\right)$$

### C. Joint Inverter Capability & Headroom Coupling
The physical four-quadrant inverter imposes instantaneous apparent and active power bounds:
1. **Regulation vs. Contingency Separation:**
   Regulation FCAS continuously modulates active power via AGC, requiring dedicated tracking headroom:
   $$d_t + r_{\text{reg}, t} \le P_{\text{inv, max}}, \qquad c_t + l_{\text{reg}, t} \le P_{\text{inv, max}}$$
2. **Contingency Response Timescale Nesting:**
   Contingency services (1s, 6s, 60s, 5m) represent successive temporal phases of the power system frequency arrest trajectory following a single contingency event. Consequently, inverter headroom does not simply add all contingency quantities as independent simultaneous outputs; rather, it enforces the joint envelope:
   $$d_t + r_{\text{reg}, t} + \max_{k \in \mathcal{K}_{\text{cont, raise}}} r_{k, t} \le P_{\text{inv, max}}$$
   $$c_t + l_{\text{reg}, t} + \max_{k \in \mathcal{K}_{\text{cont, lower}}} l_{k, t} \le P_{\text{inv, max}}$$
3. **Bidirectional Orthogonality:**
   $$d_t \cdot c_t = 0, \qquad r_{\text{reg}, t} \cdot l_{\text{reg}, t} = 0 \quad \text{(Simultaneous charge-discharge exclusion)}$$

### D. Dynamic State-of-Charge Continuity & MASS Sustain Requirements
Under AEMO's **Market Ancillary Service Specification (MASS)**, a BESS enabling reserve must maintain sufficient stored energy to sustain delivery for the full required duration $\tau_k$:
- **Very Fast (1s):** $\tau_{\text{VF}} = 6$ seconds of full active discharge
- **Fast (6s):** $\tau_{\text{F}} = 60$ seconds of full active discharge
- **Slow (60s):** $\tau_{\text{S}} = 5$ minutes of proportional response
- **Delayed (5m):** $\tau_{\text{D}} = 10$ minutes of continuous recovery
- **Regulation (5m):** $\tau_{\text{Reg}} = 15$ minutes of continuous AGC energy buffer

The physical state-of-charge sustain constraints enforce:
$$E_t - \frac{\Delta t}{\eta_d} d_t - \sum_{k \in \mathcal{K}_{\text{raise}}} \frac{\tau_k}{\eta_d} r_{k, t} \ge E_{\min}$$
$$E_t + \eta_c \Delta t c_t + \sum_{k \in \mathcal{K}_{\text{lower}}} \eta_c \tau_k l_{k, t} \le E_{\max}$$

---

## 3. Neural Architecture: `DABNet-Joint`

```
                                  [ Exogenous Context Features x_t ]
                                (Solar, Load, Price & 10 FCAS Spreads)
                                                   │
                       ┌───────────────────────────┴───────────────────────────┐
                       ▼                                                       ▼
           [ Continuation Critic ]                                 [ Multi-Service Actor ]
      V_phi(x, E, R_enabled) (Concave in E)                                    │
                       │                                                       │
                       ▼                                                       ▼
         [ Marginal Co-States lambda_E ]                     [ Hierarchical Simplex Head ]
                       │                                                       │
                       │                        ┌──────────────────────────────┴──────────────────────────────┐
                       │                        ▼                                                             ▼
                       │               [ Energy Headroom ]                                          [ FCAS Reserve Headroom ]
                       │             P_energy <= P_inv,max                                         P_reserve <= P_inv,max
                       │                        │                                                             │
                       ▼                        ▼                                                             ▼
         [ 10-Pair Energy Supply Curve ]                                                [ 10-Market FCAS Offers ]
        p_{c,b} <= lambda_E <= p_{d,b}                                                    Regulation & Nested Contingency
```

### Hierarchical Constrained Simplex Parameterization
1. **Top-Level Split:** The network emits an adaptive partition coefficient $\alpha_t \in [0, 1]$ via a sigmoid layer:
   $$P_{\text{energy, max}} = \alpha_t P_{\text{inv, max}}, \qquad P_{\text{reserve, max}} = (1 - \alpha_t) P_{\text{inv, max}}$$
2. **Energy Bidding Branch:** Uses the proven `DABNetV2` Tail-Preserving Simplex module bounded by $P_{\text{energy, max}}$ and anchored at the dynamic continuation value $\lambda_E = \nabla_E V_\phi$.
3. **FCAS Allocation Branch:** Evaluates service logits conditioned on market spreads and projects offers through the NEMDE Trapezium projection layer, guaranteeing strict compliance with $LEL, LUL, ULL, UEL$ and MASS energy sustain limits.

---

## 4. Benchmark Hierarchy & Scientific Comparators

To evaluate `DABNet-Joint`, we establish a controlled multi-tier benchmark:

| Tier | Policy / Comparator | Description |
|---|---|---|
| **Tier 1** | **Energy-Only BDU Baseline** | The verified Milestone V14 `DABNetV2` policy (no FCAS participation). Quantifies the exact opportunity cost of entering ancillary service markets. |
| **Tier 2** | **Sequential Heuristic Co-Optimizer** | Dispatches wholesale energy first based on standard price thresholds; allocates residual inverter capacity to the highest-clearing historical FCAS product. |
| **Tier 3** | **Joint Scenario LP (AEMO Trapezium-Constrained)** | Co-optimizes energy and 10 FCAS services across trailing scenarios using piecewise-linear continuation cuts and NEMDE trapezium constraints. |
| **Tier 4** | **`DABNet-Joint` (End-to-End Structured Policy)** | Structured neuro-symbolic policy parameterized by hierarchical simplex projections and concave continuation value grounding. |

---

## 5. Execution Roadmap

```mermaid
flowchart TD
    M1["Milestone 1: Market Data Ingestion (Weeks 1-2)<br/>Ingest AEMO EMMS 10-FCAS tables (QLD1 & SA1)<br/>Build multi-market clearing simulator"] --> M2["Milestone 2: NEMDE Trapezium Layer (Weeks 3-4)<br/>Implement Hierarchical Simplex and sustain bounds<br/>Verify zero physical infeasibilities in unit tests"]
    M2 --> M3["Milestone 3: Value Grounding & Training (Weeks 5-6)<br/>Train Joint Concave Critic on Energy+FCAS Bellman returns<br/>Execute curriculum post-training across high-spread regimes"]
    M3 --> M4["Milestone 4: 6-Regime Multi-Seed Benchmark (Weeks 7-8)<br/>Run 42-day multi-regime evaluation across seeds 42, 123, 999<br/>Measure joint revenue, FCAS availability, and capital efficiency"]
    M4 --> M5["Milestone 5: Journal Paper Manuscript (Weeks 9-10)<br/>Draft manuscript targeting IEEE Transactions on Power Systems<br/>Generate publication figures and open-source benchmarks"]
```

### Detailed Schedule:
1. **Weeks 1–2: Data Pipeline & Market Environment:**
   - Ingest 5-minute clearing prices for all 10 FCAS products from AEMO MMS (`DISPATCHPRICE` and `DISPATCHREGIONALFCAS`).
   - Implement realistic FCAS enablement payments ($r_k \cdot \pi_{\text{fcas}, k} \Delta t$) and stochastic contingency activation draws.
2. **Weeks 3–4: NEMDE Trapezium & Safety Layer:**
   - Implement `JointInverterTrapezium` enforcing simultaneous energy and reserve bounds.
   - Prove mathematical safety: 0 physical inverter overflows, 0 state-of-charge depletion violations under 100% contingency calls.
3. **Weeks 5–6: Model Training & Curriculum:**
   - Stage 1 Warm-Start on historical joint expert schedules.
   - Stage 2 Post-Training with joint Rockafellar–Uryasev Mean-CVaR on high-volatility joint episodes.
4. **Weeks 7–8: Multi-Regime Empirical Benchmark:**
   - Execute benchmark across the 6 canonical NEM regimes.
   - Evaluate degradation wear sensitivity and aggregate incremental capital efficiency.
5. **Weeks 9–10: Manuscript Finalization:**
   - Target submission: *IEEE Transactions on Power Systems* (Special Section on Grid-Forming and Co-Optimized Energy Storage).
