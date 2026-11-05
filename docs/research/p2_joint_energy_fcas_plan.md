# Strategic Research Plan: Joint Energy and 8-FCAS Market Co-Optimization (P2)
**Target Venue:** *IEEE Transactions on Power Systems* / *Nature Energy*  
**Framework:** AEMO Integrating Energy Storage Systems (IESS) National Electricity Rules (NER Clause 3.8.6)  
**Date:** November 5, 2026  
**Document Status:** Approved Architecture Plan  

---

## 1. Executive Vision and Economic Motivation

In modern renewable-dominated wholesale grids—such as the Australian National Electricity Market (NEM)—battery energy storage systems (BESS) do not operate in energy spot markets alone. Storage assets derive between **35% and 65% of their total merchant operating profit from Frequency Control Ancillary Services (FCAS)**:
- Rapid contingency response during generator trip events,
- Continuous automated frequency regulation (AGC).

Under AEMO's **Integrating Energy Storage Systems (IESS)** rule changes, Scheduled Bidirectional Units (BDUs) must co-bid simultaneously across **nine distinct wholesale markets**:
1. Wholesale Energy (10-band price–quantity pairs for charging and discharging)
2. Fast Raise (6-second contingency)
3. Fast Lower (6-second contingency)
4. Slow Raise (60-second contingency)
5. Slow Lower (60-second contingency)
6. Delayed Raise (5-minute contingency)
7. Delayed Lower (5-minute contingency)
8. Regulation Raise (continuous 5-minute AGC secondary frequency control)
9. Regulation Lower (continuous 5-minute AGC secondary frequency control)

### The Core Scientific Dilemma: The Opportunity Cost of Reserve Capacity
Offering power into FCAS markets locks capacity away from the energy market:
- An asset that bids 5 MW into Regulation Raise cannot simultaneously discharge 5 MW into a sudden \$20,300/MWh energy spike without committing a physical market breach.
- Conversely, holding energy inventory for potential energy spikes forfeits guaranteed, high-probability capacity availability payments in contingency FCAS markets.

This project outlines the development of **`DABNet-Joint`**, the first **end-to-end differentiable, physically constrained multi-market BDU bidding network** that co-optimizes 10-pair energy curves and 8-market contingency reserve bands with zero physical infeasibilities.

---

## 2. Mathematical Formulation: The Multi-Market Physical Trapezium

### A. Decision Variables per Dispatch Interval $t$
1. **Energy Supply Curves:**
   $$\{(p_{d,b}, q_{d,b})\}_{b=1}^{B_d}, \quad \{(p_{c,b}, q_{c,b})\}_{b=1}^{B_c}$$
2. **FCAS Capacity Bids (8 Markets):**
   $$r_k \ge 0 \quad \forall k \in \mathcal{K}_{\text{raise}} = \{\text{R6s}, \text{R60s}, \text{R5m}, \text{RegR}\}$$
   $$l_k \ge 0 \quad \forall k \in \mathcal{K}_{\text{lower}} = \{\text{L6s}, \text{L60s}, \text{L5m}, \text{RegL}\}$$

### B. Inverter Capability Trapezium Constraints
The power electronics inverter imposes an instantaneous apparent power limit:
$$d_t + \sum_{k \in \mathcal{K}_{\text{raise}}} r_{k, t} \le P_{\text{inv, max}} \quad \text{(Discharge + Raise Reserve Couplings)}$$
$$c_t + \sum_{k \in \mathcal{K}_{\text{lower}}} l_{k, t} \le P_{\text{inv, max}} \quad \text{(Charge + Lower Reserve Couplings)}$$
$$d_t \cdot c_t = 0 \quad \text{(Cross-Direction Convexity)}$$

### C. Dynamic State-of-Charge Continuity & Sustain Headroom
Unlike thermal generators, storage assets cannot enable reserve without guaranteeing sufficient stored energy to deliver that reserve if triggered:
1. **Raise Contingency Energy Headroom:**
   To enable $r_k$ MW of raise reserve, the battery must possess enough energy to sustain discharge for the full service duration $\tau_k$ (e.g., 6 seconds, 60 seconds, or 15 minutes for regulation):
   $$E_t - \frac{\Delta t}{\eta_d} d_t - \sum_{k \in \mathcal{K}_{\text{raise}}} \frac{\tau_k}{\eta_d} r_{k, t} \ge E_{\min}$$
2. **Lower Contingency Energy Headroom:**
   To enable $l_k$ MW of lower reserve, the battery must have enough empty capacity to absorb power:
   $$E_t + \eta_c \Delta t c_t + \sum_{k \in \mathcal{K}_{\text{lower}}} \eta_c \tau_k l_{k, t} \le E_{\max}$$

---

## 3. Neural Architecture: `DABNet-Joint`

```
                                  [ Exogenous Context Features x_t ]
                                  (Solar, Load, Price & FCAS Spreads)
                                                  │
                       ┌──────────────────────────┴──────────────────────────┐
                       ▼                                                     ▼
           [ Continuation Critic ]                               [ Multi-Service Actor ]
      V_phi(x, E, R_enabled) (Concave in E)                                  │
                       │                                                     │
                       ▼                                                     ▼
         [ Marginal Co-States lambda_E ]                    [ Hierarchical Simplex Head ]
                       │                                                     │
                       │                        ┌────────────────────────────┴────────────────────────────┐
                       │                        ▼                                                         ▼
                       │               [ Energy Headroom ]                                       [ Reserve Headroom ]
                       │             P_energy <= P_inv,max                                     P_reserve <= P_inv,max
                       │                        │                                                         │
                       ▼                        ▼                                                         ▼
         [ 10-Pair Energy Supply Curve ]                             [ 8-Market FCAS Allocations ]
        p_{c,b} <= lambda_E <= p_{d,b}                                    r_k (Raise), l_k (Lower)
```

### Hierarchical Simplex Parameterization
1. **Top-Level Split:** The network emits a division parameter $\alpha_t \in [0, 1]$ via a sigmoid layer, defining:
   $$P_{\text{energy, max}} = \alpha_t P_{\text{inv, max}}, \quad P_{\text{reserve, max}} = (1 - \alpha_t) P_{\text{inv, max}}$$
2. **Energy Branch:** Employs the verified `DABNetV2` Tail-Preserving Simplex module bounded by $P_{\text{energy, max}}$ and centered around the dynamic continuation co-state $\lambda_E = \nabla_E V_\phi$.
3. **FCAS Branch:** Employs a constrained softmax allocation over the 8 reserve products bounded by $P_{\text{reserve, max}}$ and energy sustain limits:
   $$r_k = P_{\text{reserve, max}} \cdot \frac{\exp(w_k^T h_t)}{\sum_{j} \exp(w_j^T h_t)} \cdot \min\left(1.0, \frac{E_t - E_{\min}}{\tau_k P_{\text{reserve, max}}}\right)$$

---

## 4. Benchmark Hierarchy & Scientific Baselines

To rigorously measure performance, `DABNet-Joint` will be benchmarked against four systematically controlled tiers:

| Tier | Policy / Comparator | Description |
|---|---|---|
| **Tier 1** | **Energy-Only BDU Baseline** | The verified Milestone V14 `DABNetV2` policy (no FCAS participation). Measures the exact opportunity cost of entering ancillary service markets. |
| **Tier 2** | **Sequential Heuristic Co-Optimizer** | Dispatches wholesale energy first based on standard price thresholds; allocates residual inverter capacity to the highest-clearing historical FCAS product. |
| **Tier 3** | **Joint Mixed-Integer Scenario LP (Inspired by Wang & Udell 2026)** | Solves a scenario LP co-optimizing energy and FCAS across trailing scenarios with fixed terminal energy valuation. |
| **Tier 4** | **`DABNet-Joint` (End-to-End Differentiable)** | Joint neuro-symbolic architecture with concave continuation grounding across energy and reserve states. |

---

## 5. Execution Roadmap

```mermaid
flowchart TD
    M1["Milestone 1: Market Data Ingestion (Weeks 1-2)<br/>Ingest AEMO EMMS FCAS tables (QLD1 & SA1)<br/>Build multi-market clearing simulator"] --> M2["Milestone 2: Differentiable Trapezium Layer (Weeks 3-4)<br/>Implement Hierarchical Simplex and sustain bounds<br/>Verify zero physical infeasibilities in unit tests"]
    M2 --> M3["Milestone 3: Value Grounding & Training (Weeks 5-6)<br/>Train Joint Concave Critic on Energy+FCAS Bellman returns<br/>Execute curriculum post-training across high-spread regimes"]
    M3 --> M4["Milestone 4: 6-Regime Multi-Seed Benchmark (Weeks 7-8)<br/>Run 42-day multi-regime evaluation across seeds 42, 123, 999<br/>Measure joint revenue, FCAS availability, and capital efficiency"]
    M4 --> M5["Milestone 5: Journal Paper Manuscript (Weeks 9-10)<br/>Draft manuscript targeting IEEE Transactions on Power Systems<br/>Generate publication figures and open-source benchmarks"]
```

### Detailed Schedule:
1. **Weeks 1–2: Data Pipeline & Market Environment:**
   - Ingest 5-minute clearing prices for all 8 FCAS products from AEMO MMS (`DISPATCHPRICE` and `DISPATCHREGIONALFCAS`).
   - Implement realistic FCAS enablement, enablement payments ($r_k \cdot \pi_{\text{fcas}, k} \Delta t$), and stochastic contingency activation draws.
2. **Weeks 3–4: Inverter Trapezium & Safety Layer:**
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
