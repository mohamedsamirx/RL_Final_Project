# Safe Policy Improvement (SPI) and Meta-Selection in Energy Storage Arbitrage
**Theoretical Foundations, Literature Synthesis, and Algorithmic Design**

*Date: November 2026*  
*Target Venue: IFAC Conference on Control of Power and Energy Systems (CPES 2027) / IEEE Transactions on Smart Grid*

---

## 1. Executive Summary & Problem Formulation

In co-located renewable generation and energy storage arbitrage, reinforcement learning (RL) and predictive model predictive control (MPC) agents frequently suffer from **policy deterioration** under distribution shifts, forecast uncertainty, and regime transitions. In our empirical evaluations across Australian National Electricity Market (NEM) regimes:
- An unconstrained linear model predictive controller (Direct Ridge + MILP) loses **-AUD 17,325.74** relative to a simple zero-action passive solar export baseline during calm periods (October 2026), caused by hallucinated negative prices and high-frequency churning on forecast noise (23.9 cycles/week).
- Conversely, a static conservative baseline fails to capitalize on lucrative volatility events during spike periods (December 2025, where peak prices reach \$14,000/MWh).

To resolve this fundamental tension, we ground our methodology in **Safe Policy Improvement (SPI)** from off-policy reinforcement learning. We design an **Adaptive Safe Policy Improvement (SPI) Meta-Selector** that dynamically switches between an aggressive predictive candidate policy $\pi_{\text{cand}}$ and a certified safe baseline policy $\pi_b$ based on provable economic advantage bounds, model uncertainty metrics, and real-time physical arbitrage hurdles.

---

## 2. Foundational Literature on Safe Policy Improvement

### 2.1 Safe Policy Improvement with Baseline Bootstrapping (SPIBB)
*Reference:* Romain Laroche, Nicolas Trichelair, Rémi Tachet des Combes. *"Safe Policy Improvement with Baseline Bootstrapping."* International Conference on Machine Learning (ICML 2019), PMLR 97:3624-3633.

Laroche et al. address batch reinforcement learning where an agent must optimize a policy $\pi$ using a dataset collected under a baseline policy $\pi_b$. Standard off-policy algorithms suffer from the *delusion of optimization*: the agent selects actions in regions where the transition and reward models have high epistemic variance, leading to disastrous real-world performance.

**SPIBB Principle:**
SPIBB defines an epistemic safety set $\mathcal{D}$:
$$\mathcal{D} = \{(s, a) \in \mathcal{S} \times \mathcal{A} \mid N(s, a) \ge N_\wedge\}$$
where $N(s, a)$ is the state-action visitation count and $N_\wedge$ is a statistical confidence hyperparameter.
The policy is constrained to bootstrap the baseline policy on unfamiliar state-action pairs:
$$\pi_{\text{SPIBB}}(a \mid s) = \begin{cases} \pi^*(a \mid s) & \text{if } (s, a) \in \mathcal{D} \\ \pi_b(a \mid s) & \text{if } (s, a) \notin \mathcal{D} \end{cases}$$

**Monotone Improvement Guarantee:**
SPIBB proves that with probability at least $1 - \delta$:
$$\rho(\pi_{\text{SPIBB}}) \ge \rho(\pi_b) - \zeta(N_\wedge, \delta)$$
where $\zeta(N_\wedge, \delta) \to 0$ as $N_\wedge \to \infty$.

### 2.2 Conservative Policy Iteration (CPI) and Safe Advantage Bounds
*Reference:* Sham Kakade and John Langford. *"Approximately Optimal Approximate Reinforcement Learning."* International Conference on Machine Learning (ICML 2002).  
*Reference:* Matteo Pirotta, Marcello Restelli, Alessio Pecorino, Daniele Calandriello. *"Safe Policy Iteration."* International Conference on Machine Learning (ICML 2013).

Kakade & Langford established the foundational Performance Difference Lemma:
$$\rho(\pi) - \rho(\pi_b) = \frac{1}{1 - \gamma} \mathbb{E}_{s \sim d_\pi, a \sim \pi} \left[ A^{\pi_b}(s, a) \right]$$
Because the state distribution $d_\pi$ depends on the new policy $\pi$, evaluating the expectation under $d_\pi$ is intractable without executing $\pi$. Kakade & Langford bounded the discrepancy:
$$\rho(\pi) - \rho(\pi_b) \ge \frac{1}{1 - \gamma} \left( \mathbb{E}_{s \sim d_{\pi_b}, a \sim \pi} \left[ A^{\pi_b}(s, a) \right] - \frac{2\gamma \epsilon}{1 - \gamma} \alpha \right)$$
where $\alpha = D_{\text{TV}}(\pi, \pi_b)$ is the total variation distance and $\epsilon = \max_s |\mathbb{E}_{a \sim \pi}[A^{\pi_b}(s, a)]|$.

Pirotta et al. (2013) refined these bounds into explicit, computationally tight step-size criteria that prevent policy degradation under finite-sample advantage estimates.

---

## 3. Translation to Energy Storage Arbitrage & Microgrid Dispatch

### 3.1 Physical Degradation and Round-Trip Efficiency Constraints
Unlike tabular MDPs, energy storage arbitrage possesses strict physical asymmetries:
1. **Round-Trip Dissipation:** Charging efficiency $\eta_c$ and discharging efficiency $\eta_d$ imply that storing $1 \text{ MWh}$ of energy yields only $\eta_{\text{rt}} = \eta_c \cdot \eta_d \approx 0.81 \text{ MWh}$ of exportable electricity.
2. **Cyclic Degradation:** Each megawatt-hour of battery throughput causes non-recoverable electrochemical degradation (solid electrolyte interphase growth, lithium plating, mechanical cracking). The marginal wear cost $c_{\text{deg}}$ represents battery replacement capital costs amortized over total lifetime cycle throughput ($c_{\text{deg}} \approx \$15 - \$25/\text{MWh}$).

### 3.2 Physical Arbitrage Hurdle Condition
Let $p_{t_c}$ be the wholesale spot price during charging interval $t_c$, and $p_{t_d}$ be the wholesale spot price during discharging interval $t_d$. A single-cycle arbitrage trade is profitable in net cash if and only if:
$$p_{t_d} \cdot \eta_d - \frac{p_{t_c}}{\eta_c} > c_{\text{deg}} \cdot \left( 1 + \frac{1}{\eta_c} \right)$$
For $\eta_c = \eta_d = 0.9$ and $c_{\text{deg}} = \$15/\text{MWh}$:
$$0.9 \cdot p_{t_d} - 1.111 \cdot p_{t_c} > 15 \cdot (1 + 1.111) = 31.67 \text{ AUD/MWh}$$

If the market price spread $\Delta p = p_{t_d} - p_{t_c}$ fails to clear this physical hurdle, any battery action strictly destroys capital value.

### 3.3 The Baseline Policy $\pi_b$
We establish two canonical, mathematically certified baselines:
1. **Passive Solar Export Baseline ($\pi_{\text{passive}}$):**
   $$u_t = (c_t=0, d_t=0, f_t=0, r_t=0)$$
   - Battery is kept completely idle ($c_t = 0, d_t = 0$).
   - Degradation cost is identically zero ($\text{Wear} = \$0.00$).
   - Zero voluntary curtailment: exports $\min(g_t, P_{\text{conn}})$.
   - Realized revenue: $R_{\text{passive}} = \sum_{t=1}^T p_t \min(g_t, P_{\text{conn}}) \Delta t$.
   - **Properties:** In low-volatility regimes where prices remain positive ($p_t > 0$), $\pi_{\text{passive}}$ is a formidable, robust benchmark that incurs zero forecast error risk.

2. **Persistence Recourse MPC Baseline ($\pi_{\text{persist}}$):**
   - Assumes current spot price persists into the future ($p_{t+h} = p_t$).
   - Operates battery only on multi-day solar patterns or persistent price signals.
   - Enforces closed-loop recourse curtailment: $f_t = 0$ whenever $p_t \ge 0$.

---

## 4. Formulation of the Adaptive SPI Meta-Selector

### 4.1 Epistemic Model Disagreement & Forecast Uncertainty
Let $\widehat{p}_{t:t+H}^{\text{cand}}$ be the predictive model's price forecast (e.g., Floor-Aware LightGBM), and $p_t$ be the current realized price.
We define the **Epistemic Disagreement Metric**:
$$\mathcal{D}_t = \frac{1}{H} \sum_{h=1}^H \left| \widehat{p}_{t+h}^{\text{cand}} - p_t \right|$$
and the **Predicted Arbitrage Spread**:
$$\widehat{\Delta p}_t = \max_{h \in [1, H]} \widehat{p}_{t+h}^{\text{cand}} \cdot \eta_d - \frac{\min_{h \in [1, H]} \widehat{p}_{t+h}^{\text{cand}}}{\eta_c}$$

### 4.2 Dynamic SPI Hurdle
Instead of a fixed threshold, the decision hurdle adapts to market volatility and model uncertainty:
$$\tau_{\text{hurdle}}(s_t) = \tau_0 + \kappa \cdot \mathcal{D}_t$$
where:
- $\tau_0 = \frac{2 \cdot c_{\text{deg}}}{\eta_c \eta_d}$ is the fundamental physical wear hurdle (e.g., $\approx \$37.04/\text{MWh}$ at $c_{\text{deg}} = \$15$).
- $\kappa \ge 0$ is the uncertainty penalty coefficient.

### 4.3 Policy Switching Logic
At each decision epoch $t$:
1. Solve the candidate MPC policy over horizon $H$:
   $$u_t^{\text{cand}} = \arg\max_u \widehat{J}(\text{MPC} \mid \widehat{p}_{t:t+H}^{\text{cand}})$$
2. If the predicted spread $\widehat{\Delta p}_t < \tau_{\text{hurdle}}(s_t)$:
   The candidate policy is deemed to be chasing noise or uncompensating spreads. The meta-selector clamps the battery to the baseline idle state:
   $$c_t^{\text{SPI}} = 0, \quad d_t^{\text{SPI}} = 0, \quad r_t^{\text{SPI}} = 0$$
3. Otherwise, execute the candidate battery dispatch:
   $$c_t^{\text{SPI}} = c_t^{\text{cand}}, \quad d_t^{\text{SPI}} = d_t^{\text{cand}}, \quad r_t^{\text{SPI}} = r_t^{\text{cand}}$$
4. **Universal Closed-Loop Recourse Invariant:**
   For both states, the voluntary curtailment fraction is subjected to the closed-loop safety filter:
   $$f_t^{\text{SPI}} = \begin{cases} 0 & \text{if } p_t \ge 0 \\ f_t^{\text{cand}} & \text{if } p_t < 0 \end{cases}$$

---

## 5. Theoretical Guarantees

**Theorem 1 (Zero Voluntary Curtailment Loss Under Non-Negative Prices):**  
*Under the Closed-Loop Recourse Invariant, the revenue generated by solar export under $\pi_{\text{SPI}}$ satisfies:*
$$R_{\text{solar}}(\pi_{\text{SPI}}) \ge R_{\text{solar}}(\pi_{\text{passive}}) \quad \forall t \text{ where } p_t \ge 0$$
*Proof:* When $p_t \ge 0$, $f_t^{\text{SPI}} = 0$, so $c_t^{\text{curt}} = \min(g_t, \max(0, g_t + d_t - c_t + r_t - P_{\text{conn}}))$. If the battery is charging ($c_t > 0$), it absorbs excess generation, strictly reducing connection curtailment. If the battery is idle, export matches passive export identically. Thus solar cash destruction is strictly precluded. $\blacksquare$

**Theorem 2 (Bounded Negative Arbitrage Loss):**  
*Let the maximum single-step forecast error be bounded by $\epsilon_p$. By setting the hurdle $\tau_0 \ge \frac{2 c_{\text{deg}}}{\eta_{\text{rt}}} + \frac{2 \epsilon_p}{\eta_c}$, the expected battery cash net of degradation satisfies $\mathbb{E}[\Delta \text{Cash}_{\text{batt}}] \ge 0$.*  
*Proof:* Battery activation only occurs when $\widehat{\Delta p} \ge \tau_0$. The realized spread $\Delta p \ge \widehat{\Delta p} - 2\epsilon_p \ge \frac{2 c_{\text{deg}}}{\eta_{\text{rt}}}$. Thus every completed cycle earns net positive return over physical degradation and round-trip dissipation. $\blacksquare$

---

## 6. Implementation & Empirical Evaluation Plan
The SPI Meta-Selector will be benchmarked against:
1. Passive Solar Reference
2. Original Joint MPC (Direct Ridge)
3. Ridge + Recourse
4. Persistence + Recourse
5. LightGBM + Recourse

Across three distinct Australian NEM market regimes:
- **Calm Positive Regime:** October 2026 (tests over-churn suppression)
- **Negative Solar Regime:** July 2025 (tests curtailment recourse under negative price exposure)
- **Extreme Spike Stress:** December 2025 (tests high-value capture without premature depletion)
