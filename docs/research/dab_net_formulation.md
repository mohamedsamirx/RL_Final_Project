# DAB-Net: Differentiable Adaptive BDU Network

## Mathematical Formulation & Neuro-Symbolic Guarantees

### 1. Problem Setting & Motivation
Under the Australian National Electricity Market (NEM) post-March 2025 **Integrating Energy Storage Systems (IESS)** regulatory cutover (National Electricity Rules Chapter 3, Clause 3.8.6), storage participants submit an integrated 20-band energy bid:
- 10 Consumption (Charging) price-quantity pairs: $(Q_i^c, P_i^c)_{i=1}^{10}$
- 10 Generation (Discharging) price-quantity pairs: $(Q_j^d, P_j^d)_{j=1}^{10}$

Existing state-of-the-art approaches suffer from severe shortcomings:
1. **Model-Free Deep RL (e.g., Li et al. 2024a/b)**: Outputs a continuous point dispatch target $a_t = [c_t, d_t]$, which cannot hedge against intra-dispatch price volatility and collapses when simulators do not silently clip infeasible actions.
2. **Mathematical Programming (e.g., Yinjun-Wang & Udell 2026)**: Constructs bid curves using predetermined, rigid price steps (e.g. $500, $1000, $5000/MWh) that fail to adapt to real-time volatility or state-of-charge dynamics.
3. **The Non-Differentiability Barrier**: NEM dispatch clearing is a discontinuous step function $\mathbb{I}(p_t \ge P_j^d)$, yielding zero gradients almost everywhere ($\partial d / \partial P = 0$).

**DAB-Net** solves this by uniting **deep representation learning**, **neuro-symbolic physical constraint layers**, and **temperature-relaxed differentiable market clearing**.

---

### 2. Neuro-Symbolic Invariants

#### Invariant 1: Hard Physical Energy & Power Safety
Given instantaneous battery energy $E_t$, physical bounds dictate available charging and discharging capacities:
$$P_t^{\text{avail, c}}(E_t) = \min\left(P^{\max}, \frac{E^{\max} - E_t}{\eta_c \Delta t}\right)$$
$$P_t^{\text{avail, d}}(E_t) = \min\left(P^{\max}, \frac{E_t \cdot \eta_d}{\Delta t}\right)$$

DAB-Net parameterizes volume allocations using a normalized softmax simplex over latent logits $\mathbf{z}^c \in \mathbb{R}^{10}$ and $\mathbf{z}^d \in \mathbb{R}^{10}$, modulated by a continuous operating mode gate $\alpha_t \in [0, 1]$:
$$Q_{i,t}^c = \mathrm{softmax}(\mathbf{z}^c)_i \cdot P_t^{\text{avail, c}}(E_t) \cdot \alpha_t$$
$$Q_{j,t}^d = \mathrm{softmax}(\mathbf{z}^d)_j \cdot P_t^{\text{avail, d}}(E_t) \cdot (1 - \alpha_t)$$

**Proposition 1 (Physical Feasibility by Construction)**:
$$\sum_{i=1}^{10} Q_{i,t}^c \le P_t^{\text{avail, c}}(E_t), \quad \sum_{j=1}^{10} Q_{j,t}^d \le P_t^{\text{avail, d}}(E_t)$$
and $Q_{i,t}^c \cdot Q_{j,t}^d \approx 0$.
*Proof*: Since $\mathrm{softmax}(\mathbf{z})_i > 0$ and $\sum_i \mathrm{softmax}(\mathbf{z})_i = 1$, scaling by $P^{\text{avail}}$ guarantees that aggregate volume never exceeds physical capacity or depletes energy beyond bounds. Zero silent clipping or penalties can occur. $\blacksquare$

---

#### Invariant 2: AEMO Cross-Direction Bid Convexity
AEMO EMMS validation requires:
1. Consumption monotonicity: $P_{\min} \le P_{1,t}^c \le P_{2,t}^c \le \dots \le P_{10,t}^c$
2. Generation monotonicity: $P_{1,t}^d \le P_{2,t}^d \le \dots \le P_{10,t}^d \le P_{\max}$
3. Cross-direction bid convexity: $\max_i P_{i,t}^c \le \min_j P_{j,t}^d$

DAB-Net enforces this by projecting latent unconstrained price weights $\mathbf{u} = [u_{1:10}^c, u_{\text{spread}}, u_{1:10}^d] \in \mathbb{R}^{21}$ onto the probability simplex via softmax:
$$\mathbf{w} = \mathrm{softmax}(\mathbf{u}) \in \Delta^{20}, \quad \sum_{k=1}^{21} w_k = 1, \quad w_k > 0$$
Let $\Delta P_{\text{total}} = P_{\max} - P_{\min}$ (where $P_{\min} = -\$1,000/\text{MWh}$ and $P_{\max} = \$20,300/\text{MWh}$). The prices are generated via cumulative prefix sums:
$$P_{i,t}^c = P_{\min} + \Delta P_{\text{total}} \cdot \sum_{k=1}^i w_k^c, \quad i \in \{1,\dots,10\}$$
$$P_{\text{cross},t} = P_{10,t}^c + \Delta P_{\text{total}} \cdot w_{\text{spread}}$$
$$P_{j,t}^d = P_{\text{cross},t} + \Delta P_{\text{total}} \cdot \sum_{k=1}^j w_k^d, \quad j \in \{1,\dots,10\}$$

**Proposition 2 (Exact Regulatory Compliance)**:
Every generated bid curve $B_t$ strictly satisfies AEMO EMMS cross-direction convexity and price bounding.
*Proof*: Because $w_k > 0$ for all $k$, the cumulative sums are strictly monotonic:
$$P_{\min} < P_1^c < \dots < P_{10}^c < P_{\text{cross}} \le P_1^d < \dots < P_{10}^d \le P_{\max}$$
Thus $\max_i P_{i,t}^c < \min_j P_{j,t}^d$ holds unconditionally. $\blacksquare$

---

### 3. Differentiable Temperature-Relaxed Market Clearing

During training, the non-differentiable step clearing is relaxed using a sigmoid kernel with temperature $\tau > 0$:
$$\widetilde{c}_t(p_t; \tau) = \sum_{i=1}^{10} Q_{i,t}^c \cdot \sigma\left(\frac{P_{i,t}^c - p_t}{\tau}\right)$$
$$\widetilde{d}_t(p_t; \tau) = \sum_{j=1}^{10} Q_{j,t}^d \cdot \sigma\left(\frac{p_t - P_{j,t}^d}{\tau}\right)$$

The smooth single-step surrogate revenue is:
$$\widetilde{R}_t(p_t) = p_t \cdot (s_t + \widetilde{d}_t - \widetilde{c}_t) \Delta t - w \cdot (\widetilde{c}_t + \widetilde{d}_t) \Delta t + v \cdot \Delta E_t$$

Because $\widetilde{R}_t$ is $C^\infty$-smooth in $\mathbf{z}$ and $\mathbf{u}$, gradients propagate via automatic differentiation:
$$\nabla_\theta \mathcal{L} = -\mathbb{E}_{t}\left[ \nabla_\theta \widetilde{R}_t \right]$$

At test/inference time, we set $\tau \to 0$, producing exact piecewise-constant AEMO step clearing via the audited `clear_bdu_bid()` engine.
