# V21 dynamics and dynamic-programming lab

**Purpose.** This report makes the project’s decision model explicit and connects
it to the course sequence: controlled systems, trajectory optimization, MPC,
finite-horizon DP, infinite-horizon MDPs, and approximate Bellman equations. It
also adds diagnostic plots that are not standard performance bars: a system
diagram, a state–price phase portrait, learned value/shadow-price slices, and a
stylized Bellman-operator lab.

The market results remain in `reports/v21_attribution/README.md` and
`reports/v21_reserve_sweep/README.md`. The DP lab here is deliberately small
and stylized; it is a didactic check, not a replacement for the market
simulator.

## 1. Decision model

The system boundary is the co-located solar–battery plant plus its market
interface.

| Element | Project definition |
|---|---|
| State | stored energy \(E_t\); causal market context \(x_t\): lagged price, lagged reserve price, lagged solar, time-of-day/day-of-week encodings, trailing price mean and volatility |
| Observation | the same causal context; no within-interval price or solar lookahead |
| Action | a six-band consumption/generation bid \(\{(q^c_b,p^c_b),(q^d_b,p^d_b)\}_{b=1}^{6}\), with an explicit ordinary-band reserve carve-out |
| Disturbance | future energy price, future solar, reserve price and activation |
| Reward | energy cash + reserve capacity cash − modeled battery wear |
| Constraints | \(0\le E_t\le20\) MWh, charge/discharge/reserve power limits, 5 MW connection, ordinary-band inventory floor |
| Information pattern | each bid uses only information available before interval \(t\) |
| Horizon | finite rolling horizon with receding-horizon replanning; terminal inventory mark for evaluation |

The battery transition is

\[
E_{t+1}
=E_t+\eta_c c_t\Delta t-\frac{d_t\Delta t}{\eta_d}
-\frac{a_t r_t\Delta t}{\eta_d},
\]

where \(c_t,d_t,r_t\) are cleared charge, discharge and enabled reserve, and
\(a_t\in[0,1]\) is the activation fraction. The reward is

\[
r_t
=p_t\left(s_t-\mathrm{curt}_t+d_t-c_t\right)\Delta t
+q_t r_t\Delta t-\mathrm{wear}_t.
\]

The reserve row is deterministic over every ordinary-price band:

\[
\frac{\Delta t}{\eta_d}\sum_{b:\,p_b<5000}q^d_b
\le \max(0,E_t-R).
\]

This is the conditional inventory guarantee proved in
`docs/v21_reserve_guarantee.md`; it protects inventory, not spike participation.

![Decision model](fig_dynamics_system.png)

## 2. Dynamic programming and approximate value functions

For a finite horizon with value maximization, the Bellman recursion is

\[
V_t(E_t,x_t)
=
\max_{u_t\in\mathcal U(E_t,x_t)}
\left[
r_t(E_t,x_t,u_t)
+\gamma\,\mathbb E\left[V_{t+1}(E_{t+1},x_{t+1})\right]
\right],
\]

with terminal value \(V_T(E_T,x_T)\) from the evaluation mark. The finite-horizon
backward pass returns a decision rule for every state, not one trajectory.

The market controller uses two approximations of this object:

- a hand-designed concave inventory value \(V(E)\);
- a learned concave critic \(V_\phi(E,x)\), whose marginal value
  \(\lambda_\phi=\partial V_\phi/\partial E\) is the shadow price of one more
  MWh.

The scenario LP uses supporting hyperplanes of the concave value function, so
the learned critic enters the optimization as a set of tangent cuts rather than
as a black-box action. This is the approximate-Bellman / fitted-value view:
the critic is a projection of the continuation value onto a structured
approximation space.

## 3. What the diagnostic plots show

### 3.1 Phase portrait

![Phase portrait](fig_dynamics_phase.png)

Each point is one five-minute interval in the October 2026 stress window. The
\(R=6\) policy occupies a higher stored-energy band at high prices and keeps a
visible floor near 6 MWh; the \(R=0\) policy reaches 0 MWh. The plot is a
state–price phase portrait of the closed-loop dynamics, not a time-series
replay.

### 3.2 Learned value and shadow price

![Value slices](fig_dynamics_value.png)

The learned critic is concave in stored energy. The shadow price falls as the
battery fills, which is the economic statement that the next MWh is worth less
when inventory is abundant. The stress contexts are valued more highly than the
calm and negative-price contexts. Representative values at \(E=6\) MWh:

| Context | Lagged price (AUD/MWh) | \(V(6)\) (AUD) | \(\lambda(6)\) (AUD/MWh) |
|---|---:|---:|---:|
| Oct 2026, 1 h before spike | 299.81 | 1,016.3 | 106.3 |
| Jun 2025, 1 h before spike | 299.99 | 921.4 | 91.3 |
| Dec 2025, calm midday | 35.46 | 707.8 | 82.1 |
| Jul 2025, negative trough | −20.37 | 672.7 | 83.2 |
| Nov 2026, fresh holdout | 99.02 | 807.5 | 80.8 |

### 3.3 Stylized Bellman-operator lab

![DP lab](fig_dynamics_dp.png)

To check the dynamic-programming mechanics independently of the market
simulator, a small infinite-horizon battery MDP uses:

- 41 stored-energy states from 0 to 20 MWh;
- three price states: 50, 200 and 1,000 AUD/MWh;
- five actions: −1, −0.5, 0, +0.5, +1 MW;
- a sticky price chain and discount \(\gamma=0.95\);
- value iteration until \(\|V_{k+1}-V_k\|_\infty<10^{-7}\).

The value iteration converges in **407 iterations** to a final residual of
**\(9.7\times10^{-8}\)**. At \(E=6\) MWh the optimal values are 2,498.5, 2,706.8
and 4,185.2 AUD for the three price states; the greedy actions at \(E=6\) are
charge at the low price and discharge at the middle and high prices. The policy
map shows the charge/discharge thresholds, and the residual plot is the
contraction expected from the Bellman operator.

## 4. Course connections

| Course theme | Where it appears in the project |
|---|---|
| Controlled systems: boundary, state, action, disturbance, information pattern | the decision-model table and `fig_dynamics_system.png` |
| Finite-horizon optimal control and KKT | the scenario LP / receding-horizon bid |
| Model predictive control | five-minute replanning and physical constraint enforcement |
| Finite-horizon DP / backward recursion | Bellman recursion, value slices and the receding-horizon scenario LP |
| Infinite-horizon MDPs and Bellman operators | the stylized value-iteration lab: contraction residual and greedy policy map |
| Approximate Bellman equations | learned concave critic and shadow-price cuts |
| Monte Carlo and fitted value/Q methods | scenario sampling, counterfactual reserve labels, and learned critic training |
| Amortized action optimization | contextual six-band bid mapping and the one-step reserve selector |

## 5. What is stylized and what is empirical

- **Empirical:** the October phase portrait, the learned value slices, and all
  market-performance numbers come from the frozen checkpoints and expanded NEM
  windows used in V21.
- **Stylized:** the three-price, 41-state DP lab is a teaching check. It has no
  solar, no reserve, no connection limit and no market clearing. It demonstrates
  the Bellman operator and the contraction, not the project’s market value.
- **Not claimed:** the DP lab does not estimate an optimal long-run reserve,
  and the learned value slices are not a causal estimate of market impact.

## 6. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/build_v21_dynamics.py
```

Outputs:

- `reports/v21_dynamics/fig_dynamics_*.png` and `.pdf`
- `reports/v21_dynamics/v21_dynamics_summary.json`
- `website/dynamics_data.json`
- `website/assets/v21_dynamics/fig_dynamics_*.png`

The website page is `website/dynamics.html`. Its browser version is interactive:
the value explorer has a context selector and SOC slider, the phase portrait has
an interval slider and R=0/R=6 toggles, and the DP lab re-solves the value
iteration in JavaScript when the discount, wear or high-price control changes.
