# V35: Literature review — price-contingent battery shields between learning and control

**Status:** V35 review. Wide scan across top RL, control-mathematics, operations
research, energy-market and storage-valuation venues, mirrored against V26–V34.
The purpose is not a bibliography dump. It answers three questions:

1. Which parts of our story are already owned by the literature?
2. What is genuinely left that we can defend at a top venue?
3. Which methods should we reuse in the next experiments?

**Bottom line.** The qualitative claim “a state-dependent constraint can encode
a policy that no reward/value function can” is **not new**. It is established in
three separate literatures: revealed preference on nonlinear budget sets,
Markov-reward expressivity, and inverse constrained RL. Our defensible novelty
is narrower and stronger:

- an **exact, minimal, price-contingent battery separation** (three bands, three
  scenarios, two states, every cap \(c<5\));
- a **quantitative objective-regret bound** (166.67 AUD at each state);
- a **fixed-versus-adaptive representability principle**: fixed reserve ladders
  pin post-energy to state-invariant reserve levels, while adaptive absolute
  caps pin post-energy to state-dependent levels;
- the **economic valuation and minimal-shielding algorithm** that do not yet
  exist.

The fixed-ladder 0/2,877 result is not a curiosity. It has a structural
explanation that can plausibly become a theorem. That theorem, not another
generic projected-error method, is the paper.

---

## 0. Executive summary

### 0.1 What the literature already owns

| Claim | Already established by | Implication |
|---|---|---|
| Concave rationalizability can fail on nonlinear budget sets | Forges & Minelli (2009); Cherchye, Demuynck & De Rock (2014); Afriat (1967) for the linear case | Our V34 gap is a control-specific instance, not a new economic phenomenon. |
| A constraint can express a task that no Markov reward can | Abel et al. (2021); Skalse & Abate (2023); Lindner et al. (2022) | “Constraints are more expressive than rewards” is not a headline claim. |
| Objective-only inverse optimization can miss state-dependent behavior | Ren, Esfahani & Georghiou (ICML 2025); Papadimitriou et al. (2023); Chen & Tong (2022) | Our inverse test must be positioned as a **certificate**, not as the first observation. |
| Local decision-focused gradients ignore decision-irrelevant error | PEAR (Lee, Jin & Lee, ICML 2026); Elmachtoub & Grigas (2022); Donti et al. (2017) | Generic projected-error learning is not novel. PEAR is a baseline. |
| Value-function-based storage bidding assumes a concave value | Lee & Sun (2025/2026); Nascimento & Powell (2013); Secomandi (2015) | Our gap is a **misspecification warning** for this entire line. |
| A baseline option is not a safety guarantee | SPIBB (Laroche et al. 2019); high-confidence OPE (Thomas et al. 2015); learning-to-defer (Madras et al. 2018); conformal risk control (Angelopoulos et al. 2024) | CABS is a support failure, not a tuning failure. |

### 0.2 What is genuinely ours

1. **The exact minimal separation.** Three bands, three scenarios, two states,
   shield \(q_1+q_2\le c\). For every real \(c<5\), no common concave value
   reproduces both shielded bids. At \(c=5\) the gap disappears. The proof is a
   two-interval secant-slope contradiction: the low state requires a slope
   \(\le150\), the high state requires \(\ge250\).
2. **The quantitative regret.** The best common concave value incurs at least
   \(500/3=166.67\) AUD objective regret at one state (sum \(1000/3\)); an
   explicit LP attains it. This is scenario-LP objective regret, not revenue.
3. **The fixed-versus-adaptive principle.** The fixed prefix ladder
   \(s_k\le E-R_k\) pins the post-energy after prefix \(k\) to \(R_k\),
   independent of \(E\). The adaptive absolute cap \(q_1+q_2\le c\) pins
   post-energy to \(E-c\), which moves with the state. This is the structural
   reason for 0/2,877 fixed-ladder cells and 3,000/3,000 adaptive cells.
4. **The inverse-optimality lens for price-contingent storage.** The question is
   not “which shield wins,” but “when does the shield enlarge the implementable
   policy class, and how large is the loss?” That framing is new in storage
   valuation and new in the SoC-dependent bid literature.
5. **The negative empirical results.** CABS loses 32,509 AUD/event on average
   against the scalar it could have kept; 58.8% of the 148 catalog onsets begin
   from a zero-severity trailing day. The baseline option is not a guarantee.

### 0.3 What we must stop claiming

- **Do not** headline generic projected-error or decision-margin learning.
  PEAR (ICML 2026) already gives the tangent-space projection of prediction
  error.
- **Do not** say the fixed-ladder branch is closed. The correct statement is:
  no gap in 2,877 sampled cells; a prefix-ladder theorem is the next step.
- **Do not** call 166.67 AUD a revenue loss. It is objective regret in a
  reduced LP.
- **Do not** claim the three-band result applies to DAB-Net’s 20-band curve.
  The 20-band persistence is an open experiment (E1 below).
- **Do not** claim FWER control on the reused test panel. The December 2026
  window is the only genuinely prospective test.

### 0.4 The strongest paper

> **When do price-contingent inventory constraints add control capability that
> no concave continuation value can represent, and how large is the resulting
> economic loss?**

The paper has four contributions in this order:

1. the exact minimal separation theorem and the 166.67 AUD bound;
2. the fixed-versus-adaptive representability principle (state-invariant
   reserve levels), with a prefix-ladder theorem and an adaptive
   counterexample;
3. the full-LP economic valuation (charging, CVaR, 20-band AEMO bids);
4. a minimal structural-shielding algorithm that adds only the constraints
   that cannot be absorbed.

CABS, V27 selection, and the onset mechanism are supporting empirical evidence,
not the headline.

---

## 1. Scope and method

### 1.1 Venues covered

**Machine learning / RL:** NeurIPS, ICML, ICLR, COLT, AISTATS, UAI, AAAI,
IJCAI, the Reinforcement Learning Journal (RLJ), JMLR.

**Control / control mathematics:** CDC, ACC, L4DC, ECC, HSCC, IEEE Transactions
on Automatic Control, Automatica, SIAM Journal on Control and Optimization.

**Operations research / economics:** Operations Research, Management Science,
Mathematical Programming, Mathematics of Operations Research, Journal of
Economic Theory, Econometrica, European Journal of Operational Research.

**Energy / power systems:** IEEE Transactions on Power Systems, IEEE Transactions
on Smart Grid, IEEE Transactions on Energy Markets Policy and Regulation,
Applied Energy, Energy Economics, ACM e-Energy.

**Deep RL / applied energy:** DRL battery bidding, MPC-RL, storage valuation,
AEMO/NEM studies.

### 1.2 Search method

The review used ~120 targeted queries through Exa (agent-reach) and OpenAlex
metadata resolution, with manual screening of abstracts. The search covered
2014–2026, with older anchors where the theory is foundational (Afriat 1967;
Manne 1960; Klemperer & Meyer 1989). The emphasis is on papers that change how
we should interpret V26–V34, not on exhaustive coverage.

### 1.3 How to read the mirror tables

Each family has four rows:

- **What it establishes:** the stable result.
- **Closest to us:** the paper a reviewer will cite against us.
- **What we can reuse:** a concrete method or theorem.
- **Novelty risk:** low / medium / high, with the reason.

---

## 2. The project’s claims, with scope

This is the object the literature must be mirrored against. Numbers are from
the committed reports; the scope column is as important as the number.

| ID | Claim | Evidence | Scope | Status |
|---|---|---|---|---|
| V26 | A hand 6/4/2/0 reserve ladder beats the tuned scalar by +1,432 AUD/event | 44,064 intervals, 13 severe episodes, frozen test panel | NSW1, 4-hour battery, reused panel | Valid, not FWER-controlled |
| V26 | Learned critics under-protect | Value-model spread collapses 13,926 → 189 AUD as R goes 0 → 20; slope −652 AUD/MWh | Same panel | Valid, mechanism is reserve substitution |
| V27 | Three-event selection has no rank information | Spearman \(\rho=0.147\), \(p=0.615\); good ladder infeasible under any reweighting | 14-ladder pool | Valid negative result |
| V27 | Independent 2024 block selects 4/4/4/0, +1,522 AUD/event | \(\rho=0.565\), bootstrap positive 82%; 210-ladder check selects 6/6/6/2, +1,269 | Reused test panel | Point estimate; exact ladder not identified |
| V27 | Protect, don’t predict | Perfect regime selection adds only ~300 AUD over always-protecting; classifier AUC 0.083 | 14 test windows | Valid applied result |
| V29 | Duration flips the optimal ladder | 10 MWh: mild −3,489 vs scalar; 20 MWh: +1,269; 40 MWh: +1,490 | NSW1/SA1, 4-hour base | Valid; terminal-value effect |
| V29 | SA1 does not transfer | Ladder-only 4/4/4/0 loses 29,014 vs scalar; rank \(\rho\approx0\) | SA1 | Valid; scalar fallback essential |
| V30 | CABS is a negative result | 24,597 AUD/event vs 57,106 scalar over 41 events; wins 23/41 | NSW1/SA1, frozen panels | Valid negative result |
| V30 | Onsets begin from calm states | 58.8% of 148 unique onsets from zero-severity trailing day; hazard 0.44% vs 8.28% | NSW1 catalog 2021–2025 | Accounting, not a theorem |
| V33 | Exact state-dependent gap for every \(c<5\) | Secant slopes 150 vs 250; numerical boundary at 4.999/5.0 | 3 bands, 3 scenarios, 2 states | Theorem for the reduced LP |
| V33 | Quantitative objective regret 166.67 AUD | Best common concave LP; lower bound \(500/3\) | Reduced LP | Attained; not revenue |
| V33 | Monotone adaptive shields still gap | 3,000/3,000 monotone cells | Random scan | Valid empirical |
| V33/V34 | Fixed reserve ladders show no gap | 2,458 + 419 = 2,877 cells, 0 gaps | Prefix ladders, sampled | Numerical observation, not theorem |
| V34 | Four-band, three-scenario, three-state fixed ladder search | 419 cells, random generating slopes, 0 gaps | Same | Numerical observation |

### 2.1 What the project has not established

- A fixed-ladder absorption theorem or a genuine fixed-ladder counterexample.
- A general \(M/H\) characterization of the adaptive gap.
- That the 166.67 AUD objective gap translates into market revenue.
- That the gap survives the full LP with charging, CVaR, and 20 bands.
- That a minimal-shielding algorithm beats PEAR, robust optimization, or the
  fixed ladder.
- That the December 2026 window confirms any of the selection protocols.

---

## 3. The literature map

```
THEORY SPINE
  Afriat (1967) -> Forges & Minelli (2009) -> Cherchye et al. (2014)
  -> inverse optimization (Chan et al. 2023; Ren et al. 2025)
  -> inverse MPC / IOC (Zhang et al. 2024; Cheng et al. 2026)
  -> inverse constrained RL (Malik et al. 2021; Schlaginhaufen & Kamgarpour 2023)
  -> OUR QUESTION: when is a shielded price-contingent policy inverse-optimal
     for a concave continuation value?

LEARNING SPINE
  Donti et al. (2017) -> Elmachtoub & Grigas (2022) -> Mandi et al. (2024)
  -> PEAR (2026) -> DFL for power systems (Zhang et al. 2025)
  -> DFL for storage (2022–2026)
  -> OUR DIFFERENTIATOR: PEAR is local; the representability gap is global.

CONTROL SPINE
  safe RL shielding (Alshiekh et al. 2018) -> safety filters (Wabersich &
  Zeilinger 2021) -> CBF-QP (Ames et al. 2016) -> constrained MDP
  (Altman 1999; Satija et al. 2020) -> economic MPC -> storage valuation
  -> OUR DIFFERENTIATOR: the shield is economic, not safety; it can add
  policy expressiveness, not only remove unsafe actions.

DECISION SPINE
  SPIBB (Laroche et al. 2019) -> high-confidence OPE (Thomas et al. 2015)
  -> learning to defer (Madras et al. 2018; Mozannar & Sontag 2020)
  -> conformal risk control (Angelopoulos et al. 2024)
  -> OUR NEGATIVE RESULT: the baseline option is not a guarantee when the
  calibration support misses onsets.

APPLICATION SPINE
  supply-function bids -> SoC-dependent bids (Chen & Tong 2022; Zheng et al.
  2023) -> EDCR convexification -> non-concave storage DP with bid-curve
  convexification (Lee & Sun 2026) -> OUR WARNING: convexification can be
  lossy in policy space, not just in computation.
```

---

## 4. Theory spine I: revealed preference and nonlinear budgets

### 4.1 What it establishes

Afriat’s theorem is the foundational result: for **linear** budget sets, a
finite data set is rationalizable by a locally non-satiated utility function if
and only if it satisfies GARP, and this is equivalent to rationalizability by an
increasing, concave, continuous utility. In the linear case, concavity is
therefore **non-testable**: you cannot reject concavity without rejecting
utility maximization.

Forges & Minelli (2009) and Cherchye, Demuynck & De Rock (2014) show that the
equivalence breaks for **nonlinear** budget sets. GARP remains necessary and
sufficient for an increasing utility, but it is no longer sufficient for a
concave utility. Cherchye et al. give a co-convex-hull characterization: a data
set is rationalizable by a quasi-concave utility iff a modified GARP condition
on minimal co-convex hulls holds; for polyhedral budget sets this is a finite
system of linear inequalities.

This is the single most important novelty check for V34. Our shield
\(\mathcal Q_R(E)\) is a nonlinear budget set. The state-dependent cap makes the
budget set nonlinear in a way that does not co-move with energy. V34 is
therefore an **instance** of the known failure of concave rationalizability on
nonlinear budgets. The qualitative phenomenon is not new; the exact minimal
battery-specific certificate and the quantitative regret are.

### 4.2 Closest to us

- **Forges & Minelli (2009), “Afriat’s theorem for general budget sets,”
  J. Economic Theory.** General budget sets; GARP no longer implies concave
  rationalizability.
- **Cherchye, Demuynck & De Rock (2014), “Revealed preference analysis for
  convex rationalizations on nonlinear budget sets,” J. Economic Theory.**
  Necessary and sufficient conditions for quasi-concave rationalization on
  polyhedral budget sets; the co-convex hull is the key object.
- **Chambers, Echenique et al. on translation-invariant and homothetic
  preferences.** Testable implications for budgets that translate or scale.
  This is the right theory for the fixed-ladder conjecture: a fixed prefix
  ladder is a **translation-invariant** budget family.
- **Caradonna & Chambers (2024), “Model-Based Revealed Preference.”** A general
  characterization of rationalizability under invariance axioms, including
  translation invariance, via a closure/acyclicity condition.

### 4.3 Mirror to V26–V34

| Our finding | What revealed preference says | Consequence |
|---|---|---|
| State-dependent absolute cap creates a gap | Nonlinear budgets can break concave rationalizability | We are an instance; do not claim the phenomenon as new. |
| Fixed prefix ladder shows 0 gaps in 2,877 cells | Translation-invariant budgets have special structure; translation invariance is testable but often permissive | The fixed-ladder result is plausible, not accidental. A prefix-ladder theorem is the right target. |
| Gap survives monotone adaptive protection | Monotonicity of the budget correspondence is not enough; the issue is whether the budget family is translation-invariant | This sharpens the distinction: monotone \(\neq\) absorbable. |
| Quantitative 166.67 AUD regret | Inverse optimization has suboptimality losses, but the revealed-preference literature is mostly binary | The quantitative bound is a genuine addition. |

### 4.4 What we can reuse

1. **The co-convex-hull test as an independent certificate.** For a finite set
   of observed bids and shields, build the minimal co-convex hull of each
   budget set and check the modified GARP inequalities. This gives a second,
   economics-native proof of the V34 gap and a diagnostic for new shields.
2. **Translation-invariance axioms for the fixed-ladder theorem.** Model the
   fixed prefix ladder as a family of budget sets that translate with \(E\).
   The Caradonna–Chambers closure condition may yield a direct proof of
   absorbability, or a counterexample if the closure is cyclic.
3. **The linear-programming formulation.** The Cherchye et al. conditions are
   linear in the unknowns for polyhedral budgets; they can be solved with the
   same HiGHS stack as V33/V34.

### 4.5 Novelty risk

**High for the qualitative claim.** A reviewer who knows Afriat/Forges–Minelli
will say: “This is just nonlinear-budget rationalizability.” The response is
not to deny it; it is to say: yes, and we give the first exact minimal
price-contingent battery separation, the first quantitative regret bound, and
the first fixed-versus-adaptive characterization. The paper’s contribution is
the **control-specific structure and the economic magnitude**, not the abstract
possibility.

---

## 5. Theory spine II: inverse optimization, inverse MPC, inverse constrained RL

### 5.1 What it establishes

Inverse optimization (IO) infers objective and/or constraint parameters that
render observed decisions optimal or approximately optimal. The modern survey
is Chan, Mahmood & Zhu (2023, *Operations Research*). The field has moved from
objective-only IO to **constraint/feasible-region IO**:

- **Bertsimas, Gupta & Paschalidis (2014, Math. Programming)** — data-driven
  estimation in equilibrium via inverse optimization.
- **Aswani, Shen & Siddiq (2018, Operations Research)** — inverse optimization
  with noisy data; suboptimality loss.
- **Esfahani, Shafieezadeh-Abadeh, Hanasusanto & Kuhn (2018, Math.
  Programming)** — data-driven IO with imperfect information.
- **Ren, Esfahani & Georghiou (ICML 2025), “Inverse Optimization via Learning
  Feasible Regions.”** Objective-only IO cannot capture discontinuous
  input-decision behavior when the feasible region is state-dependent; they
  learn the feasible region and show it surpasses objective-only methods on
  power-system applications.
- **Papadimitriou et al. (2023), “Constraint Inference in Control Tasks from
  Expert Demonstrations via Inverse Optimization.”** Affine constraint
  recovery from expert trajectories; exact recovery under known active sets,
  KKT-residual minimization otherwise.
- **“Inferring Linear Feasible Regions using Inverse Optimization”** — recovers
  the constraint matrix from multiple observations.
- **“Inverse Optimal Control with Constraint Relaxation” (Rickenbach 2025)** —
  exact penalty functions for IOC with inequality constraints; handles noisy
  demonstrations and wrong active-set assumptions.
- **Zhang et al. (2024, IEEE TII), “Inverse Model Predictive Control.”** Learns
  the MPC cost from trajectories via differentiated Pontryagin conditions.
- **Cheng, Yu, Cao & Xie (2026, IEEE TAC), “Constrained Inverse Model
  Predictive Control for Trajectory Imitation.”** Bilevel IO for LTV MPC with
  state and input constraints; KKT sensitivity and active-set identification.
- **Krstic (2021), “Inverse Optimal Safety Filters.”** Asks whether CBF-QP
  safety filters are optimal over the infinite horizon for some cost; constructs
  families of inverse-optimal safety filters.
- **Malik, Anwar, Aghasi & Ahmed (ICML 2021), “Inverse Constrained
  Reinforcement Learning.”** Learns Markovian constraints from demonstrations.
- **Schlaginhaufen & Kamgarpour (ICML 2023), “Identifiability and
  Generalizability in Constrained Inverse Reinforcement Learning.”** Entropy
  regularization gives identifiability up to potential shaping; safety
  constraints can break it.
- **Yue et al. (ICLR 2025), “Understanding Constraint Inference in
  Safety-Critical Inverse Reinforcement Learning.”** Reward correction has
  lower sample complexity but can fail to guarantee safety; constraints
  transfer better.

### 5.2 Closest to us

The closest papers are **Ren et al. (2025)** and **Cheng et al. (2026)**.

- Ren et al. already show that objective-only IO fails when the feasible region
  is state-dependent, and that learning the feasible region captures behavior
  that objective-only IO cannot. Our V34 is a **minimal, analytically certified
  instance** of exactly this failure, with a quantitative regret. The
  difference is that Ren et al. propose an algorithm; we prove a separation and
  quantify it.
- Cheng et al. solve constrained inverse MPC: given constrained MPC
  demonstrations, learn the cost. Our question is the **inverse of the inverse
  problem**: given a constrained policy, does there exist an *unconstrained*
  concave value that makes it optimal? That is a representability question, not
  a cost-estimation question.
- Krstic’s inverse safety filters are about safety filters being optimal for
  some cost over the infinite horizon. Our shield is an **economic** state
  constraint; the question is whether it is inverse-optimal for a concave
  continuation value. The objects are different, but the phrase “inverse
  optimal” will invite comparison. Cite it and distinguish.

### 5.3 Mirror to V26–V34

| Our finding | Inverse-optimization reading | Consequence |
|---|---|---|
| Two-sided test: shielded feasible, unshielded infeasible | The observed bid is not optimal for any common concave value in the unshielded feasible set | This is an inverse-optimization infeasibility certificate. |
| 166.67 AUD | Minimum suboptimality over all common concave values | This is a quantitative IO loss, not a revenue loss. |
| Fixed ladder 0/2,877 | The fixed ladder's feasible-region parameterization is rich enough to be absorbed by an objective-only model | The fixed ladder is **not** structurally necessary; the critic–shield gap is value accuracy. |
| Adaptive cap 3,000/3,000 | The adaptive feasible region is not absorbable by a concave objective | The adaptive shield is structurally necessary in the reduced model. |
| CABS advantage score | A data-driven IO/selection rule with a baseline option | The baseline option does not fix the support problem. |

### 5.4 What we can reuse

1. **Farkas certificate.** Extract the dual multipliers from the infeasible
   inverse LP. In the V34 example the multipliers are all one; for general
   shields, the certificate identifies which support inequalities conflict.
   This is the basis of the minimal-shielding algorithm (E7).
2. **Suboptimality loss.** Use the Aswani/Chan suboptimality loss to measure
   the distance from the shielded bid to the best unshielded bid for a learned
   value. The 166.67 bound is the exact minimum of this loss for the V34
   example.
3. **Feasible-region learning as a baseline.** Ren et al. (2025) is the natural
   algorithmic baseline for “learn the constraint instead of the value.” If our
   minimal-shielding algorithm beats it on the battery LP, that is a strong
   result; if it does not, we should say so.
4. **Constrained inverse MPC for the full LP.** Cheng et al.’s KKT-sensitivity
   approach can be adapted to the 20-band AEMO bid curve. The full LP has
   charging, efficiency, CVaR, and a 20-band feasible set; the inverse test is
   larger but still a linear program for fixed active sets.

### 5.5 Novelty risk

**Medium-high.** The general inverse problem with state-dependent constraints
is known. Our novelty is the battery-specific minimal separation, the
quantitative bound, and the fixed-versus-adaptive theorem. We should not claim
“inverse optimization for shields” as new; we should claim “an exact
representability theory for price-contingent storage, with a certificate and a
quantitative regret.”

---

## 6. Theory spine III: constraints versus rewards, and expressivity

### 6.1 What it establishes

- **Abel, Dabney, Harutyunyan, Ho, Littman & Precup (NeurIPS 2021), “On the
  Expressivity of Markov Reward.”** There exist tasks (sets of acceptable
  policies, partial orders over policies, partial orders over trajectories)
  that no Markov reward function can capture. They give polynomial-time
  algorithms to construct a reward when one exists and to decide when none
  exists.
- **Skalse & Abate (UAI 2023), “On the limitations of Markovian rewards to
  express multi-objective, risk-sensitive, and modal tasks.”** Scalar Markov
  rewards cannot express most instances of these task classes; necessary and
  sufficient conditions are given.
- **Lindner, Tschiatschek, Hofmann & Krause (ICML 2022), “Learning Constraints
  to Represent Human Preferences.”** Constraints can be a more robust task
  representation than a single reward; the constrained formulation does not
  require tuning a penalty weight.
- **Roy, Girgis, Romoff, Bacon & Pal (ICML 2022), “Direct Behavior
  Specification via Constrained Reinforcement Learning.”** CMDPs are a practical
  behavior-specification language, not only a safety tool.
- **Malik et al. (2021); Schlaginhaufen & Kamgarpour (2023); Yue et al. (2025)**
  — inverse constrained RL; constraints are identifiable/transferable in ways
  that reward corrections are not.

### 6.2 Closest to us

**Abel et al. (2021)** is the closest conceptual neighbor. Their result is
general: Markov reward cannot express all tasks. Our V34 is a **quantitative,
control-specific instance**: a state-dependent price-contingent shield can
implement a bid pair that no concave continuation value can, and the best
concave value loses at least 166.67 AUD at one state.

The difference is the setting and the quantitative object:

- Abel et al. study finite MDPs and policy/trajectory orderings; we study a
  scenario LP with a concave continuation value and a state-dependent feasible
  set.
- Abel et al. give an existence algorithm; we give an exact cap threshold and a
  regret lower bound.
- Abel et al. treat constraints/other formalisms as alternatives; we show a
  specific economic shield that is **not** absorbable by a value function, and
  a fixed ladder that **is**.

### 6.3 Mirror to V26–V34

| Our finding | Expressivity reading | Consequence |
|---|---|---|
| Adaptive shield gap | A constraint can encode a policy no concave value can | This is a battery-specific instance of Abel et al. |
| Fixed ladder 0/2,877 | Some constraints are absorbable by a value function | The interesting question is **which** constraints, not whether constraints in general are more expressive. |
| CABS negative result | Reward/advantage correction can fail where a constraint protects | This mirrors Yue et al. (2025): reward correction has lower sample complexity but weaker safety transfer. |
| V27 “protect, don’t predict” | A constraint (constant protection) is a more robust task specification than a predicted reward/advantage | This is a CMDP/constraint-specification argument, not a new selection algorithm. |

### 6.4 What we can reuse

1. **Frame the shield as a task specification, not a reward.** The paper should
   say: the shield is a constraint language for price-contingent storage; the
   value function is one representation of that language, and it is incomplete.
   This is a stronger framing than “the shield is a regularizer.”
2. **Use the Abel et al. existence test as a sanity check.** For a finite set of
   bids, their algorithm decides whether a Markov reward exists. Our inverse LP
   is the continuous/concave analog; cite it as the conceptual ancestor.
3. **Use constrained RL, not reward shaping, for the full LP.** The CMDP
   formulation (Altman 1999; Satija et al. 2020) is the right home for the
   shield; reward shaping is the wrong home because it cannot represent the
   constraint exactly.

### 6.5 Novelty risk

**High for the abstract claim.** “Constraints can express what rewards cannot”
is established. **Low-medium for the battery-specific quantitative version.**
The paper must lead with the exact separation and the fixed/adaptive principle,
not with the abstract expressivity claim.

---

## 7. Learning spine: decision-focused learning, PEAR, and differentiable optimization

### 7.1 What it establishes

Decision-focused learning (DFL) trains a predictor to optimize downstream
decision quality rather than prediction accuracy.

- **Donti, Amos & Kolter (NeurIPS 2017), “Task-based End-to-end Model Learning
  in Stochastic Optimization.”** The task loss is the downstream objective;
  backprop through the optimization.
- **Elmachtoub & Grigas (2022, Management Science), “Smart Predict, then
  Optimize.”** The SPO+ surrogate and its generalization properties.
- **Mandi, Kotary, Berden, Mulamba, Bucarey, Guns & Fioretto (2024, JAIR),
  “Decision-Focused Learning: Foundations, State of the Art, Benchmark and
  Future Opportunities.”** Taxonomy and benchmark of gradient-based and
  gradient-free DFL.
- **Amos & Kolter (ICML 2017), OptNet; Agrawal, Amos, Barratt, Boyd et al.
  (NeurIPS 2019), cvxpylayers.** Differentiable convex optimization layers.
- **Berthet, Blondel, Teboul & Cuturi (NeurIPS 2020), “Learning with
  Differentiable Perturbed Optimizers.”** Smoothing for discrete decisions.
- **Wilder, Dilkina & Tambe (AAAI 2019), “Melding the Data-Decisions
  Pipeline.”** Decision-focused learning for combinatorial optimization.
- **Lee, Jin & Lee (ICML 2026), “Decision-Focused Learning via Tangent-Space
  Projection of Prediction Error” (PEAR).** Under local stability and active
  constraints, the regret gradient is the prediction error projected onto the
  tangent space of active constraints, scaled by curvature. This is the closest
  generic method to any “decision-margin” idea.
- **Zhang et al. (2025, IEEE TPWRS), “Decision-Focused Learning for Power System
  Decision-Making Under Uncertainty.”** A taxonomy and benchmark for DFL in
  power systems.
- **DFL for storage (2022–2026):** “Electricity Price Prediction for Energy
  Storage System Arbitrage: A Decision-Focused Approach” (2022); “Perturbed
  Decision-Focused Learning for Modeling Strategic Energy Storage” (2025);
  “Decision-Focused Learning for Energy Arbitrage: From Probabilistic
  Forecasting to Risk-Averse Stochastic Optimization” (ACM Sustainability Week
  2026); “A Decision-Focused Predict-then-Bid Framework for Strategic Energy
  Storage.”

### 7.2 Closest to us

**PEAR (2026)** is the closest generic method. It gives a closed-form
tangent-space projection of prediction error, avoiding solver differentiation.
Any claim of the form “project the prediction error onto the decision-relevant
subspace” is already covered.

Our differentiator is **global vs local**:

- PEAR’s projection is local: it uses the active constraints at the observed
  decision and the local curvature. If the active set is stable, the projected
  error can be zero even when the policy is not globally representable by any
  concave value.
- The V34 gap is global: the shielded bid is optimal under the shield, but no
  common concave value can make it optimal unshielded at both states. A local
  gradient at each state can vanish; the inverse LP is still infeasible.
- Therefore, PEAR is a **baseline for the learning step**, not a substitute for
  the representability certificate.

This is a genuine and defensible distinction. It should be tested empirically
(E6): construct a battery LP where PEAR’s projected error is zero at the V34
states but the inverse test is infeasible. If that works, it is a strong
“local vs global” result.

### 7.3 Mirror to V26–V34

| Our finding | DFL reading | Consequence |
|---|---|---|
| V34 gap | The shielded policy is not in the image of the concave-value policy map | A decision-focused loss can fit the decisions locally without representing them globally. |
| 166.67 AUD | Minimum decision loss over the value class | This is a **decision-focused approximation lower bound**. |
| Learned critics under-protect | The value class is misspecified or the training signal is decision-irrelevant | DFL alone will not fix a structural representability gap. |
| V27 selection | The predictor/selector is trained on the wrong support | DFL cannot manufacture missing regimes. |
| CABS | A decision-focused advantage score with a baseline option | The baseline option is not a guarantee; DFL needs support. |

### 7.4 What we can reuse

1. **PEAR as a baseline.** Train a PEAR-style predictor on the battery LP and
   compare its decisions and regret to the inverse-certificate approach.
2. **Differentiable optimization for the full LP.** Use cvxpylayers/OptNet for
   the 20-band AEMO LP with charging and CVaR. The LP is a convex layer; the
   shield is a linear constraint.
3. **SPO+ as a second baseline.** The SPO+ loss is the standard
   predict-then-optimize baseline; it is weaker than PEAR but widely expected.
4. **Decision-focused evaluation.** Report decision regret, not just forecast
   RMSE. The power-system DFL literature (Zhang et al. 2025) already makes this
   point; our contribution is the representability lower bound.

### 7.5 Novelty risk

**High for generic projected-error learning.** Do not claim it. **Low-medium
for “local decision margin vs global representability.”** That distinction is
new and testable.

---

## 8. Control spine I: safe RL, shielding, safety filters, constrained MDP

### 8.1 What it establishes

- **Alshiekh, Bloem, Ehlers, Könighofer, Niekum & Topcu (AAAI 2018), “Safe
  Reinforcement Learning via Shielding.”** A reactive shield monitors actions
  and corrects only those that violate a temporal-logic specification; it
  preserves convergence guarantees under stated conditions.
- **Könighofer, Bloem, Jansen & Junges (CACM 2025), “Shields for Safe
  Reinforcement Learning.”** A modern review of shield synthesis and
  permissiveness.
- **Wabersich & Zeilinger (Automatica 2021), “A predictive safety filter for
  learning-based control of constrained nonlinear dynamical systems.”** A
  predictive filter with a fallback policy; safety during learning and
  deployment.
- **Ames, Xu, Grizzle & Tabuada (IEEE TAC 2016/2017), CBF-QP safety filters;
  Ames et al. (ECC 2019), “Control Barrier Functions: Theory and
  Applications.”** Pointwise minimally invasive safety filters.
- **Achiam, Held, Tamar & Abbeel (ICML 2017), CPO; Tessler, Mankowitz & Mannor
  (ICLR 2019), RCPO; Xu, Liang & Lan (ICML 2021), CRPO.** Constrained policy
  optimization with trust regions / primal-dual methods.
- **Altman (1999), Constrained Markov Decision Processes.** The foundational
  CMDP theory.
- **Satija, Amortila & Pineau (ICML 2020), “Constrained Markov Decision
  Processes via Backward Value Functions.”** Translates cumulative cost
  constraints into state-based constraints; safe policy improvement at every
  step.
- **Oh, Nguyen, Hu & Fisac (IASEAI 2026), “Provably Optimal Reinforcement
  Learning Under Safety Filtering.”** A sufficiently permissive safety filter
  does not degrade asymptotic performance; safety enforcement and performance
  optimization separate.
- **“Realizable Continuous-Space Shields for Safe RL” (2024); “Probabilistic
  Shielding for Safe RL” (2025); “Adaptive Shielding via Parametric Safety
  Proofs” (2025).** The frontier is permissiveness, adaptivity, and
  probabilistic guarantees.

### 8.2 Closest to us

Two papers matter:

1. **Oh et al. (2026), “Provably Optimal RL Under Safety Filtering.”** They
   prove a **positive** result: a sufficiently permissive safety filter does
   not hurt asymptotic optimality. This is the opposite direction from our
   **negative** representability result. The distinction is important:
   - their filter only removes unsafe actions; the filtered MDP still contains
     all safe policies, and the value function is learned on the filtered MDP;
   - our shield imposes an **economic** restriction that is not a safety
     requirement, and the question is whether the restricted policy can be
     represented by a concave value in the **unshielded** problem.
   The two results are compatible: a permissive safety filter preserves
   optimality; an economic shield can add policy expressiveness that a concave
   value cannot represent.
2. **Satija et al. (2020), backward value functions.** They convert cumulative
   cost constraints into state-based constraints and prove safe policy
   improvement. This is the closest CMDP formulation to our shield. The
   difference: their constraints are safety costs; ours are price-contingent
   inventory constraints. Their value function is a cost-to-go, not a concave
   continuation value over energy.

### 8.3 Mirror to V26–V34

| Our finding | Safe-RL reading | Consequence |
|---|---|---|
| Shield can add policy expressiveness | Safety filters are usually analyzed as restrictions, not as policy encoders | Our economic shield is a different object; cite the safety-filter literature but distinguish. |
| Fixed ladder 0/2,877 | The fixed ladder is absorbable; the value function can represent it | The deployed DAB-Net ladder is not structurally necessary. |
| Adaptive cap 3,000/3,000 | The adaptive cap is not absorbable in the reduced model | Adaptive economic shields need a constraint-aware policy class, not only a value function. |
| CABS baseline option fails | A fallback policy is not a guarantee unless the filter is least-restrictive and the support is correct | The scalar fallback is not a safety filter; it is an option with unmodeled onset risk. |
| V26 reserve substitution | The reserve is a robustness margin, like a tube in tube MPC | The reserve trades performance for robustness to value-model error. |

### 8.4 What we can reuse

1. **The “most permissive filter” principle.** For the full LP, compute the
   least-restrictive shield that still guarantees the inventory/reserve
   condition. This is the right notion of minimal structural shielding (E7).
2. **Predictive safety filter / CBF-QP for physical constraints.** The physical
   SOC, power, and efficiency constraints should be handled by a safety filter,
   separate from the economic shield. This separates “hard physics” from
   “economic policy.”
3. **CMDP/backward value functions for the full LP.** The shield is a state
   constraint; the CMDP formulation gives a principled value recursion and a
   safe policy improvement target.
4. **Probabilistic shielding for the onset risk.** The onset hazard is a
   probabilistic safety problem; probabilistic shields (2019/2025) are the
   right formalism for “protect with probability \(1-\delta\).”

### 8.5 Novelty risk

**Medium.** Safe RL treats shields as safety mechanisms; our economic shield is
a different object. The novelty is the **economic representability** question,
not the shield synthesis. Cite the safety-filter literature and distinguish
clearly.

---

## 9. Control spine II: economic MPC, storage valuation, and terminal values

### 9.1 What it establishes

- **Manne (1960), “Linear Programming and Sequential Decisions.”** The LP
  formulation of sequential decisions; the dual gives a value function.
- **de Farias & Van Roy (2003, Operations Research), “The Linear Programming
  Approach to Approximate Dynamic Programming.”** Approximate LP for MDPs;
  the value function is a linear combination of basis functions.
- **Lu, Mehta, Meyn & Neu (ACC 2021; CDC 2023), “Convex Q-Learning.”** A
  convex-analytic dual of Manne’s LP; Q-learning with function approximation.
  The name refers to the convex program, not necessarily to convexity of Q in
  the action.
- **Nascimento & Powell (2013, IEEE TAC), “An Optimal Approximate Dynamic
  Programming Algorithm for Concave, Scalar Storage Problems With Vector-Valued
  Controls.”** Concave storage problems; ADP with vector controls.
- **Jiang & Powell (2015, INFORMS JOC), “Optimal Hour-Ahead Bidding in the
  Real-Time Electricity Market with Battery Storage Using Approximate Dynamic
  Programming.”** ADP for battery bidding.
- **Salas & Powell (2018, INFORMS JOC), “Benchmarking a Scalable Approximate
  Dynamic Programming Algorithm for Stochastic Control of Grid-Level Energy
  Storage.”** Scalable ADP for storage.
- **Lai, Margot & Secomandi (2010, Operations Research), “An Approximate
  Dynamic Programming Approach to Benchmark Practice-Based Heuristics for
  Natural Gas Storage Valuation.”** ADP for merchant storage.
- **Secomandi (2015, Operations Research), “Merchant Commodity Storage Practice
  Revisited.”** Rolling intrinsic and merchant storage valuation.
- **Boogert & de Jong (2008), “Gas Storage Valuation Using a Monte Carlo
  Method.”** LSMC for storage.
- **Jaillet, Ronn & Tompaidis (2004, Management Science), “Valuation of
  Commodity-Based Swing Options.”** Storage as a swing option.
- **Pereira & Pinto (1991, Math. Programming), “Multi-stage stochastic
  optimization applied to energy planning.”** SDDP.
- **Philpott, de Matos & Finardi (2013, Operations Research), “On Solving
  Multistage Stochastic Programs with Coherent Risk Measures.”** Risk-averse
  SDDP.
- **Shapiro, Tekaya, da Costa & Soares (2012, EJOR), “Risk neutral and risk
  averse Stochastic Dual Dynamic Programming.”** Risk-averse SDDP.
- **Shapiro (2012, OR Letters), “Time consistency of dynamic risk measures.”**
  Time-consistent risk.
- **Hohmann, Warrington & Lygeros (2018/2020, EJOR), “A Moment and
  Sum-of-Squares Extension of Dual Dynamic Programming with Application to
  Nonlinear Energy Storage Problems.”** Nonconvex storage; moment/SOS
  extensions.
- **Lee & Sun (2025/2026, IEEE PESGM), “GPU-Accelerated Dynamic Programming for
  Multistage Stochastic Energy Storage Arbitrage.”** DP with non-concave
  payoffs; convexification to produce market-feasible monotonic bid curves.
- **Baltussen, Orrico, Katriniok, Heemels & Krishnamoorthy (CDC 2025), “Value
  Function Approximation for Nonlinear MPC: Learning a Terminal Cost Function
  with a Descent Property.”** Terminal cost learning with a descent condition.
- **Kordabad, Cai & Gros (ECC 2021), “MPC-based Reinforcement Learning for
  Economic Problems with Application to Battery Storage.”** Economic MPC + RL;
  bang-bang structure and homotopy.
- **Kordabad & Gros (2022, Engineering Applications of AI), “Q-learning of the
  storage function in Economic Nonlinear MPC.”** Learned storage function.
- **Locher, Stai & Hug (2025, IEEE TSG), “A Safe Combined Reinforcement Learning
  and Model Predictive Control Scheme for Utility-Level Battery Control.”**
  Learned value in MPC cost; CEM.
- **Alemany (2026), “Terminal energy valuation and end-of-horizon effects in
  battery arbitrage scheduling.”** Terminal value \(\kappa\in\{0,0.85,1\}\) and
  CVaR; the end-of-horizon effect.

### 9.2 Closest to us

Two papers are decisive:

1. **Lee & Sun (2025/2026), GPU-accelerated DP.** They explicitly state the
   standard construction: if \(V_t(s)\) is concave and monotone non-decreasing,
   then the composed value \(U_t(p;s)=V_t(s+F(p))\) is concave, and the bid
   curve \(b(p)=-\partial U_t(p;s)\) is monotone non-decreasing. This is the
   entire value-function-based bid-curve method. Our V34 theorem says: a
   state-dependent shield can make the optimal policy **not** representable by
   any concave \(V_t\); the concave-value bid curve is therefore misspecified.
   Their “convexification procedure” that produces market-feasible monotone bid
   curves is exactly a projection onto the representable class. Our 166.67 AUD
   is a lower bound on the loss from that projection in the minimal example.
   This is the strongest applied bridge in the review.
2. **Alemany (2026), terminal energy valuation.** The V29 duration flip (10 MWh
   mild loses, 20/40 MWh protective wins) is an end-of-horizon/terminal-value
   effect. Their \(\kappa\) ablation and CVaR experiment is the right template:
   rerun the duration sweep with \(\kappa\in\{0,0.85,1\}\) and
   \(\alpha\in\{0.90,0.95,0.99\}\). The result should explain the flip without
   invoking a new mechanism.

### 9.3 Mirror to V26–V34

| Our finding | Economic MPC / storage reading | Consequence |
|---|---|---|
| V34 gap | Value-function-based bid curves assume concavity; the shield can break it | The DP/ADP storage literature is misspecified for adaptive shields. |
| Fixed ladder 0/2,877 | The fixed ladder is likely absorbable; it is compatible with concave ADP | The deployed ladder is not structurally necessary; value accuracy is the issue. |
| V29 duration flip | Terminal value / end-of-horizon effect | The 10 MWh result is local; report \(\kappa\) and CVaR. |
| V26 reserve substitution | The reserve is a robustness margin | The reserve and the value function are substitutes; the reserve can dominate. |
| V24 substitution theorem | One-step KKT mechanism | The reserve shadow price is the price of robustness. |
| V30 onset | The terminal value cannot see an onset that starts from calm | The scalar reserve is insurance; the value function is not. |

### 9.4 What we can reuse

1. **Concave ADP / SDDP as baselines.** The value-function-based storage
   literature is the natural baseline. If the adaptive shield beats concave
   ADP on the full LP, that is the economic result; if it does not, the gap is
   not economically important.
2. **Terminal value \(\kappa\) and CVaR ablation.** Reuse Alemany’s design for
   the V29 duration sweep.
3. **GPU DP for the full LP.** Lee & Sun’s tensor DP can handle the 20-band
   bid curve and non-concave payoffs; it is the right computational backbone
   for the economic valuation.
4. **Rolling intrinsic / LSMC / SDDP.** Use at least two storage-valuation
   baselines (rolling intrinsic and SDDP/ADP) so the result is not an artifact
   of one value-function method.
5. **Descent-condition terminal cost.** Baltussen et al. (2025) give a way to
   learn a terminal cost with a descent property; this is a principled fix for
   the learned-critic under-protection in V26.

### 9.5 Novelty risk

**Medium.** The storage valuation literature is mature; the representability
question is new. The applied contribution is strong if the full-LP economic
valuation shows a real revenue gap. Without it, the 166.67 AUD is a toy.

---

## 10. Control spine III: risk, robustness, and scenario optimization

### 10.1 What it establishes

- **Iyengar (2005, Math. of OR), “Robust Dynamic Programming.”** Robust MDPs
  with rectangular ambiguity; dynamic programming is tractable.
- **Chow & Ghavamzadeh (2014), “Algorithms for CVaR Optimization in MDPs”;
  Chow, Ghavamzadeh, Janson & Pavone (2018), “Risk-Constrained Reinforcement
  Learning with Percentile Risk Criteria.”** CVaR and percentile risk in MDPs.
- **Haskell & Jain (2015, SIAM J. Control & Optimization), “A Convex Analytic
  Approach to Risk-Aware Markov Decision Processes.”** Convex analytic
  formulation.
- **Mohajerin Esfahani & Kuhn (2019, Math. Programming), “Data-driven
  distributionally robust optimization using the Wasserstein metric.”**
  Tractability and performance guarantees.
- **Campi & Garatti (2017, Math. Programming), “Wait-and-judge scenario
  optimization.”** Confidence bounds as a function of the number of support
  constraints.
- **Long, Sim & Zhou (2022, Operations Research), “Robust Satisficing.”** Choose
  the decision that satisfies a target under the worst-case ambiguity, rather
  than maximizing expected value.
- **Pichler, Liu & Shapiro (2021, Operations Research), “Risk-Averse Stochastic
  Programming: Time Consistency and Optimal Stopping.”** Time-consistent risk.
- **Shapiro (2012), “Time consistency of dynamic risk measures.”** The
  time-consistency caveat for multi-period CVaR.
- **“Dynamic Programming-Compatible Uncertainty Sets in Robust MDPs” (2026,
  Math. of OR); “Robust MDPs with k-Rectangular Uncertainty” (2016).** The
  frontier of tractable robust MDPs.

### 10.2 Closest to us

**Robust satisficing (Long, Sim & Zhou 2022)** is the closest decision-theoretic
match to V27’s “protect, don’t predict.” The result is not “predict the tail”;
it is “choose the protective shield that satisfies a worst-case revenue target
under an ambiguity set.” That is a robust satisficing problem. The V27
normalized mean+min rule is a crude version; a proper robust satisficing
formulation would predeclare a target \(\tau\) and an ambiguity set, then choose
the ladder that maximizes the worst-case normalized revenue subject to
\(\text{worst-case} \ge \tau\). This is a stronger, more defensible selection
protocol than the current heuristics.

**Scenario optimization (Campi & Garatti)** is the right way to report the V27
selection confidence. The “wait-and-judge” bound depends on the number of
support constraints, not on a naive p-value. At n=3 events, the bound will be
wide; that is the honest result.

### 10.3 Mirror to V26–V34

| Our finding | Risk/robust reading | Consequence |
|---|---|---|
| V27 three-event selection has no rank information | Small-sample policy selection; the bound is vacuous | Report scenario-optimization confidence, not naive p-values. |
| V27 normalized mean+min selects 4/4/4/0 | A robust satisficing rule with a particular ambiguity set | Re-formulate as robust satisficing; compare. |
| V29 SA1 scalar dominates | The ambiguity set must include region/regime shift | The scalar is the robust fallback; the ladder is not. |
| V30 onset share 58.8% | The ambiguity set must include zero-severity onsets | Trailing-history ambiguity sets are too narrow. |
| V34 166.67 gap | Deterministic objective regret, not a risk measure | Value the gap under CVaR/DRO separately. |

### 10.4 What we can reuse

1. **Robust satisficing for shield selection (E8).** Predeclare a target and an
   ambiguity set over event distributions; choose the ladder that maximizes
   worst-case normalized revenue subject to the target. Compare to mean+min,
   CVaR, minimax regret.
2. **Scenario optimization wait-and-judge for confidence.** Report the
   probability of violation as a function of the number of support constraints.
3. **CVaR/DRO for the full LP.** The 166.67 objective gap may look different
   under CVaR; the economic valuation must report mean, CVaR, and worst event.
4. **Time-consistent risk for multi-period.** If the shield is applied over a
   horizon, use a time-consistent risk measure; do not use a static CVaR at
   each step and assume it is dynamically consistent.

### 10.5 Novelty risk

**Low-medium.** The tools are standard; the application to shield selection is
new. Do not claim a new risk measure.

---

## 11. Decision spine: safe policy improvement, off-policy evaluation, deferral, conformal

### 11.1 What it establishes

- **Thomas, Theocharous & Ghavamzadeh (AAAI 2015), “High-Confidence Off-Policy
  Evaluation”; (ICML 2015), “High Confidence Policy Improvement.”**
  High-confidence lower bounds on policy performance.
- **Laroche, Trichelair & Tachet des Combes (ICML 2019), “Safe Policy
  Improvement with Baseline Bootstrapping” (SPIBB).** A high-confidence lower
  bound relative to the behavior policy, with baseline bootstrapping for
  unsupported actions.
- **“Safe Evaluation For Offline Learning: Are We Ready To Deploy?” (2022).**
  The gap between off-policy evaluation and deployment safety.
- **Madras, Pitassi & Zemel (NeurIPS 2018), “Learning to Defer.”** A model can
  defer to an expert; the joint system is optimized.
- **Mozannar & Sontag (ICML 2020), “Consistent Estimators for Learning to Defer
  to an Expert.”** Consistent deferral estimators.
- **“Who Should Predict? Exact Algorithms For Learning to Defer to Humans”
  (AISTATS 2023).** Exact algorithms for deferral.
- **Geifman & El-Yaniv (NeurIPS 2017), “Selective Classification for Deep
  Neural Networks.”** Reject option.
- **Angelopoulos, Bates, Fisch, Lei & Schuster (ICLR 2024), “Conformal Risk
  Control.”** Distribution-free control of the expected value of a monotone
  loss, with extensions to distribution shift.
- **“Conformal prediction: a gentle introduction” (2023).** The standard
  reference.

### 11.2 Closest to us

**CABS is a learning-to-defer / SPIBB-style rule.** It compares a candidate
shield to a scalar baseline on trailing scenarios and defers to the baseline
when the estimated advantage is not positive. The failure is not that the
deferral rule is badly tuned; it is that the **support** is wrong:

- SPIBB’s lower bound is relative to the behavior policy and requires the
  candidate’s actions to be supported by the data. At onsets, the candidate’s
  advantage is not identified from trailing calm data.
- Learning-to-defer assumes the expert’s performance is observable/learnable.
  The scalar’s counterfactual performance at an onset is not observable from
  the calm history.
- Conformal risk control requires exchangeability. The onset regime is a
  distribution shift; the calibration set does not cover it.
- Therefore, the baseline option is not a guarantee. CABS loses 32,509
  AUD/event on average against the scalar it could have kept. This is a
  **support failure**, not a variance failure.

### 11.3 Mirror to V26–V34

| Our finding | SPIBB/deferral reading | Consequence |
|---|---|---|
| CABS loses 32,509 AUD/event | The lower bound is vacuous at onsets; the deferral rule is unsupported | The baseline option is not a safety guarantee. |
| 58.8% of onsets from zero-severity | The calibration distribution misses the onset regime | Conformal risk control cannot certify the fallback. |
| V27 exact LP: good ladder infeasible under any reweighting | The support, not the sample size, is binding | More resampling of the same events cannot fix identification. |
| V27 “protect, don’t predict” | The robust decision is to keep the protective constraint | This is a satisficing/deferral result, not a prediction result. |
| V26 learned critics under-protect | The value function is unsupported in the severe region | The hand shield is a support-robust fallback. |

### 11.4 What we can reuse

1. **SPIBB lower bound as a diagnostic (E9).** Compute the high-confidence
   lower bound on the CABS advantage at onsets; show it is vacuous. This turns
   the negative result into a principled statement.
2. **Conformal risk control for calm regimes.** Use it where exchangeability is
   plausible; do not use it at onsets.
3. **Learning-to-defer formulation.** Model CABS as a deferral rule with an
   expert (the scalar); the failure is an expert-performance estimation
   failure.
4. **Selective classification / reject option.** The shield choice is a
   selective decision: protect, or defer to the scalar. The reject option is
   only as good as the expert estimate.

### 11.5 Novelty risk

**Low for the method.** The negative result is useful and well-supported, but
it is not a new algorithm. It should be a supporting section, not the headline.

---

## 12. Application spine I: price-contingent bids, SoC-dependent bids, and market power

### 12.1 What it establishes

- **Klemperer & Meyer (1989, Econometrica), “Supply Function Equilibria in
  Oligopoly under Uncertainty.”** Supply-function equilibrium; bid curves are
  strategic objects.
- **“The supply function equilibrium and its policy implications for wholesale
  electricity auctions” (2010).** Policy implications for bid formats.
- **Ausubel & Cramton, “Multi-unit auctions.”** Multi-unit auction theory.
- **“Implications of Bid Structures on the Offering Strategies of Merchant
  Energy Storage Systems” (2019).** Bid structure matters for storage.
- **Chen & Tong (Allerton 2022), “Wholesale Market Participation of Storage
  with State-of-Charge Dependent Bids.”** SoC-dependent bids create a
  non-convex multi-interval dispatch; the EDCR condition convexifies it to an
  LP and supports individual rationality.
- **Zheng, Qin, Wu, Murtaugh & Xu (2023, IEEE TEMPR), “Energy Storage
  State-of-Charge Market Model.”** SoC-segment bids; 10–56% profit improvement
  in the price-taker case.
- **“Multi-Interval Energy-Reserve Co-Optimization with SoC-Dependent Bids from
  Battery Storage” (2024).** Robust co-optimization; 28–150% profit increase.
- **Li, Chen & Tong (2023/2024), “Convexifying Regulation Market Clearing of
  State-of-Charge Dependent Bid.”** A simple restriction convexifies the
  clearing; 12.32–77.38% profit increase over SoC-independent bids.
- **Wu, Xu & Anderson (CDC 2024), “Market Power and Withholding Behavior of
  Energy Storage Units.”** Price-maker storage; strategic withholding.
- **“Shared Bidding Algorithms and Competition: Evidence from Electricity
  Markets” (2026).** Common bidding algorithms can soften competition; the
  conduct test is relevant to NEM.
- **“Forecast-limited dispatch, ancillary-service price response and the
  merchant risk of 1–8 hour batteries in Australia’s NEM” (Elliot 2026).**
  Perfect-foresight capture 41–49% at 1 h, 72–82% at 8 h; operating batteries
  35–43%; forecast error explains about three-quarters of the shortfall.

### 12.2 Closest to us

**Chen & Tong (2022) and Zheng et al. (2023)** are the closest applied
neighbors. They show that **state-dependent bids** improve profits (10–150%)
but create **computational non-convexity**; the EDCR condition convexifies the
market clearing. Our result is a different kind of non-convexity:

- Their non-convexity is in the **market-clearing problem**; a restriction on
  the bid format (EDCR) makes it an LP.
- Our non-convexity is in the **policy representation**; even if the market
  clearing is an LP, the optimal bid may not be representable by a concave
  continuation value. Convexifying the clearing does not fix the
  representability gap.
- This is a novel distinction and a strong applied hook: the SoC-dependent bid
  literature solves the computational problem; we identify a representational
  problem that remains.

**Lee & Sun (2025/2026)** is the other close neighbor: their DP bid-curve
construction assumes a concave value; our theorem says the assumption can fail
under an adaptive shield. Their convexification procedure is a projection onto
the representable class; our 166.67 bound is the loss from that projection in
the minimal example. This is the most direct empirical test (E12).

### 12.3 Mirror to V26–V34

| Our finding | Price-contingent bid reading | Consequence |
|---|---|---|
| V34 gap | State-dependent bids can be non-representable even when clearing is convex | A new non-convexity, distinct from EDCR. |
| Fixed ladder 0/2,877 | A fixed reserve ladder is a translation-invariant bid restriction; it is likely absorbable | The fixed ladder is compatible with value-based bidding. |
| Adaptive cap 3,000/3,000 | An absolute state-dependent cap is not translation-invariant | It requires a constraint-aware bid curve. |
| V22/V24 continuous ladder | The continuous reserve curve is a monotone bid restriction | It is a practical compromise between fixed and fully adaptive. |
| V30 CABS | The advantage score is a bid selector, not a bid curve | The baseline option is not a guarantee. |
| DAB-Net 20-band curve | A rich bid curve may absorb some of the gap | Test the 20-band persistence (E1). |

### 12.4 What we can reuse

1. **EDCR / SoC-dependent bid formulation (E12).** Compare the fixed ladder to
   an EDCR SoC-dependent bid on the full LP. Measure revenue and clearing
   convexity.
2. **Bid-structure experiments.** The 2019 bid-structure paper and the 2023
   SoC-segment model give practical bid formats; use them as baselines.
3. **Market-power extension.** Wu et al. (2024) and the shared-bidding paper
   are the right references for a price-maker extension. The current project
   assumes a price-taker; say so explicitly.
4. **AEMO forecast-limited capture benchmarks.** Elliot (2026) gives external
   capture rates (35–43% of perfect foresight) that contextualize our project’s
   capture numbers. Use them to avoid overclaiming.

### 12.5 Novelty risk

**Medium.** The applied SoC-dependent bid literature is active and close. The
representability angle is new; the bid-format engineering is not. The paper
must cite Chen & Tong, Zheng et al., and Lee & Sun, and distinguish
computational from representational non-convexity.

---

## 13. Application spine II: battery RL, degradation, and NEM evidence

### 13.1 What it establishes

- **DRL battery bidding (2024–2026):** LSTM+PPO for BESS arbitrage (2025);
  DRL + time-series forecasting (2024); DRL for day-ahead storage arbitrage;
  temporal-aware DRL for energy and contingency reserve markets (2024).
- **MPC-RL hybrids:** Kordabad et al. (ECC 2021); Kordabad & Gros (2022);
  Locher, Stai & Hug (2025); hierarchical MPC-RL for multi-timescale battery
  systems (2026).
- **Degradation-aware optimization:** “Ageing and Efficiency Aware Battery
  Dispatch for Arbitrage Markets Using MILP” (2019); “Energy arbitrage
  optimization of lithium-ion battery considering short-term revenue and
  long-term battery life loss” (2022); “Improving optimal control of
  grid-connected lithium-ion batteries through more accurate battery and
  degradation modelling” (2018).
- **Risk-aware battery arbitrage:** quantile-based forecast-error adjustment
  (Applied Energy 2026); mean-CVaR BESS multi-market bidding (2026); conformal
  uncertainty quantification for risk-averse storage arbitrage (2024/2025);
  online storage arbitrage under imperfect predictions (e-Energy 2026).
- **NEM evidence:** forecast-limited dispatch (Elliot 2026); shared bidding
  algorithms (2026); market power and withholding (2024).
- **GPU DP for storage (2025/2026).** Non-concave payoffs; convexified bid
  curves.

### 13.2 Closest to us

**The risk-aware battery arbitrage paper (Imannezhad et al., Applied Energy
2026)** is the closest applied neighbor to our shield. It uses a **small
state-of-charge reserve** plus a real-time dispatch layer to improve capture
from ~55% to 60–61% of perfect foresight and reduce CVaR 5 losses by ~3% on 12
AEMO days. This is essentially a reserve-based shield with a risk layer. Our
V34 theorem explains **why** the reserve is needed and **when** it cannot be
represented by a value function. The paper does not ask the representability
question; it is an empirical risk-layer study. We can cite it as the applied
motivation and as a baseline.

**DAB-Net** is our own neuro-symbolic 20-band bid curve. The literature’s DRL
and MPC-RL baselines are the natural comparisons. The 20-band curve is a much
richer policy class than the 3-band V34 example; the gap may shrink. This is the
key scope caveat.

### 13.3 Mirror to V26–V34

| Our finding | Battery RL reading | Consequence |
|---|---|---|
| V26 learned critics under-protect | Value-based DRL often under-protects in severe tails | The hand shield is a robust fallback; DRL is not a safety guarantee. |
| V27 protect, don’t predict | DRL forecast/regime selection is fragile | The protective level, not the exact ladder, is the robust decision. |
| V29 duration flip | Terminal value / degradation / horizon effects | Report \(\kappa\), CVaR, and degradation. |
| V30 CABS | Advantage-based selection fails at onsets | The baseline option is not a guarantee. |
| V34 gap | 20-band DAB-Net may or may not be affected | Test the 20-band persistence. |
| V22/V24 continuous shield | Monotone reserve curve is a practical compromise | It is a good baseline for the minimal-shielding algorithm. |

### 13.4 What we can reuse

1. **DRL/PPO/SAC baselines.** Use at least one deep RL baseline (PPO or SAC)
   with action projection, as in the existing `rl_benchmark`.
2. **Degradation-aware objective.** Add a cycle-cost term; report cycles and
   degradation, not only revenue.
3. **Risk-aware dispatch layer.** The quantile-based reserve layer is a close
   applied baseline; compare it to the fixed ladder and the adaptive cap.
4. **AEMO capture benchmarks.** Use Elliot (2026) for external validity.
5. **GPU DP.** Use Lee & Sun’s tensor DP for the 20-band full LP if the
   scenario count is large.

### 13.5 Novelty risk

**Medium.** The applied battery RL literature is crowded. The structural
representability result is the differentiator; the DRL baseline is table
stakes. Do not claim a new DRL architecture.

---

## 14. Application spine III: online algorithms with predictions and competitive storage

### 14.1 What it establishes

- **Mitzenmacher & Vassilvitskii (2022, CACM), “Algorithms with predictions.”**
  Consistency-robustness framework; predictions can improve average performance
  without sacrificing worst-case guarantees.
- **Lykouris & Vassilvitskii (2021, JACM), “Competitive caching with machine
  learned advice.”** A canonical learning-augmented algorithm.
- **Chau, Zhang & Chen (2016, IEEE TSG), “Cost Minimizing Online Algorithms for
  Energy Storage Management With Worst-Case Guarantee.”** Threshold-based
  online storage with a competitive ratio.
- **“Online Energy Storage Arbitrage under Imperfect Predictions: A Conformal
  Risk-Aware Approach” (e-Energy 2026).** Conformal risk-aware online storage.
- **“Robust and learning-augmented algorithms for degradation-aware battery
  optimization” (2026).** Degradation-aware learning-augmented algorithms.
- **“Competitive prediction-aware online algorithms for energy generation
  scheduling in microgrids” (e-Energy 2022).** Prediction-aware competitive
  algorithms.
- **“Online Search with Predictions: Pareto-optimal Algorithm and its
  Applications in Energy Markets.”** Pareto-optimal prediction-aware search.

### 14.2 Closest to us

The V27 “protect, don’t predict” result is a **consistency-robustness** result
in disguise:

- The scalar is the robust algorithm with a worst-case guarantee.
- The shield is the prediction-dependent improvement.
- The V27 finding is that the **level** decision (protect vs not) is robust and
  identifiable, while the exact ladder is not. This is a coarse
  consistency-robustness trade-off: the robust decision is the protection
  level, not the exact bid.
- The online algorithms literature gives the right language: competitive ratio,
  consistency, robustness. It also explains why a prediction-dependent exact
  ladder can fail: the prediction error is in the regime, not in the level.

### 14.3 Mirror to V26–V34

| Our finding | Online/predictions reading | Consequence |
|---|---|---|
| V27 protect, don’t predict | Robust level, prediction-dependent exact ladder | Frame as consistency-robustness. |
| V29 SA1 scalar dominates | The robust algorithm is region-specific | The competitive ratio must be region-conditioned. |
| V30 CABS | The prediction (advantage) is unreliable at onsets | The robust fallback is the scalar; the prediction is not a guarantee. |
| V34 gap | The shield is a constraint, not a prediction | The online literature does not directly address representability. |

### 14.4 What we can reuse

1. **Competitive ratio for the scalar.** Use Chau et al. (2016) to give a
   worst-case guarantee for the scalar baseline. This is a stronger statement
   than “the scalar is a fallback.”
2. **Consistency-robustness evaluation.** Report the shield’s performance under
   perfect prediction, imperfect prediction, and adversarial prediction. The
   V27 panels can be re-used for this.
3. **Conformal risk-aware online storage.** Use the e-Energy 2026 method as a
   risk-aware baseline.
4. **Prediction-aware algorithm design.** If the exact ladder is not
   identifiable, design an algorithm that uses the prediction only to choose
   the protection level, not the exact ladder.

### 14.5 Novelty risk

**Low-medium.** The framework is standard; the application to shield selection
is new. It is a good supporting section, not the headline.

---

## 15. Theory tool: discrete convex analysis, polymatroids, and gross substitutes

### 15.1 What it establishes

- **Murota, Discrete Convex Analysis (SIAM 2003); Murota & Shioura (2016),
  “Discrete convex analysis: a tool for economics and game theory.”**
  M-concavity, M\(^\natural\)-concavity, gross substitutes, and their
  equivalence.
- **Kelso & Crawford (1982, Econometrica), “Job matching, coalition formation,
  and gross substitutes.”** Gross substitutes condition.
- **Gul & Stacchetti (1999, JET), “Walrasian equilibrium with gross
  substitutes.”** Equilibrium existence.
- **Polymatroid resource allocation (1996); “Greedy Algorithms make Efficient
  Mechanisms” (2015).** Greedy optimality on polymatroids.

### 15.2 Closest to us

A fixed prefix reserve ladder defines a **polymatroid** in the cumulative
discharge variables: \(s_k\le E-R_k\), \(s_k\) nondecreasing, \(s_B\le qmax\).
The feasible set is a polymatroid; the concave value function is a separable
concave function of the post-energy. Polymatroid greedy theory may give a
general proof of the fixed-ladder absorption theorem:

- The cumulative constraints are a polymatroid rank function.
- The value function is concave in the post-energy.
- The optimal policy may be a greedy selection on the polymatroid, which is
  representable by a concave value with the right marginal values.

The adaptive absolute cap \(q_1+q_2\le c\) is **not** a prefix constraint; it
does not define a polymatroid in the cumulative variables. This is a precise
combinatorial distinction between the fixed and adaptive shields.

### 15.3 What we can reuse

1. **Polymatroid formulation of the fixed ladder.** Prove that the prefix
   ladder is a polymatroid; use greedy optimality to construct the absorbing
   value function.
2. **M-concavity as a discrete version.** If the energy state is discretized,
   the value function is M-concave; the fixed ladder preserves M-concavity,
   the adaptive cap may not.
3. **Gross substitutes for the bid curve.** The bid curve is a supply function;
   gross substitutes is the right condition for stable pricing. The fixed
   ladder may satisfy it; the adaptive cap may not.

### 15.4 Novelty risk

**Low as a tool; high as a theorem if it works.** This is the most promising
path to a general fixed-ladder theorem. It is worth a dedicated theory
iteration.

---

## 16. Synthesis: the state-invariant reserve-level principle

This is the intellectual core of the review. It explains both the positive and
negative results and gives the next theorem.

### 16.1 The principle

Let \(q^R(E)\) be a shielded bid, generated by a concave \(V_0\) under
\(\mathcal Q_R(E)\). The inverse problem asks whether there is a concave \(V\)
such that \(q^R(E)\) is optimal in the unshielded set \(\mathcal Q_0(E)\). The
KKT/support inequalities of the inverse problem involve the **post-energy
levels**

\[
E'_s(q)=E-\sum_b M_{sb}q_b .
\]

The key question is: **do the binding shield constraints pin these post-energy
levels to a state-invariant set?**

- **Fixed prefix ladder** \(s_k\le E-R_k\). When the prefix constraint \(k\)
  binds, \(s_k=E-R_k\), so the post-energy after the first \(k\) bands is
  \(E-s_k=R_k\). The levels are the fixed reserves \(R_k\), **independent of
  \(E\)**. The inverse problem reduces to a finite system of slope inequalities
  at the fixed levels \(R_k\). The same \(V\) can satisfy all states if the
  required slopes are consistent with concavity on \(\{R_k\}\).
- **Adaptive absolute cap** \(q_1+q_2\le c\). When the cap binds, the
  post-energy in the scenario that clears both bands is \(E-c\), which **moves
  with \(E\)**. In the V34 example, the high state is \(E=15\), the level is
  \(15-c\), and the low state's level is 6. The required slopes over \([1,6]\)
  and \([10,15-c]\) conflict with concavity. The cap is not
  translation-invariant; it does not co-move with energy.

### 16.2 The theorem program

**Conjecture (fixed prefix ladder absorption).** For a fixed prefix reserve
ladder \(s_k\le E-R_k\) with \(R_1\ge\cdots\ge R_B\ge0\), and a finite set of
states with the same market context, every shielded policy generated by a
common concave value is value-representable.

**Proof strategy.**

1. Write the shield in cumulative variables \(s_k=\sum_{b\le k}q_b\). The
   feasible set is a polymatroid.
2. At a shielded optimum, complementary slackness gives \(s_k=E-R_k\) for
   binding prefixes. Hence the post-energy after prefix \(k\) is \(R_k\),
   independent of \(E\).
3. The KKT conditions of the shielded problem are linear in the marginal values
   \(V'(R_k)\) and the multipliers \(\lambda_k\). The multipliers are
   nonnegative and ordered because the prices are ordered.
4. Solve the finite system for \(V'(R_k)\). Show that the solution is
   nonincreasing in \(R_k\) (concavity) using \(R_1\ge\cdots\ge R_B\) and the
   price order.
5. Extend \(V\) between the reserve levels by linear interpolation; the
   resulting \(V\) is concave and rationalizes all states.

The delicate step is 4: the active set can change with \(E\), so the system of
slope inequalities may be overdetermined. The numerical 0/2,877 result says it
is consistent in the sampled class. A proof must show that the overdetermined
system is always feasible for a prefix ladder, or find the condition under
which it is not.

**Counterexample program (adaptive cap).** The V34 theorem is the base case.
Generalize to \(B\) bands and \(S\) scenarios: choose a high state \(E_H\), an
absolute cap \(q_1+\cdots+q_k\le c\), and a target that requires a high
post-energy slope at \(E_H-c\) while the low state requires a lower slope at a
lower level. The gap persists as long as the cap's post-energy level moves with
\(E\) and the price order creates the slope conflict.

### 16.3 The 20-band caveat

The principle is independent of the number of bands, but the **consistency
condition** may become easier to satisfy with more bands. A 20-band bid curve
has more degrees of freedom; the adaptive cap may be approximable even if it is
not exactly representable. The V34 theorem is a **minimal existence proof**,
not a statement about DAB-Net. The 20-band persistence experiment (E1) is
therefore the #1 scope test.

If the gap persists at 20 bands, the DAB-Net relevance is strong. If it
vanishes, the correct claim is: “adaptive shields can be non-representable in
minimal models, but the deployed 20-band curve is rich enough to absorb the
gap.” That is still a useful negative/structural result, but it changes the
paper’s framing.

### 16.4 A representability table

| Shield | Binding post-energy levels | State-invariant? | Evidence | Expected verdict |
|---|---|---|---|---|
| Fixed prefix ladder \(s_k\le E-R_k\) | \(R_k\) | Yes | 0/2,877 | Absorbable; theorem candidate |
| Fixed feasible set (same set at all states) | Depends on target, not \(E\) | Yes (state-invariant) | 0/5,000 | Absorbable |
| Monotone adaptive \(d(E)\) | \(E-d(E)\) | No (moves with \(E\)) | 3,000/3,000 gaps | Not absorbable in general |
| Nonmonotone adaptive | \(E-d(E)\) | No | 3,000/3,000 gaps | Not absorbable |
| Absolute cap \(q_1+q_2\le c\) | \(E-c\) | No | Exact \(c<5\) theorem | Not absorbable |
| 20-band adaptive cap | \(E-c\) (many bands) | No | Open | Test E1 |

---

## 17. Novelty audit

| Candidate claim | Closest prior work | Overlap | Remaining novelty | Risk | Recommendation |
|---|---|---|---|---|---|
| State-dependent shields can implement policies no concave value can | Forges & Minelli 2009; Cherchye et al. 2014; Abel et al. 2021 | High (qualitative) | Exact minimal battery separation; \(c<5\); 166.67 bound | Medium | Lead with the exact theorem, not the qualitative claim |
| Fixed reserve ladders are absorbable | Translation-invariant revealed preference; no direct control theorem | Low | Prefix-ladder theorem/conjecture; 2,877 cells; state-invariant reserve-level principle | Low-medium | Prove it; this is the practical result |
| Adaptive vs fixed distinction | SoC-dependent bids (Chen & Tong 2022; Zheng et al. 2023); nonlinear budgets | Medium | Representability lens; computational vs representational non-convexity | Medium | Strong applied hook |
| 166.67 AUD objective regret | IO suboptimality loss (Aswani et al. 2018; Chan et al. 2023) | Medium | Exact attainment for the minimal battery LP; not revenue | Low | Report as objective regret; then value it |
| CABS advantage-scored controller | SPIBB; learning to defer; conformal risk control | High (method) | Negative result + onset mechanism (58.8% zero-severity) | Low | Supporting section, not headline |
| Protect, don’t predict | Robust satisficing; online algorithms with predictions | Medium | AEMO identification result; exact ladder not identified | Medium | Frame as robust satisficing |
| Minimal structural shielding algorithm | Ren et al. 2025; safe RL filters | Medium | Certificate-driven constraint addition; not yet implemented | High potential | Implement and benchmark |
| Learned critics under-protect | ADP storage; MPC-RL | Medium | V24 substitution theorem + empirical quantification | Low-medium | Supporting mechanism |
| 20-band DAB-Net | Differentiable market clearing; SoC-dependent bids | Medium | Neuro-symbolic bid curve + real AEMO; gap persistence unknown | Medium | Test E1 before claiming relevance |

### 17.1 The verdict

The defensible paper is:

> **A representability theory for price-contingent storage: exact separation,
> fixed-versus-adaptive structure, quantitative regret, and economic value.**

The qualitative “constraints are more expressive than values” is the framing,
not the contribution. The contribution is the **exact, minimal, quantitative,
battery-specific** version and the **fixed/adaptive principle**, plus the
economic valuation and the algorithm.

The CABS and V27 results are **supporting evidence**: they show that the
baseline option is not a guarantee and that the exact ladder is not identified.
They should not be the headline.

---

## 18. Reuse plan: fourteen experiments

Priorities: P0 = needed for the paper; P1 = strengthens; P2 = supporting;
P3 = future work.

### E1. 20-band adaptive gap (P0)

**Question.** Does the state-dependent gap survive a 20-band bid curve?

**Method.** Extend the V33/V34 counterexample to \(B\in\{4,5,10,20\}\) bands,
\(S\in\{3,5,10\}\) scenarios, 2–3 states. Use random price grids and the
absolute cap \(q_1+\cdots+q_k\le c\). Solve the two-sided inverse LP and the
quantitative regret LP.

**Metric.** Gap rate; best max objective regret.

**Expected.** The gap persists if the cap pins post-energy to \(E-c\); the
regret may shrink as \(B\) grows. If the gap vanishes at \(B=20\), DAB-Net
relevance is limited.

**Why it matters.** This is the #1 scope test. It decides whether the paper is
about the deployed controller or a minimal model.

### E2. Fixed prefix ladder theorem (P0)

**Question.** Prove the fixed prefix ladder absorption conjecture.

**Method.** Cumulative variables; polymatroid; complementary slackness; KKT
slope system at \(R_k\); concavity check. Numerical: 5-band/4-state prefix
ladders, 10,000 cells.

**Metric.** Proof; 0 gaps in the numerical scan.

**Expected.** The theorem holds for prefix ladders. The proof may require a
condition on the active-set changes.

**Why it matters.** This is the practical result: the deployed fixed ladder is
not structurally necessary.

### E3. Fixed ladder with general \(H\) (P1)

**Question.** Does the fixed-ladder conjecture survive non-prefix \(H\)?

**Method.** Random lower-triangular \(H\), 4–5 bands, 4 states; search for a
gap. If a gap appears, identify the structure.

**Metric.** Gap rate; first counterexample.

**Expected.** Prefix ladders are absorbable; general \(H\) may have gaps.

**Why it matters.** The conjecture is stated for a fixed ladder, not only a
prefix ladder. The scope matters.

### E4. Full LP with charging and CVaR (P0)

**Question.** Does the gap survive the full battery LP?

**Method.** Add charging, efficiency, CVaR, and the 20-band AEMO bid curve.
Re-run the inverse test on the V34 example embedded in the full LP.

**Metric.** Gap existence; objective regret; revenue regret.

**Expected.** The gap may persist; the 166.67 bound changes.

**Why it matters.** The reduced LP is a toy; the full LP is the deployed object.

### E5. Economic valuation (P0)

**Question.** How large is the revenue value of the adaptive gap?

**Method.** On the frozen V26/V27 panels, compare fixed ladder 4/4/4/0,
adaptive cap, scalar, PEAR-trained value, robust value. Measure bid deviation,
scenario-LP objective regret, realized revenue, CVaR, worst event.

**Metric.** Mean, CVaR, worst event, capture ratio.

**Expected.** The adaptive cap may improve some events and lose others; the
structural gap is not automatically economic.

**Why it matters.** The 166.67 AUD is not revenue. This is the missing piece.

### E6. PEAR vs inverse certificate (P1)

**Question.** Can a local decision-focused method detect a global
representability gap?

**Method.** Train a PEAR-style predictor on the battery LP; compute the
tangent-space projected error at the V34 states. Compare to the inverse LP.

**Metric.** Projected error; inverse feasibility; decision regret.

**Expected.** PEAR’s projected error can be zero at a non-representable policy;
the inverse test is infeasible. This is the “local vs global” result.

**Why it matters.** It is the cleanest differentiator from PEAR.

### E7. Minimal structural shielding algorithm (P1)

**Question.** Can we add only the constraints that cannot be absorbed?

**Method.** Given a target policy, solve the inverse LP; if infeasible, extract
the Farkas certificate; add only the constraints associated with the
certificate. Compare to fixed ladder, full shield, scalar, PEAR, robust.

**Metric.** Representability; revenue; number of constraints.

**Expected.** The algorithm matches the full shield with fewer constraints and
beats the value-only baseline on the structural gap.

**Why it matters.** This is the algorithmic contribution.

### E8. Robust satisficing for shield selection (P1)

**Question.** Does robust satisficing select a better ladder than mean+min?

**Method.** Predeclare a target \(\tau\) and an ambiguity set over event
distributions; choose the ladder that maximizes worst-case normalized revenue
subject to the target. Compare to mean+min, CVaR, minimax regret on the
14-ladder pool.

**Metric.** Test mean; worst event; selection stability.

**Expected.** Robust satisficing selects a protective ladder and gives a
better worst-case guarantee. The exact ladder may still not be identified.

**Why it matters.** It turns V27 into a principled selection protocol.

### E9. SPIBB/conformal fallback (P2)

**Question.** Is the CABS baseline option certified?

**Method.** Compute a high-confidence lower bound on the CABS advantage at
onsets; show it is vacuous. Use conformal risk control on calm regimes; show it
does not cover onsets.

**Metric.** Lower bound; coverage; onset performance.

**Expected.** The bound is vacuous at onsets; constant protection is the only
support-robust policy.

**Why it matters.** It makes the negative result principled.

### E10. Hawkes onset hazard (P2)

**Question.** Can a self-exciting point process predict onsets better than
trailing severity?

**Method.** Fit a Hawkes process to the 148-episode catalog; use the
conditional intensity as a causal hazard. Compare to the trailing-severity
rule.

**Metric.** Onset share in the zero-severity bin; hazard calibration; policy
performance.

**Expected.** The Hawkes model improves calibration but not individual onset
prediction; the 58.8% share remains.

**Why it matters.** It tests whether the onset mechanism is fundamental or a
trailing-window artifact.

### E11. Terminal value \(\kappa\) ablation (P1)

**Question.** Is the V29 duration flip a terminal-value effect?

**Method.** Re-run the duration sweep with \(\kappa\in\{0,0.85,1\}\) and
\(\alpha\in\{0.90,0.95,0.99\}\), following Alemany (2026).

**Metric.** Revenue; CVaR; selected ladder.

**Expected.** The 10 MWh flip is a terminal-value effect; \(\kappa\) explains
it.

**Why it matters.** It removes a confound from the duration result.

### E12. SoC-dependent bid / EDCR comparison (P2)

**Question.** How does the fixed ladder compare to an EDCR SoC-dependent bid?

**Method.** Implement the EDCR condition (Chen & Tong 2022) in the full LP.
Compare revenue and clearing convexity.

**Metric.** Revenue; clearing time; individual rationality.

**Expected.** EDCR improves revenue; the representability gap is a separate
issue.

**Why it matters.** It connects to the applied SoC-dependent bid literature.

### E13. Market power / price-maker extension (P3)

**Question.** Does the representability gap change when the battery is a price
maker?

**Method.** Add price impact (Wu, Xu & Anderson 2024); re-solve the inverse
test.

**Metric.** Gap existence; revenue.

**Expected.** The value function and shield change; the gap may persist.

**Why it matters.** It is a limitation of the current price-taker model.

### E14. December 2026 prospective window (P0, blocked)

**Question.** Does the pre-registered protocol select the protective ladder?

**Method.** Run the pre-registered V27 protocol when AEMO publishes the first
full week of December 2026.

**Metric.** Revenue; selection; calibration.

**Expected.** The window discriminates among the protocols; it is the only
genuinely prospective test.

**Why it matters.** It is the external validity test.

---

## 19. Paper strategy

### 19.1 Title options

1. **“When Do Inventory Shields Add Control Capability? A Representability
   Theory for Price-Contingent Battery Bidding.”**
2. **“Fixed versus Adaptive: Representability Gaps in Price-Contingent Storage
   Control.”**
3. **“The Value of a Constraint: Representability and Regret in Battery Market
   Bidding.”**
4. **“Shields Beyond Values: Exact Separation and Quantitative Regret in
   Price-Contingent Storage.”**

Option 1 is the most precise; option 2 is the most memorable; option 3 is the
most economic; option 4 is the most provocative. I would use option 1 for a
theory/control venue and option 3 for an OR/energy venue.

### 19.2 Contribution ordering

1. **Exact separation theorem** (3 bands, 3 scenarios, 2 states, \(c<5\),
   166.67 AUD).
2. **Fixed-versus-adaptive principle** (state-invariant reserve levels;
   prefix-ladder theorem/conjecture; 2,877 cells).
3. **Full-LP economic valuation** (charging, CVaR, 20-band AEMO bids).
4. **Minimal structural shielding algorithm** (certificate-driven constraint
   addition; PEAR/robust/fixed baselines).
5. **Supporting empirical results** (CABS, onset mechanism, V27 identification).

### 19.3 Venue fit

- **NeurIPS/ICML:** theory + algorithm + experiments. Needs E1, E4, E5, E7.
- **CDC/ACC:** control theory; the fixed-ladder theorem and the inverse
  optimality perspective. Needs E2, E3, E4.
- **Operations Research/Management Science:** inverse optimization + storage
  valuation; the 166.67 bound and the full-LP economic value. Needs E2, E5, E12.
- **Energy journals (Applied Energy, IEEE TPWRS):** the AEMO application; the
  structural result is a bonus. Needs E5, E11, E12, E14.

### 19.4 Reviewer objections and responses

| Objection | Response |
|---|---|
| “This is just nonlinear budget rationalizability.” | Yes — the qualitative phenomenon is known (Forges & Minelli 2009; Cherchye et al. 2014). The contribution is the exact minimal battery-specific separation, the quantitative regret, and the fixed/adaptive principle. |
| “The 3-band example is a toy.” | Test 20 bands, the full LP, and real AEMO data (E1, E4, E5). If the gap vanishes, say so. |
| “The fixed ladder has no gap because you didn’t search enough.” | Prove the prefix-ladder theorem (E2); search general \(H\) (E3); report the scope. |
| “PEAR already does this.” | PEAR is local; the gap is global. E6 shows a zero projected error at a non-representable policy. |
| “CABS is just a bad heuristic.” | The failure is structural (support), not tuning; SPIBB/conformal bounds are vacuous at onsets (E9). |
| “The test panel is reused.” | Label it; pre-register December 2026; no FWER claim (E14). |
| “The 166.67 is not revenue.” | Agreed; E5 values it in the full LP and reports objective regret, bid deviation, and revenue separately. |
| “The 20-band DAB-Net is not the 3-band model.” | E1 tests the persistence; the paper states the scope explicitly. |

### 19.5 What not to claim

- Generic projected-error / decision-margin novelty.
- The fixed-ladder branch is closed.
- 166.67 AUD is a revenue loss.
- The 3-band result applies to 20-band DAB-Net.
- FWER control on the reused panel.
- The scalar is a safety guarantee.

---

## 20. Annotated bibliography

This is a curated bibliography of the papers that change the interpretation of
V26–V34. It is not exhaustive. Venue/year are given where verified; “arXiv” or
“working paper” is used when the venue is not settled.

### 20.1 Revealed preference, rationalizability, and inverse optimization

- **Afriat, S. N. (1967).** “The Construction of Utility Functions from
  Expenditure Data.” *International Economic Review.* The linear-budget
  foundation: GARP iff concave rationalization.
- **Forges, F., & Minelli, E. (2009).** “Afriat’s Theorem for General Budget
  Sets.” *Journal of Economic Theory.* Nonlinear budgets; GARP no longer implies
  concave rationalization.
- **Cherchye, L., Demuynck, T., & De Rock, B. (2014).** “Revealed Preference
  Analysis for Convex Rationalizations on Nonlinear Budget Sets.” *Journal of
  Economic Theory.* Co-convex-hull conditions; finite linear inequalities for
  polyhedral budgets.
- **Chambers, C. P., Echenique, F., et al. (2016–2024).** Translation
  invariance, homotheticity, and invariant rationalizability. The theoretical
  home for the fixed-ladder conjecture.
- **Caradonna, P., & Chambers, C. P. (2024).** “Model-Based Revealed
  Preference.” Working paper. General invariance axioms; closure/acyclicity
  characterization.
- **Chan, T. C. Y., Mahmood, R., & Zhu, I. Y. (2023).** “Inverse Optimization:
  Theory and Applications.” *Operations Research.* The modern survey.
- **Bertsimas, D., Gupta, V., & Paschalidis, I. Ch. (2014).** “Data-driven
  estimation in equilibrium using inverse optimization.” *Mathematical
  Programming.*
- **Aswani, A. J., Shen, Z.-J. M., & Siddiq, A. (2018).** “Inverse Optimization
  with Noisy Data.” *Operations Research.* Suboptimality loss.
- **Mohajerin Esfahani, P., Shafieezadeh-Abadeh, S., Hanasusanto, G. A., &
  Kuhn, D. (2018).** “Data-driven inverse optimization with imperfect
  information.” *Mathematical Programming.*
- **Ren, K., Mohajerin Esfahani, P., & Georghiou, A. (2025).** “Inverse
  Optimization via Learning Feasible Regions.” *ICML 2025.* Objective-only IO
  misses state-dependent behavior; learn the feasible region.
- **Papadimitriou, D., et al. (2023).** “Constraint Inference in Control Tasks
  from Expert Demonstrations via Inverse Optimization.” arXiv. Affine
  constraint recovery; KKT residual.
- **“Inferring Linear Feasible Regions using Inverse Optimization” (2020).**
  arXiv. Constraint-matrix recovery from multiple observations.
- **Rickenbach, R., Scampicchio, A., & Zeilinger, M. N. (2024).** “Inverse
  optimal control as an errors-in-variables problem.” *L4DC 2024.* IOC with
  suboptimal demonstrations and constraints.
- **Rickenbach, R. (2025).** “Inverse Optimal Control with Constraint
  Relaxation.” arXiv. Exact penalty functions for IOC with inequality
  constraints.
- **Zhang, F., Duan, J., Xu, H., Chen, H., Liu, H., Nie, S., et al. (2024).**
  “Inverse Model Predictive Control: Learning Optimal Control Cost Functions
  for MPC.” *IEEE Transactions on Industrial Informatics.*
- **Cheng, R., Yu, C., Cao, K., & Xie, L. (2026).** “Constrained Inverse Model
  Predictive Control for Trajectory Imitation.” *IEEE Transactions on
  Automatic Control.* Bilevel IO for constrained LTV MPC.
- **Krstic, M. (2021).** “Inverse Optimal Safety Filters.” arXiv. When are
  CBF-QP safety filters optimal over the infinite horizon?
- **Malik, S., Anwar, U., Aghasi, A., & Ahmed, A. (2021).** “Inverse
  Constrained Reinforcement Learning.” *ICML 2021.*
- **Schlaginhaufen, A., & Kamgarpour, M. (2023).** “Identifiability and
  Generalizability in Constrained Inverse Reinforcement Learning.” *ICML 2023.*
- **Yue, B., Wang, S., Gaurav, A., Li, J., & Poupart, P. (2025).**
  “Understanding Constraint Inference in Safety-Critical Inverse Reinforcement
  Learning.” *ICLR 2025.* Reward correction vs constraint transfer.

### 20.2 Constraints versus rewards and expressivity

- **Abel, D., Dabney, W., Harutyunyan, A., Ho, M. K., Littman, M. L., &
  Precup, D. (2021).** “On the Expressivity of Markov Reward.” *NeurIPS 2021.*
  There exist tasks no Markov reward can express.
- **Skalse, J., & Abate, A. (2023).** “On the Limitations of Markovian Rewards
  to Express Multi-Objective, Risk-Sensitive, and Modal Tasks.” *UAI 2023.*
- **Lindner, D., Tschiatschek, S., Hofmann, K., & Krause, A. (2022).**
  “Learning Constraints to Represent Human Preferences.” *ICML 2022.*
- **Roy, J., Girgis, R., Romoff, J., Bacon, P.-L., & Pal, C. J. (2022).**
  “Direct Behavior Specification via Constrained Reinforcement Learning.”
  *ICML 2022.*
- **“Reward is not enough: can we liberate AI from the reinforcement learning
  paradigm?” (2022).** arXiv. Philosophical critique.
- **“Constraints as Rewards: Reinforcement Learning for Robots without Reward
  Functions” (2025).** arXiv. Constraint-only task specification.

### 20.3 Decision-focused learning and differentiable optimization

- **Donti, P. L., Amos, B., & Kolter, J. Z. (2017).** “Task-based End-to-end
  Model Learning in Stochastic Optimization.” *NeurIPS 2017.*
- **Elmachtoub, A. N., & Grigas, P. (2022).** “Smart ‘Predict, then Optimize’.”
  *Management Science.*
- **Mandi, J., Kotary, J., Berden, S., Mulamba, M., Bucarey, V., Guns, T., &
  Fioretto, F. (2024).** “Decision-Focused Learning: Foundations, State of the
  Art, Benchmark and Future Opportunities.” *JAIR.*
- **Amos, B., & Kolter, J. Z. (2017).** “OptNet: Differentiable Optimization as
  a Layer in Neural Networks.” *ICML 2017.*
- **Agrawal, A., Amos, B., Barratt, S. T., Boyd, S., et al. (2019).**
  “Differentiable Convex Optimization Layers.” *NeurIPS 2019.*
- **Berthet, Q., Blondel, M., Teboul, O., & Cuturi, M. (2020).** “Learning with
  Differentiable Perturbed Optimizers.” *NeurIPS 2020.*
- **Wilder, B., Dilkina, B., & Tambe, M. (2019).** “Melding the Data-Decisions
  Pipeline: Decision-Focused Learning for Combinatorial Optimization.” *AAAI
  2019.*
- **Lee, J., Jin, S., & Lee, Y. (2026).** “Decision-Focused Learning via
  Tangent-Space Projection of Prediction Error.” *ICML 2026.* PEAR.
- **Zhang, H., Li, R., Du, Q., Tao, J., Pineda, S., Kariniotakis, G., et al.
  (2025).** “Decision-Focused Learning for Power System Decision-Making Under
  Uncertainty.” *IEEE Transactions on Power Systems.*
- **“Electricity Price Prediction for Energy Storage System Arbitrage: A
  Decision-Focused Approach” (2022).**
- **“Perturbed Decision-Focused Learning for Modeling Strategic Energy
  Storage” (2025).**
- **“Decision-Focused Learning for Energy Arbitrage: From Probabilistic
  Forecasting to Risk-Averse Stochastic Optimization” (ACM Sustainability Week
  2026).**
- **“A Decision-Focused Predict-then-Bid Framework for Strategic Energy
  Storage.”** Working paper.

### 20.4 Convex/concave dynamic programming and LP-MDP

- **Manne, A. S. (1960).** “Linear Programming and Sequential Decisions.”
  *Management Science.*
- **de Farias, D. P., & Van Roy, B. (2003).** “The Linear Programming Approach
  to Approximate Dynamic Programming.” *Operations Research.*
- **Lu, F., Mehta, P. G., Meyn, S., & Neu, G. (2021).** “Convex Q-Learning.”
  *ACC 2021.*
- **Lu, F., & Meyn, S. (2023).** “Convex Q Learning in a Stochastic
  Environment.” *CDC 2023.*
- **Nascimento, J., & Powell, W. B. (2013).** “An Optimal Approximate Dynamic
  Programming Algorithm for Concave, Scalar Storage Problems With Vector-Valued
  Controls.” *IEEE Transactions on Automatic Control.*
- **Jiang, D. R., & Powell, W. B. (2015).** “Optimal Hour-Ahead Bidding in the
  Real-Time Electricity Market with Battery Storage Using Approximate Dynamic
  Programming.” *INFORMS Journal on Computing.*
- **Salas, D. F., & Powell, W. B. (2018).** “Benchmarking a Scalable Approximate
  Dynamic Programming Algorithm for Stochastic Control of Grid-Level Energy
  Storage.” *INFORMS Journal on Computing.*
- **Lai, G., Margot, F., & Secomandi, N. (2010).** “An Approximate Dynamic
  Programming Approach to Benchmark Practice-Based Heuristics for Natural Gas
  Storage Valuation.” *Operations Research.*
- **Secomandi, N. (2015).** “Merchant Commodity Storage Practice Revisited.”
  *Operations Research.*
- **Boogert, A., & de Jong, C. (2008).** “Gas Storage Valuation Using a Monte
  Carlo Method.” *Journal of Derivatives.*
- **Jaillet, P., Ronn, E. I., & Tompaidis, S. (2004).** “Valuation of
  Commodity-Based Swing Options.” *Management Science.*
- **Pereira, M. V. F., & Pinto, L. M. V. G. (1991).** “Multi-stage stochastic
  optimization applied to energy planning.” *Mathematical Programming.*
- **Philpott, A., de Matos, V., & Finardi, E. (2013).** “On Solving Multistage
  Stochastic Programs with Coherent Risk Measures.” *Operations Research.*
- **Shapiro, A., Tekaya, W., da Costa, J. P., & Soares, M. P. (2012).** “Risk
  neutral and risk averse Stochastic Dual Dynamic Programming.” *EJOR.*
- **Shapiro, A. (2012).** “Time consistency of dynamic risk measures.”
  *Operations Research Letters.*
- **Hohmann, M., Warrington, J., & Lygeros, J. (2018/2020).** “A Moment and
  Sum-of-Squares Extension of Dual Dynamic Programming with Application to
  Nonlinear Energy Storage Problems.” *EJOR.*
- **Lee, T., & Sun, X. A. (2025/2026).** “GPU-Accelerated Dynamic Programming
  for Multistage Stochastic Energy Storage Arbitrage.” arXiv / IEEE PESGM.
  Non-concave payoffs; convexified bid curves.
- **Baltussen, T. M. J. T., Orrico, C., Katriniok, A., Heemels, W. P. M. H., &
  Krishnamoorthy, D. (2025).** “Value Function Approximation for Nonlinear MPC:
  Learning a Terminal Cost Function with a Descent Property.” *CDC 2025.*

### 20.5 Economic MPC, battery control, and terminal values

- **Kordabad, A. B., Cai, W., & Gros, S. (2021).** “MPC-based Reinforcement
  Learning for Economic Problems with Application to Battery Storage.” *ECC
  2021.*
- **Kordabad, A. B., & Gros, S. (2022).** “Q-learning of the storage function
  in Economic Nonlinear Model Predictive Control.” *Engineering Applications of
  Artificial Intelligence.*
- **Locher, L., Stai, E., & Hug, G. (2025).** “A Safe Combined Reinforcement
  Learning and Model Predictive Control Scheme for Utility-Level Battery
  Control in Distribution Grids.” *IEEE Transactions on Smart Grid.*
- **“Hierarchical Control via MPC-RL for Multi-Timescale Battery Systems”
  (2026).** arXiv.
- **Alemany, J. M. (2026).** “Terminal energy valuation and end-of-horizon
  effects in battery arbitrage scheduling.” *Academia Energy.* Terminal
  \(\kappa\) and CVaR.
- **“A Safe Combined Reinforcement Learning and Model Predictive Control Scheme
  for Utility-Level Battery Control” (2025).** *IEEE TSG.*
- **“Value Function Approximation for Nonlinear MPC” (2025).** *CDC 2025.*

### 20.6 Safe RL, shielding, safety filters, constrained MDP

- **Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum, S., & Topcu,
  U. (2018).** “Safe Reinforcement Learning via Shielding.” *AAAI 2018.*
- **Könighofer, B., Bloem, R., Jansen, N., & Junges, S. (2025).** “Shields for
  Safe Reinforcement Learning.” *Communications of the ACM.*
- **Wabersich, K. P., & Zeilinger, M. N. (2021).** “A predictive safety filter
  for learning-based control of constrained nonlinear dynamical systems.”
  *Automatica.*
- **Ames, A. D., Xu, X., Grizzle, J. W., & Tabuada, P. (2016/2017).** “Control
  Barrier Function Based Quadratic Programs for Safety Critical Systems.”
  *IEEE Transactions on Automatic Control.*
- **Ames, A. D., Coogan, S., Egerstedt, M., Notomista, G., et al. (2019).**
  “Control Barrier Functions: Theory and Applications.” *ECC 2019.*
- **Achiam, J., Held, D., Tamar, A., & Abbeel, P. (2017).** “Constrained Policy
  Optimization.” *ICML 2017.*
- **Tessler, C., Mankowitz, D. J., & Mannor, S. (2019).** “Reward Constrained
  Policy Optimization.” *ICLR 2019.*
- **Xu, T., Liang, Y., & Lan, G. (2021).** “CRPO: A New Approach for Safe
  Reinforcement Learning with Convergence Guarantee.” *ICML 2021.*
- **Altman, E. (1999).** *Constrained Markov Decision Processes.* Chapman &
  Hall/CRC.
- **Satija, H., Amortila, P., & Pineau, J. (2020).** “Constrained Markov
  Decision Processes via Backward Value Functions.” *ICML 2020.*
- **Oh, D. D., Nguyen, D. P., Hu, H., & Fisac, J. F. (2026).** “Provably
  Optimal Reinforcement Learning Under Safety Filtering.” *IASEAI 2026.*
- **“Probabilistic Shielding for Safe Reinforcement Learning” (2025).**
- **“Realizable Continuous-Space Shields for Safe Reinforcement Learning”
  (2024).**
- **“Adaptive Shielding via Parametric Safety Proofs” (2025).**

### 20.7 Safe policy improvement, OPE, deferral, conformal

- **Thomas, P. S., Theocharous, G., & Ghavamzadeh, M. (2015).**
  “High-Confidence Off-Policy Evaluation.” *AAAI 2015.*
- **Thomas, P. S., Theocharous, G., & Ghavamzadeh, M. (2015).** “High
  Confidence Policy Improvement.” *ICML 2015.*
- **Laroche, R., Trichelair, P., & Tachet des Combes, R. (2019).** “Safe Policy
  Improvement with Baseline Bootstrapping.” *ICML 2019.*
- **“Safe Evaluation For Offline Learning: Are We Ready To Deploy?” (2022).**
- **Madras, D., Pitassi, T., & Zemel, R. (2018).** “Learning to Defer.”
  *NeurIPS 2018.*
- **Mozannar, H., & Sontag, D. (2020).** “Consistent Estimators for Learning to
  Defer to an Expert.” *ICML 2020.*
- **“Who Should Predict? Exact Algorithms For Learning to Defer to Humans”
  (2023).** *AISTATS 2023.*
- **Geifman, Y., & El-Yaniv, R. (2017).** “Selective Classification for Deep
  Neural Networks.” *NeurIPS 2017.*
- **Angelopoulos, A., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024).**
  “Conformal Risk Control.” *ICLR 2024.*
- **“Conformal prediction: a gentle introduction” (2023).** *Foundations and
  Trends in Machine Learning.*

### 20.8 Risk, robustness, scenario optimization

- **Iyengar, G. N. (2005).** “Robust Dynamic Programming.” *Mathematics of
  Operations Research.*
- **Chow, Y., & Ghavamzadeh, M. (2014).** “Algorithms for CVaR Optimization in
  MDPs.” *NeurIPS 2014.*
- **Chow, Y., Ghavamzadeh, M., Janson, L., & Pavone, M. (2018).**
  “Risk-Constrained Reinforcement Learning with Percentile Risk Criteria.”
  *JMLR.*
- **Haskell, W. B., & Jain, R. (2015).** “A Convex Analytic Approach to
  Risk-Aware Markov Decision Processes.” *SIAM Journal on Control and
  Optimization.*
- **Mohajerin Esfahani, P., & Kuhn, D. (2019).** “Data-driven distributionally
  robust optimization using the Wasserstein metric.” *Mathematical
  Programming.*
- **Campi, M. C., & Garatti, S. (2017).** “Wait-and-judge scenario
  optimization.” *Mathematical Programming.*
- **Long, D. Z., Sim, M., & Zhou, M. (2022).** “Robust Satisficing.”
  *Operations Research.*
- **Pichler, A., Liu, R. P., & Shapiro, A. (2021).** “Risk-Averse Stochastic
  Programming: Time Consistency and Optimal Stopping.” *Operations Research.*
- **“Robust MDPs with k-Rectangular Uncertainty” (2016).** *Mathematics of
  Operations Research.*
- **“Dynamic Programming-Compatible Uncertainty Sets in Robust MDPs” (2026).**
  *Mathematics of Operations Research.*

### 20.9 Price-contingent bids, SoC-dependent bids, market power

- **Klemperer, P. D., & Meyer, M. A. (1989).** “Supply Function Equilibria in
  Oligopoly under Uncertainty.” *Econometrica.*
- **“The supply function equilibrium and its policy implications for wholesale
  electricity auctions” (2010).** *Utilities Policy.*
- **Ausubel, L. M., & Cramton, P. (2004).** “Multi-unit Auctions.” In
  *Combinatorial Auctions.*
- **“Implications of Bid Structures on the Offering Strategies of Merchant
  Energy Storage Systems” (2019).**
- **Chen, C., & Tong, L. (2022).** “Wholesale Market Participation of Storage
  with State-of-Charge Dependent Bids.” *Allerton 2022.* EDCR; non-convexity to
  LP.
- **Zheng, N., Qin, X., Wu, D. X., Murtaugh, G., & Xu, B. (2023).** “Energy
  Storage State-of-Charge Market Model.” *IEEE Transactions on Energy Markets,
  Policy and Regulation.*
- **“Multi-Interval Energy-Reserve Co-Optimization with SoC-Dependent Bids from
  Battery Storage” (2024).** *IEEE Transactions on Power Systems.*
- **Li, S., Chen, C., & Tong, L. (2023/2024).** “Convexifying Regulation Market
  Clearing of State-of-Charge Dependent Bid.” arXiv / IEEE PESGM.
- **Wu, Y., Xu, B., & Anderson, J. (2024).** “Market Power and Withholding
  Behavior of Energy Storage Units.” *CDC 2024.*
- **“Shared Bidding Algorithms and Competition: Evidence from Electricity
  Markets” (2026).** arXiv.
- **Elliot, J. (2026).** “Forecast-limited dispatch, ancillary-service price
  response and the merchant risk of 1–8 hour batteries in Australia’s National
  Electricity Market.” SSRN.

### 20.10 Battery RL, degradation, risk-aware storage

- **“A Learning based Bidding Strategy for Energy Arbitrage of Battery Energy
  Storage Systems in Day-Ahead Electricity Market” (2025).** *IEEE ISGT Asia.*
- **“Enhancing Battery Storage Energy Arbitrage With Deep Reinforcement Learning
  and Time-Series Forecasting” (2024).** arXiv.
- **“Energy Storage Arbitrage in Day-Ahead Electricity Market Using Deep
  Reinforcement Learning.”**
- **“Temporal-Aware Deep Reinforcement Learning for Energy Storage Bidding in
  Energy and Contingency Reserve Markets” (2024).**
- **“A Learning-based Optimal Market Bidding Strategy for Price-Maker Energy
  Storage” (2021).**
- **“Ageing and Efficiency Aware Battery Dispatch for Arbitrage Markets Using
  Mixed Integer Linear Programming” (2019).**
- **“Energy arbitrage optimization of lithium-ion battery considering
  short-term revenue and long-term battery life loss” (2022).**
- **“Improving optimal control of grid-connected lithium-ion batteries through
  more accurate battery and degradation modelling” (2018).**
- **Imannezhad, P., Soederberg, M., Todorova, N., & Wild, P. (2026).**
  “Risk-aware battery arbitrage optimization using quantile-based price
  forecast error adjustment.” *Applied Energy.*
- **“A Stochastic Mean-CVaR Framework for BESS Multi-Market Bidding Strategies”
  (2026).** arXiv.
- **“Conformal Uncertainty Quantification of Electricity Price Predictions for
  Risk-Averse Storage Arbitrage” (2024/2025).**
- **Wu, Y., Yi, M., Xu, B., & Anderson, J. (2026).** “Online Energy Storage
  Arbitrage under Imperfect Predictions: A Conformal Risk-Aware Approach.”
  *ACM e-Energy 2026.*
- **“Robust and learning-augmented algorithms for degradation-aware battery
  optimization” (2026).** arXiv.

### 20.11 Online algorithms, storage control, competitive analysis

- **Mitzenmacher, M., & Vassilvitskii, S. (2022).** “Algorithms with
  Predictions.” *Communications of the ACM.*
- **Lykouris, T., & Vassilvitskii, S. (2021).** “Competitive Caching with
  Machine Learned Advice.” *Journal of the ACM.*
- **Chau, C.-K., Zhang, G., & Chen, M. (2016).** “Cost Minimizing Online
  Algorithms for Energy Storage Management With Worst-Case Guarantee.” *IEEE
  Transactions on Smart Grid.*
- **“Competitive prediction-aware online algorithms for energy generation
  scheduling in microgrids” (2022).** *ACM e-Energy.*
- **“Online Search with Predictions: Pareto-optimal Algorithm and its
  Applications in Energy Markets” (2024/2025).**

### 20.12 Discrete convex analysis, polymatroids, gross substitutes

- **Murota, K. (2003).** *Discrete Convex Analysis.* SIAM.
- **Murota, K., & Shioura, A. (2016).** “Discrete convex analysis: a tool for
  economics and game theory.” *Journal of Mechanism and Institution Design.*
- **Kelso, A. S., & Crawford, V. P. (1982).** “Job Matching, Coalition
  Formation, and Gross Substitutes.” *Econometrica.*
- **Gul, F., & Stacchetti, E. (1999).** “Walrasian Equilibrium with Gross
  Substitutes.” *Journal of Economic Theory.*
- **“Greedy Algorithms make Efficient Mechanisms” (2015).**

### 20.13 State abstraction and policy-class expressiveness

- **Li, L., Walsh, T. J., & Littman, M. L. (2006).** “Towards a Unified Theory
  of State Abstraction for MDPs.” *ISAIM.*
- **“A Cross-Field Review of State Abstraction for Markov Decision Processes”
  (2022).**
- **Banijamali, E., Abbasi-Yadkori, Y., Ghavamzadeh, M., & Vlassis, N. (2019).**
  “Optimizing over a Restricted Policy Class in MDPs.” *AISTATS 2019.*
- **“Policy Optimization in Control: Geometry and Algorithmic Implications”
  (2024).** arXiv survey.
- **“Homomorphic Mappings for Value-Preserving State Aggregation in Markov
  Decision Processes” (2025).**

---

## 21. Coverage, limitations, and what would change the conclusion

### 21.1 Coverage

- **Theory:** revealed preference, inverse optimization, inverse MPC,
  constrained IRL, Markov-reward expressivity, discrete convex analysis.
- **Learning:** DFL, PEAR, differentiable optimization, DFL for power systems
  and storage.
- **Control:** safe RL, shielding, safety filters, constrained MDP, economic
  MPC, storage valuation, SDDP, terminal values.
- **Decision:** SPIBB, high-confidence OPE, learning to defer, conformal risk
  control, robust satisficing, scenario optimization.
- **Application:** price-contingent bids, SoC-dependent bids, EDCR, market
  power, battery RL, degradation, AEMO/NEM evidence.

### 21.2 Limitations

- The review is curated, not exhaustive. The bibliography is ~100 papers; a
  full systematic review would be larger.
- Some 2025–2026 papers are arXiv/working papers; venue labels may change.
- The close neighbors (Forges & Minelli, Cherchye et al., Abel et al., Ren et
  al., Cheng et al., Lee & Sun, Chen & Tong) were checked at the abstract/
  highlight level, not fully reproduced.
- The 20-band persistence of the V34 gap is unknown; the review flags it as the
  #1 scope test.
- The economic value of the 166.67 AUD gap is unknown; the review flags it as
  the #1 missing result.

### 21.3 What would change the conclusion

1. **If the 20-band adaptive gap vanishes.** Then the V34 result is a minimal
   existence proof, not a DAB-Net relevance claim. The paper becomes a theory
   paper about minimal models, or pivots to the fixed-ladder theorem.
2. **If the fixed prefix ladder theorem fails.** Then the fixed ladder can have
   a gap at a higher band/state count; the deployed DAB-Net question reopens.
3. **If the full-LP economic value is negligible.** Then the structural gap is
   mathematically interesting but economically irrelevant; the paper should say
   so and pivot to the value-accuracy explanation.
4. **If PEAR detects the gap.** Then the “local vs global” differentiator is
   weaker; PEAR becomes a strong baseline and the paper needs another angle.
5. **If the December 2026 window contradicts the protective protocol.** Then
   the empirical selection story changes; the structural theory may survive,
   but the deployed recommendation does not.

---

## 22. One-page summary for the next iteration

**What we know.**

- The qualitative “constraints > values” claim is known in three literatures.
- Our exact 3-band/3-scenario separation and 166.67 AUD bound are new and
  defensible.
- The fixed-vs-adaptive distinction has a structural explanation:
  state-invariant reserve levels vs state-dependent post-energy levels.
- Fixed ladders show 0 gaps in 2,877 cells; adaptive caps show 3,000/3,000.
- CABS fails because the baseline option is not a guarantee; the onset support
  is missing.
- V27 “protect, don’t predict” is a robust-satisficing result, not a new
  selection algorithm.

**What we need.**

1. E1: 20-band adaptive gap.
2. E2: fixed prefix ladder theorem.
3. E4: full LP with charging/CVaR.
4. E5: economic valuation.
5. E6: PEAR vs inverse certificate.
6. E7: minimal structural shielding algorithm.

**What we must not claim.**

- Generic projected-error novelty.
- Fixed-ladder closure.
- 166.67 AUD revenue.
- 3-band relevance to 20-band DAB-Net without E1.
- FWER on the reused panel.
- The scalar as a safety guarantee.

**The paper in one sentence.**

> A state-dependent price-contingent shield can add control capability that no
> concave continuation value can represent; the gap is exact and quantitatively
> bounded in a minimal battery model, it disappears for fixed reserve ladders
> because their binding post-energy levels are state-invariant, and its economic
> value is the next experiment.

---

## 23. Files and next actions

This review is a report, not a code change. The next actions are:

1. Run E1 (20-band gap) and E2 (prefix-ladder theorem) as V35.
2. Run E4/E5 (full LP + economic valuation) as V36.
3. Implement E7 (minimal structural shielding) as V37.
4. Re-run the manifest and CI after each report.
5. Keep the December 2026 window pre-registered; do not touch it.

The review should be cited in the paper’s related-work section as the boundary
document: it says what is ours, what is not, and what the next experiment must
show.
