# V42.1: exact normal-cone minimal-shield synthesis

**Status:** correctness-complete. The V42 separation loop is superseded by an
exact normal-cone LP over the vertices of the capped polytope. The corrected
method reproduces the audit’s independent May 2024 boundary and verifies the
November 2024 threshold.

## 1. Exact method

For cap threshold \(t\), the constrained feasible set is

\[
\mathcal Q(t)=\left\{q\ge0:\ \sum_b q_b\le q_{\max},\quad
\sum_{b:p_b\le t}q_b\le L(t)\right\},
\]

where \(L(t)\) is the target’s tight usage below \(t\). For \(0<L<q_{\max}\),
its vertices are exactly

\[
0,\qquad
L e_i\ (i\in C),\qquad
q_{\max}e_j\ (j\notin C),\qquad
L e_i+(q_{\max}-L)e_j\ (i\in C,\ j\notin C),
\]

with \(C=\{b:p_b\le t\}\). This includes every fractional cap-active bid that
filtering the original simplex misses. At \(L=q_{\max}\) the cap is nonbinding
and the vertex set is the full simplex; the implementation includes the
uncapped bands in that case.

The inverse test is the exact normal-cone LP at the target post-energy points:

\[
\begin{aligned}
\min_{V,g,t}\quad & t\\
\text{s.t.}\quad
& V_p\le V_q+g_q(e_p-e_q),\\
& c\cdot(q-q^\star)+\sum_s w_s g_s\bigl(E_s(q)-E_s(q^\star)\bigr)\le t
\quad\forall q\in\operatorname{vert}\mathcal Q(t).
\end{aligned}
\]

Because \(J\) is concave, the supergradient condition is necessary and
sufficient for optimality. The test uses the **linearized** violation; it does
not evaluate \(V\) at the adversary’s post-energy. A zero slack is a sufficient
optimality certificate; a positive slack is a valid impossibility certificate.

This fixes the V42 stopping-rule error: the previous code compared the
nonlinear objective at the linearized maximizer, which is not a valid
separation test.

## 2. Results

| Quantity | Value |
|---|---:|
| E15 cells | 30 |
| Base-unshielded representable | 6 (single15k) |
| Base-unshielded nonrepresentable | 24 |
| Minimal-shield completed | **24/24** |
| Minimal-shield failures | **0** |
| Minimal thresholds | **333.21**, **627.04** AUD/MWh |
| Capped bands at minimum | 7 (333.21), 9 (627.04) |
| Vertices at minimum | 112 (333.21), 120 (627.04) |

### Independent boundary checks

**May 2024 high-opportunity, cap 0.05:**

| Threshold | Capped bands | Vertices | Slack |
|---:|---:|---:|---:|
| 242.90 | 6 | 105 | **1.386** |
| 333.21 | 7 | 112 | **0.0** |
| 457.09 | 8 | 117 | 0.0 |

**November 2024 long, cap 0.05:**

| Threshold | Capped bands | Vertices | Slack |
|---:|---:|---:|---:|
| 457.09 | 8 | 117 | **12.796** |
| 627.04 | 9 | 120 | **0.0** |

These match the audit’s independent May 2024 vertex audit and verify the
previously unverified November threshold.

**Positive slacks are lower bounds.** The Phase-I support rows include the
`-t` relaxation, so a positive saved slack is a lower bound on the exact concave
violation. Recomputing without that relaxation gives 1.391125 for May 2024
(versus 1.386183 saved) and 12.927890 for November 2024 (versus 12.795744
saved); across all 24 nonrepresentable cells the exact previous-threshold slack
is 0.002596–0.410200 higher. No threshold, vertex count, or pass/fail
conclusion changes, and every minimal-threshold slack remains exactly 0.

## 3. Certificates

Every completed cell saves:

- the value function at the target post-energy points;
- the target supergradients;
- the exact capped-vertex set size;
- the zero slack at the minimal threshold;
- the positive slack at the immediately lower threshold.

The JSON fields are `certificate.points`, `certificate.v_values`,
`certificate.g_values`, `certificate.target_energy`, `minimal_slack`, and
`previous_slack`. Every positive completion can be verified directly.

## 4. What this corrects

- **V42 stopping rule:** fixed by the exact linearized normal-cone test.
- **Missing-key risk:** eliminated; the adversary enters only through the
  linearized inequality.
- **V41:** remains withdrawn; the threshold direction is downward, not upward.
- **V40:** joint minimum remains the original \(C_1\) alone.
- **V38:** mean-objective certificate remains 18.4147 monotone, 10.5387
  unrestricted; the finite-candidate CVaR certificate is 18.190476 (V45).

## 5. Cap-level monotonicity

For a fixed threshold \(t\), let

\[
\mathcal Q(t,L)=\{q\in\mathcal Q:\ \operatorname{cap}_t(q)\le L\},
\]

and let \(L^\star\) be the smallest cap level that keeps the target bids feasible. For any \(L\ge L^\star\),

\[
\mathcal Q(t,L^\star)\subseteq\mathcal Q(t,L).
\]

**Proposition.** If no common concave value makes the targets optimal over the tight set \(\mathcal Q(t,L^\star)\), then no common concave value makes them optimal over any weaker set \(\mathcal Q(t,L)\) with \(L\ge L^\star\).

**Proof.** Suppose a common concave value made the targets optimal over the larger set \(\mathcal Q(t,L)\). Then it would also make them optimal over the subset \(\mathcal Q(t,L^\star)\), contradicting the assumption. \(\square\)

Therefore the tight-level infeasibility result already rules out every larger level at the same threshold. The numerical level sweep is a regression check, not a necessary part of the minimality proof.

## 6. Minimality criterion

\[
\Omega(R)=(\text{number of capped bands},\ \text{threshold},\ \text{cap level}).
\]

The cap level is the target’s tight usage, so it is minimal for the threshold.
The threshold search takes the first grid value whose exact normal-cone slack
is zero; the immediately lower threshold has positive slack. A **level sweep**
at that lower threshold, from the tight level to just below the nonbinding
0.4386 MWh (the unconstrained lower-band discharge, 2.6316 MW over a 5-minute
interval), finds no completion in **24/24** cells,
so the minimal threshold is robust to level relaxation within the grid family.
This is a finite, certified minimality result **within the grid threshold
family**, not a claim over all possible constraint shapes.

## 7. Novelty boundary

Two recent lines are closely related and must be cited:

- **Ren, Mohajerin Esfahani, and Georghiou, “Inverse Optimization via Learning
  Feasible Regions,” ICML 2025.** They learn feasible regions from data and
  study the resulting inverse optimization problems, including power-system
  applications. Our method is narrower and exact: a finite-dimensional
  normal-cone certificate for **price-contingent inventory caps**, with the
  closed-form capped-polytope vertex family and a certified minimal threshold.
  It does not learn a general feasible region.
- **Kotary et al., “Learning to Solve Constrained Bilevel Control Co-Design
  Problems,” L4DC 2026.** They learn to solve constrained bilevel co-design
  problems. Our problem is not bilevel co-design; it is inverse feasibility for
  a fixed target bid under a one-dimensional cap family, solved exactly by a
  small LP.

The distinctive contribution is therefore:

1. the battery-specific exact capped-vertex normal-cone certificate;
2. the minimal price-threshold result (333.21 / 627.04 AUD/MWh) with an
   immediately lower failing threshold;
3. the structural interpretation: the unshielded inverse test diagnoses why a
   shield is needed, while the exact capped test finds the smallest one.

It is **not** a generic inverse-feasible-region learner, and it is **not** yet a
new economic controller.

## 8. Limits

- The target bids are still the hand-designed cap-optimal E15 bids. The method
  synthesizes the minimal shield that implements them; it does not yet choose a
  better multi-period target.
- The next milestone is **causal multi-period target generation**: use only
  trailing data to generate the desired bid (e.g., a rolling-horizon MPC with a
  terminal value), then synthesize its minimal shield and evaluate it on a
  rolling-origin protocol. The current causal selectors still choose the
  scalar, so no economic superiority is claimed.
- V43 tested five causal dynamic-cap rules (SOC, trailing spike fraction,
  trailing volatility). Every rule lost to the scalar on average; the best
  (`dyn_soc_vol`) earned 63,795 vs 96,032 AUD/event. This closes the heuristic
  dynamic-cap branch: representation and economic performance are separate
  problems.
- The economic value is the cap policy’s E5 value. The causal selectors still
  choose the scalar on the reused panel.
- The CVaR finite-candidate certificate is established for the V38 17-candidate
  reduction at 18.190476 AUD (V45); the mixed-weight objection is closed for
  that model, but a continuous-model certificate is still open.
- No full 20-band charging/CVaR synthesis is claimed.

## 9. Files

- `scripts/v42_separation_completion.py` — exact capped-vertex normal-cone
  synthesis.
- `reports/v42/v42_separation_completion.json` / `.csv` — all cells and
  certificates.
- `tests/test_v42.py` — regression tests, including the May/November boundary
  checks.
- `reports/v41/README.md` — V41 withdrawal note.
