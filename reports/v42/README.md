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
filtering the original simplex misses.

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
  unrestricted.

## 5. Minimality criterion

\[
\Omega(R)=(\text{number of capped bands},\ \text{threshold},\ \text{cap level}).
\]

The cap level is the target’s tight usage, so it is minimal for the threshold.
The threshold search takes the first grid value whose exact normal-cone slack
is zero; the immediately lower threshold has positive slack. This is a finite,
certified minimality result **within the grid threshold family**, not a claim
over all possible constraint shapes.

## 6. Limits

- The target bids are still the hand-designed cap-optimal E15 bids. The method
  synthesizes the minimal shield that implements them; it does not yet choose a
  better multi-period target.
- The economic value is the cap policy’s E5 value. The causal selectors still
  choose the scalar on the reused panel.
- The CVaR mixed-weight extension remains open.
- No full 20-band charging/CVaR synthesis is claimed.

## 7. Files

- `scripts/v42_separation_completion.py` — exact capped-vertex normal-cone
  synthesis.
- `reports/v42/v42_separation_completion.json` / `.csv` — all cells and
  certificates.
- `tests/test_v42.py` — regression tests, including the May/November boundary
  checks.
- `reports/v41/README.md` — V41 withdrawal note.
