# V42: exact separation-oracle structural completion

**Status:** corrected 20-band result. The V41 threshold completion is withdrawn.
Under the **original cap**, the target is optimal over the full capped polytope
in **30/30 E15 cells**, in at most **3 separation-oracle iterations**. The cap
itself is the minimal structural completion; no threshold change is needed.

## 1. The right problem

Given a constraint set \(R\), define the capped feasible set

\[
\mathcal Q(R)=\left\{q\ge0:\ \sum_b q_b\le q_{\max},\quad
\operatorname{cap}_R(q)\le \ell_R\right\}.
\]

The structural-completion question is:

\[
\text{Is }q_i^\star\in\arg\max_{q\in\mathcal Q(R)}J(q;V,E_i)
\quad\text{for a common concave }V?
\]

V41 instead tried to make the target optimal **without** the cap by adding a
new cap. That is the wrong problem. The original cap is an implementable
constraint; the target is cap-optimal by construction. The correct test is over
the full capped set.

## 2. Separation-oracle algorithm

The finite-point inverse master and the exact separation problem alternate:

1. **Master:** find a common concave \(V\) and target supergradients that make
   the target beat every alternative discovered so far.
2. **Separation:** for each state, solve the exact LP over the full capped
   polytope
   \[
   \max_{q\in\mathcal Q(R)}
   \left[c\cdot q+\sum_s w_s g_{i,s}\bigl(E_s(q)-E_s(q_i^\star)\bigr)\right].
   \]
   If the maximizer beats the target, add it to the master.
3. Repeat until the master has positive slack (impossibility certificate) or
   the separation set is empty (optimality certificate over the full
   \(\mathcal Q(R)\)).

The separation LP includes fractional cap-active bids such as
\((0.57,0,4.43)\), which filtering the original simplex vertices would miss.

## 3. Result

| Quantity | Value |
|---|---:|
| E15 cells | 30 |
| Base-unshielded representable | 6 (single15k) |
| Base-unshielded nonrepresentable | 24 |
| Capped-optimal under original cap | **30/30** |
| Separation-oracle failures | **0** |
| Maximum iterations | **3** |
| Threshold change needed | **None** |

The 24 cells that fail unshielded representability are implemented by the
original cap. The six single15k cells are already unshielded-representable and
also pass the capped test.

## 4. What this means

- The inverse certificate correctly diagnoses that the target is **not**
  value-only implementable in 24/30 cells.
- The structural completion is the **original cap**, not a new threshold. The
  cap changes the feasible set and makes the target optimal for a common
  concave \(V\).
- V41’s threshold adjustment was unnecessary. The strict `<5732.35` test did
  not change the cap, and filtering simplex vertices was not the constrained
  polytope.
- The result gives a verifiable optimality certificate over the **complete**
  capped polytope, not a filtered subset.

## 5. Relation to V40

V40 was corrected to the same conclusion: the joint value–constraint minimum is
the original constraint \(C_1\) alone, with zero additional constraints. V42
confirms this dynamically for the 20-band model: the original cap is the
completion, and the separation oracle verifies it over the full capped set.

## 6. Limits

- The target bid is unchanged; the economic value is the cap policy’s E5 value.
  The causal selectors still choose the scalar on the reused panel.
- The separation oracle uses the exact finite-point master; the concavity
  constraints are enforced at the target and discovered alternatives. The
  separation LP checks the full capped polytope for the returned \(V\).
- The cap threshold/level are held at the E15 original; the algorithm does not
  search for a smaller shield. The unshielded failure in 24 cells establishes
  that some shield is necessary; the original cap is sufficient.
- No full 20-band charging/CVaR completion is claimed.

## 7. Files

- `scripts/v42_separation_completion.py` — master/separation loop.
- `reports/v42/v42_separation_completion.json` / `.csv` — all cells.
- `tests/test_v42.py` — regression tests.
- `reports/v41/README.md` — withdrawal note.
