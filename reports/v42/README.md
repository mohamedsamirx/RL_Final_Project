# V42: exact separation-oracle joint value–constraint synthesis

**Status:** corrected 20-band result and minimal-shield synthesis. The V41
threshold completion is withdrawn. Under the **original cap**, the target is
optimal over the full capped polytope in **30/30 E15 cells**. The original cap
is sufficient but **not minimal**: the exact separation oracle finds minimal
cap thresholds of **333.21 AUD/MWh** on most nonrepresentable cells and
**627.04 AUD/MWh** on 2024-11 long, with the target's tight cap level.
Single15k needs no shield.

## 1. The right problem

Given a constraint set \(R\), define

\[
\mathcal Q(R)=\left\{q\ge0:\ \sum_b q_b\le q_{\max},\quad
\operatorname{cap}_R(q)\le \ell_R\right\}.
\]

The joint value–constraint synthesis problem is

\[
\min_{V,R}\ \Omega(R)\quad\text{subject to}\quad
q_i^\star\in\arg\max_{q\in\mathcal Q(R)}J(q;V,E_i).
\]

V41 instead tried to make the target optimal **without** the cap by raising
the cap threshold. That is the wrong problem. The original cap is an
implementable constraint; the correct test is over the full capped set, and the
correct direction is to find the **smallest** cap that still implements the
target.

## 2. Separation-oracle algorithm

For each candidate threshold \(t\) and tight level
\(\ell_t=\max_i\operatorname{cap}_{t}(q_i^\star)\):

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
4. Search thresholds upward from the target's low band and take the first
   threshold whose separation set is empty.

The separation LP includes fractional cap-active bids such as
\((0.57,0,4.43)\), which filtering the original simplex vertices would miss.

## 3. Result

| Quantity | Value |
|---|---:|
| E15 cells | 30 |
| Base-unshielded representable | 6 (single15k) |
| Base-unshielded nonrepresentable | 24 |
| Capped-optimal under original 5000 cap | **30/30** |
| Minimal-shield completed | **24/24** |
| Minimal-shield failures | **0** |
| Minimal thresholds | **333.21** (most events), **627.04** (2024-11 long) |
| Maximum separation-oracle iterations | **3** |
| Single15k shield | **None needed** |

The original 5000 AUD/MWh cap is sufficient but far from minimal. The minimal
shield caps only bands up to 333.21 or 627.04, with the target's tight cap level
(0.05–0.40 MWh). The target bid is unchanged.

## 4. What this corrects

- **V41 was backwards.** Raising the threshold to 5732.35 was unnecessary; the
  correct minimal threshold is much **lower** than 5000. V41 also used a strict
  `<` comparison that did not change the feasible set, and filtered old simplex
  vertices instead of the constrained polytope. The V41 24/24 threshold result
  is withdrawn.
- **V40** was corrected to the same joint logic: the original constraint alone
  can implement the target; the fixed-value \(C_1+C_2\) set cover is not
  globally minimal.
- **The unshielded certificate is a diagnostic, not a completion rule.** It
  tells us that a shield is necessary in 24 cells. It does not tell us to add
  more constraints than necessary; the separation oracle finds the smallest
  shield.

## 5. Limits

- The search is over a one-dimensional threshold family with tight levels; a
  broader constraint family could yield an even smaller shield.
- The target bid is held fixed; the economic value is the cap policy's E5
  value. The causal selectors still choose the scalar on the reused panel.
- The master is a finite-point inverse LP; the separation oracle checks the
  full capped polytope for the returned \(V\). This is an exact optimality
  certificate at convergence, not a filtered-vertex diagnostic.
- No full 20-band charging/CVaR completion is claimed.
- The CVaR mixed-weight extension remains open. An exact MILP with binary
  worst-scenario selection was attempted; the min-scenario auxiliary did not
  validate against the true CVaR objectives, so its numbers are not used.

## 6. Files

- `scripts/v42_separation_completion.py` — master/separation loop and
  minimal-threshold search.
- `reports/v42/v42_separation_completion.json` / `.csv` — all cells.
- `tests/test_v42.py` — regression tests.
- `reports/v41/README.md` — withdrawal note.
