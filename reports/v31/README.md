# V31: Structural representability of price-contingent battery bids

**Status:** V31 report. A focused mathematical test of the V30 representation
claim. Result: **the correction is real, and the structural-shielding premise is
not supported.** In 72,262 exact tests on small scenario LPs, every
shield-achievable bid was representable by a concave continuation value. The
next bottleneck is multi-period continuation accuracy, not a representational
impossibility.

## 1. The error being corrected

V30 claimed that a state-only continuation value contributes a common marginal
to every active bid band, so a nonconstant reserve-dual step would make the
shield nonrepresentable. That is false for the implemented LP. With clearing
mask \(M_{sb}=\mathbf 1[\pi_s\ge p_b]\),

\[
\frac{\partial J}{\partial q_b}
=
\Delta t\sum_s w_s M_{sb}
\left[(\pi_s-w)-\frac{V'(E'_s)}{\eta_d}\right].
\]

The continuation term is a scenario-weighted average over the scenarios in
which band \(b\) clears. Bands with different clearing sets can therefore have
different effective continuation costs without any reserve ladder. The
reserve-dual step \(s_b\) is not the relevant object; the interaction of
\(M_{sb}\) and the reserve incidence matrix \(H_{kb}\) is.

## 2. Exact representability test

At a state \(i\), let \(q_i^R\) be the shielded bid and \(E'_{i,s}\) the
post-interval energy under scenario \(s\). We ask whether a concave \(V\)
exists such that \(q_i^R\) is optimal in the unshielded feasible set
\(\mathcal Q_0\).

For a subgradient \(g_{i,s}\in\partial V(E'_{i,s})\), concavity gives the
support inequality

\[
c^\top(q-q_i^R)
+
\sum_s w_s g_{i,s}
\left(E'_{i,s}(q)-E'_{i,s}(q_i^R)\right)
\le 0
\qquad \forall q\in\mathcal Q_0,
\]

and concavity across all sampled points is imposed by

\[
V_{i,s}\le V_{j,t}+g_{j,t}(E'_{i,s}-E'_{j,t})
\qquad\forall (i,s),(j,t).
\]

The support condition is checked at the vertices of \(\mathcal Q_0\), which is
exact because the expression is linear in \(q\). The whole system is a linear
feasibility problem in \((g,V)\). Feasibility is necessary and sufficient for a
piecewise-linear concave value on the sampled points; infeasibility is a
structural nonrepresentability certificate.

The test is for the restricted LP: fixed scenarios, discharge only, no CVaR.
It is exact within that class.

## 3. Search results

| Search | Instances / pairs | Nonrepresentable |
|---|---:|---:|
| Two bands, two scenarios, two states, random shield | 5,000 | **0** |
| Three bands, two/three scenarios, two thresholds, two states | 3,262 | **0** |
| Shield-vertex enumeration, two bands, two states, 64,000 pairs | 64,000 | **0** |
| **Total** | **72,262** | **0** |

The vertex search is the strongest test: for every random problem it enumerates
the vertices of the shielded feasible set, checks that each target is
shielded-achievable by some concave value, then tests whether one common
concave value reproduces both targets without the shield. Every pair passed.

The V30 "0 of 1,836 step ranges" observation is not evidence for this result;
it measured the wrong object. V31 replaces it with the exact inverse test.

## 4. Interpretation

Within the restricted LP, **shielded bids are consistently representable by
concave continuation values.** The structural-shielding hypothesis — that a
meaningful part of protection cannot be expressed by a value function — is not
supported by these tests.

This has two consequences:

1. The V26–V30 critic–shield gap is more likely a **multi-period continuation
   accuracy** problem than a representational impossibility. A shield can be
   mimicked by a sufficiently flexible value on the tested states; the learned
   critics fail because their values are inaccurate, not because the class is
   structurally too small.
2. The proposed "minimal structural shielding" algorithm has no demonstrated
   gap to fill. Building it now would be a solution in search of a problem.

This is a negative result, but a decisive one for the research direction: it
closes the representability branch and redirects effort to the multi-period
value model and onset-aware protection.

## 5. Limits

- The test covers small LPs: two or three bands, two states, two or three
  scenarios, no CVaR, no charging, fixed scenario grids. It is not a proof for
  the full trading LP.
- The search is random/exhaustive over a restricted parameter grid, not a
  general theorem.
- Feasibility means a concave value exists at the sampled points; it does not
  guarantee a simple, low-complexity, or learnable representation.
- The result does not say every shield is economically useful; it says the
  decision is not ruled out by value-function representability in this class.

## 6. What V31 establishes

1. **The V30 representation proposition is invalid** and is withdrawn.
2. **No structural gap was found** in 72,262 exact tests on small scenario LPs.
3. **The likely bottleneck is multi-period continuation accuracy**, not the
   expressive class of state-only values.
4. **The next step is not minimal structural shielding.** It is a better
   multi-period value model, evaluated on onsets, with the scalar fallback.

## 7. Files

- `scripts/v31_representability.py` — exact two-band feasibility test and
  random search.
- `scripts/v31_representability_general.py` — three-band generalization.
- `scripts/v31_counterexample_enum.py` — 64,000-pair shield-vertex search.
- `reports/v31/v31_search.json` and `v31_search.csv.gz` — two-band results.
- `reports/v31/v31_search_general.json` and `.csv.gz` — three-band results.
- `reports/v31/v31_vertex_search.json` and `.csv.gz` — vertex enumeration.
- `docs/v30_advantage_equivalence.md` — corrected theory note with the exact
  test and the withdrawn step condition.
