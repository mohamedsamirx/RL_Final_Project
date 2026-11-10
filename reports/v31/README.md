# V31: A minimal nonrepresentability certificate for price-contingent shields

**Status:** V31 report, corrected after the v27 audit. The first implementation
of the inverse-optimization test had a concavity indexing bug; its zero-gap
result was invalid. With the corrected test, a minimal two-band, two-scenario,
two-state shield is **not representable** by any concave continuation value.
This is the structural gap the V30 step test failed to find.

## 1. The corrected inverse test

For a shielded bid \(q_i^R\) at state \(i\), a concave value \(V\) supports it
without the shield iff there are subgradients \(g_{i,s}\) at the post-interval
energies \(E'_{i,s}\) such that

\[
c^\top(q-q_i^R)
+
\sum_s w_s g_{i,s}
\left(E'_{i,s}(q)-E'_{i,s}(q_i^R)\right)
\le 0
\qquad\forall q\in\mathcal Q_0,
\]

and

\[
V_{i,s}\le V_{j,t}+g_{j,t}(E'_{i,s}-E'_{j,t})
\qquad\forall (i,s),(j,t).
\]

The variables are \(g\) then \(V\). The V31 implementation had

```python
row[a_index] = 1.0   # wrong: this is g_a, not V_a
```

instead of

```python
row[n + a_index] = 1.0
```

so the value variables were unconstrained and concavity was not enforced. All
three V31 scripts are fixed. An explicit test now checks that decreasing slopes
are feasible and increasing slopes are infeasible.

## 2. Minimal counterexample

Parameters:

- bands \(p=(150,450)\) AUD/MWh;
- scenarios \(\pi=(175,650)\), weights \(w=(0.70560,0.29440)\);
- state 1: \(E_1=10.142\), shield cap \(q_1\le 2.027\), target \(q^R_1=(0,0)\);
- state 2: \(E_2=6.377\), shield cap \(q_1\le 2.943\), target \(q^R_2=(2.943,0)\).

At state 1, comparing \(q^R_1=(0,0)\) with the unshielded vertex \((0,5)\)
requires the marginal value at \(E=10.142\) to satisfy

\[
g(10.142)\ge \frac{c_2}{w_2}=650.
\]

At state 2, comparing \(q^R_2=(2.943,0)\) with \((0,5)\) requires

\[
30.3+1.471\,g(3.434)\le0
\qquad\Longrightarrow\qquad
g(3.434)\le -20.58.
\]

But \(3.434<10.142\), and concavity requires the marginal at the lower energy
to be at least the marginal at the higher energy:

\[
g(3.434)\ge g(10.142)\ge650.
\]

Contradiction. No concave continuation value can reproduce both shielded bids.
Certificate: `reports/v31/v31_minimal_certificate.json`.

This is a genuine structural nonrepresentability result for the restricted LP
(two discharge bands, two scenarios, two states, no CVaR, no charging).

## 3. Search results after the fix

| Search | Cases | Counterexamples |
|---|---:|---:|
| Two-band random, targets from a linear value | 5,000 | 0 |
| Three-band random, two thresholds | 67 (stopped at first) | **1** |
| Shield-vertex enumeration, two bands, two states | 3 (stopped at first) | **1** |

The two-band random search still finds no counterexample because it samples
shielded optima of a linear value, not the shield-vertex boundary. The vertex
enumeration starts from the boundary and finds the minimal case immediately.
The three-band search finds a second, richer counterexample at trial 84.

The earlier “72,262 tests, zero nonrepresentable” result is withdrawn. It was
produced by the indexing bug.

## 4. Why the V30 step test missed it

V30 looked for a nonconstant reserve-dual step **within one state's active
bands**. The minimal counterexample has a single active band at each state; the
conflict is **across states**, through the concavity requirement. The local step
is constant at both states, yet no common value exists. This is exactly why the
inverse-optimization formulation, not the dual-step count, is the right object.

## 5. What this reopens

The structural-shielding premise is supported, but the gap is not yet shown to
be common or economically large. The next questions are:

1. **Prevalence.** Sample shield-vertex pairs systematically and estimate how
   often the common-value system is infeasible. The first vertex instance being
   infeasible suggests the gap may not be exotic.
2. **Admissible value classes.** The current test allows unbounded gradients.
   Impose economically defensible bounds (e.g., marginal value between 0 and
   the market cap) and see whether the gap grows.
3. **Minimal structural shielding.** For an infeasible target, find the smallest
   set of reserve constraints that restores representability; this is the
   algorithmic goal proposed in v25/v26.
4. **Economic significance.** A nonrepresentable bid is not automatically
   valuable. Compare the target shield's revenue with the best admissible
   value-only bid on the frozen panel.

## 6. Limits

- The counterexample is for the restricted LP (two bands, two scenarios, two
  states, no CVaR, no charging).
- Infeasibility is a statement about exact reproduction, not about approximate
  or learnable reproduction.
- Unbounded gradients make representability easier, not harder; the gap is
  therefore a lower bound on the admissible-class gap.
- The search is not a prevalence estimate; the vertex search stops at the first
  counterexample.

## 7. Files

- `scripts/v31_representability.py` — fixed two-band exact test and
  `concavity_feasible` check.
- `scripts/v31_representability_general.py` — fixed three-band search.
- `scripts/v31_counterexample_enum.py` — fixed shield-vertex search.
- `scripts/v31_minimal_certificate.py` — minimal certificate.
- `reports/v31/v31_search.json`, `v31_search_general.json`,
  `v31_vertex_search.json` — corrected search outputs.
- `reports/v31/v31_minimal_certificate.json` — the 650 vs −20.58 certificate.
- Compressed raw search CSVs in `reports/v31/*.csv.gz`.
