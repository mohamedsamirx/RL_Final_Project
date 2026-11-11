# V36: correctness pass on the inverse test, the fixed-ladder theorem, and E15

**Status:** V36 correction report. It responds to the V35 audit. The three
headline corrections are:

1. the V35 vertex-value inverse test is only **necessary**, not sufficient; the
   exact test is the KKT/normal-cone condition;
2. the general fixed-ladder absorption theorem is **not proven** — the kink
   step has a cross-coordinate gap, and the exact test finds candidate
   counterexamples;
3. the V35 30/30 real 20-band exposure is **retracted**: it compared a
   full-LP target to a reduced inverse model. A same-model exact test finds
   **0/30** non-representable cells.

## 1. Vertex enumeration bug (fixed)

`_constraint_vertices()` encoded nonnegativity as

\[
q_i\le0
\]

instead of \(q_i\ge0\), collapsing the feasible set to \(q=0\). The corrected
constraint is

\[
-q_i\le0.
\]

The prefix/general ladder vertex functions also now include the total capacity
row. The simple ladder

\[
q_1\le E-R_1,\quad q_1+q_2\le E-R_2,\quad q_1+q_2+q_3\le q_{\max}
\]

now returns the correct vertices (e.g. 0 and \(q_{\max}e_i\) when the prefix
constraints are slack).

## 2. The vertex-value test is not exact

A linear objective plus a concave value is concave, and a concave function can
attain its maximum in the interior of a polytope. Checking only vertices is
therefore **necessary but not sufficient**. The V33 negative results survive
because they are impossibility certificates, but the V35 **positive**
fixed-ladder and 20-band claims do not.

The exact test is the KKT/normal-cone condition: for each state \(i\), there
must be a supergradient \(g_i\) of the common concave value at the target
post-energy vector such that

\[
c-\frac{\Delta t}{\eta_d}M^\top Wg_i\in N_{\mathcal Q_i}(q_i).
\]

Equivalently, for every unshielded vertex \(q\),

\[
\left(c-\frac{\Delta t}{\eta_d}M^\top Wg_i\right)\cdot(q-q_i)\le0.
\]

This is linear in \(g\), and the concavity of the piecewise-linear value is the
supporting-hyperplane system. The implementation is `feasible_exact()` in
`scripts/v35_common.py`; `exact_slack()` returns the minimum uniform
normal-cone violation.

Validation:

| Case | Vertex test | Exact test |
|---|---|---|
| V33 certificate | infeasible | **infeasible** |
| Linear-\(V_0\) target under a shield | feasible | **feasible** |

## 3. The general fixed-ladder theorem is not proven

The post-energy transformation is correct and useful:

\[
y_k=E-s_k(q),\qquad q_b=y_{b-1}-y_b.
\]

It makes the objective independent of \(E\) (up to a constant) and the feasible
set an ascending sublattice. Topkis' theorem then proves that the maximal and
minimal optimal post-energy vectors are nondecreasing in \(E\).

That is **monotonicity**, not absorption. The V35 kink construction

\[
g_{i,k}(E)=\lambda_{i,k}\min(E,PE_{i,k})
\]

needs the kink at \(PE_{i,k}\) to be inactive at every higher-energy state. The
audit's counterexample is decisive:

\[
y_i=(8,7,6),\qquad y_j=(9,8,7)
\]

is coordinatewise nondecreasing, but \(y_{j,3}=7<8=y_{i,1}\). A kink at 8 can
therefore affect the higher state's third scenario. Coordinatewise monotonicity
does not give the needed cross-coordinate ordering.

The exact re-check of the V35 fixed-ladder scans:

| Scan | Cells | Exact-infeasible |
|---|---:|---:|
| E2 fixed ladders | 311 | 0 |
| E8 targeted | 4,603 | **29** |
| E11 active-set boundary | 5,420 | 0 |
| E3 prefix control | 288 | 0 |
| E3 general \(H\) | 300 | 0 |

The 29 E8 cells have minimum normal-cone slack 0.11–57.86 (median 12.75).
They are candidate counterexamples to the general absorption theorem, not
numerical noise at the \(10^{-6}\) tolerance. At least one (trial 9931) has no
binding prefix and appears to be a nonsmooth/tie-break case; it needs
independent verification. The correct status is therefore:

- **all-binding, constant-active-set case: proven;**
- **general fixed-ladder absorption: unproven, with 29 exact KKT failures in
  4,603 targeted cells;**
- the exact failures are the right object for the next characterization, not a
  theorem to be claimed.

## 4. The 30/30 real 20-band exposure is retracted

V35 E15 generated targets in the full LP (charging, CVaR, trailing scenarios)
and tested them in a reduced discharge-only, equal-weight, risk-neutral model.
That mismatch can create a spurious gap.

The same-model test (`scripts/v36_e15_consistent.py`) uses:

- the same 20-band discharge grid;
- the same seven quantile scenarios and equal weights;
- the same hand piecewise-linear \(V_0\);
- the same risk-neutral objective;
- the same absolute-cap or fixed-ladder shield;
- the exact KKT inverse test.

| Controller | Event cells | Non-representable |
|---|---:|---:|
| cap 0.05–0.40 MWh | 30 | **0** |
| fixed 4/4/4/0 | 5 | **0** |

The V35 **30/30** is therefore a model-mismatch artifact. The real 20-band
adaptive-cap exposure is **not established**.

## 5. The economic result is corrected but still below the scalar

The V35 units correction stands: the cap is MWh per five-minute interval, and
the old 2/4 MWh caps were non-binding. The corrected frontier is:

| Controller | Mean AUD/event | Min |
|---|---:|---:|
| scalar R=16 | **96,032** | 2,355 |
| cap 0.05 MWh | 80,933 | 5,744 |
| cap 0.10 MWh | 53,852 | 8,219 |
| fixed 4/4/4/0 | 51,050 | 8,631 |
| cap 0.15 MWh | 43,275 | 8,976 |
| cap 0.20 MWh | 31,497 | 4,661 |
| cap 0.30 MWh | 16,494 | 4,649 |
| no reserve | 13,534 | 1,368 |

The best cap is better than the fixed ladder and no-reserve, but **still
15,099 AUD/event below the scalar**. The five events are reused; this is
exploratory, not prospective. The cap is static, not a learned adaptive
controller.

## 6. What survives

- The V33 three-band separation and the 166.67 AUD objective-regret bound.
- The all-binding, constant-active-set absorption theorem.
- The post-energy transformation and the Topkis monotonicity lemma.
- The distinction between fixed protection \(y_k\ge R_k\) and absolute
  protection \(y_k\ge E-c\).
- The economic units correction: the cap is per-interval energy, and the old
  2/4 MWh caps were non-binding.
- The December 2026 pre-registration (frozen, no data, no FWER claim).

## 7. What is not established

- A general fixed-ladder absorption theorem.
- That the 29 exact E8 failures are genuine counterexamples (they are
  candidates; trial 9931 needs a nonsmooth verification).
- That the real 20-band adaptive cap is non-representable (same-model 0/30).
- That any adaptive cap beats the scalar baseline (it does not in the five
  reused events).
- A learned adaptive controller.

## 8. Next steps

1. **Resolve the 29 E8 KKT failures**: for each, construct the exact
   nonsmooth witness or prove infeasibility; classify active-set changes,
   total-capacity binding, and cross-coordinate overlaps.
2. **Correct the absorption proof or replace it with a characterization**:
   the post-energy lattice gives monotonicity; the missing step is a
   cross-coordinate condition, perhaps an interval-separation or
   active-set-constant condition.
3. **Full-model exact test**: include charging, CVaR, and the trailing scenario
   distribution in both target generation and inverse test.
4. **Economic comparison**: the cap is still below the scalar; a learned
   adaptive cap must beat or match the scalar and the fixed ladder on a
   prospective panel.
5. **Tests**: add analytical counterexamples/known feasible cases for the exact
   test; do not rely only on saved JSON summaries.

## 9. Files

- `scripts/v36_exact_check.py` — exact re-check of the V35 scans.
- `scripts/v36_e15_consistent.py` — same-model 20-band test.
- `reports/v36/v36_exact_check.json` — exact scan results.
- `reports/v36/v36_e15_consistent.json` — same-model 20-band results.
- `scripts/v35_common.py` — corrected vertices, `feasible_exact`, `exact_slack`.
