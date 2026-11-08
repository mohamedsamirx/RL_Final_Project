# V24 theory: reserve–learning substitution

This report accompanies the full proof in
`docs/v24_substitution_theorem.md`. It isolates the economic mechanism behind
the V21–V24 empirical finding that explicit inventory protection substitutes
for learned inventory valuation.

## The one-step result

For a discharge decision with energy \(E\), price \(p\), degradation \(w\),
efficiency \(\eta_d\), interval \(\Delta t\), continuation value \(V\), and a
shield \(R\), the shielded discharge is

\[
d_R=\min\left\{d^*,\frac{(E-R)\eta_d}{\Delta t}\right\}.
\]

The shadow price of protection is

\[
\pi_R=(A-\lambda(R))_+,
\qquad
A=\eta_d(p-w),
\qquad
\lambda(R)=V'(R).
\]

The protected value decomposes as

\[
J_R(V)=J_0(V)-\int_0^R (A-\lambda(r))_+\,dr.
\]

This is the substitution statement: the unconstrained value of learning is
offset by the protection cost. When the shield binds, ordinary discharge is
fixed by \(R\); the learned value only values the protected inventory.

## Empirical illustration

Using the learned critic slices and \(R=6\) MWh:

| Context | Lagged price | \(A\) | \(\lambda(6)\) | \(\pi_6\) | Regime |
|---|---:|---:|---:|---:|---|
| Oct 2026, 1 h before spike | 299.81 | 274.9 | 106.3 | 168.6 | binding |
| Jun 2025, 1 h before spike | 299.99 | 275.1 | 91.3 | 183.8 | binding |
| Nov 2026, fresh holdout | 99.02 | 84.5 | 80.8 | 3.7 | nearly binding |
| Dec 2025, calm midday | 35.46 | 24.2 | 82.1 | 0.0 | slack |
| Jul 2025, negative trough | −20.37 | −28.8 | 83.2 | 0.0 | slack |

![Substitution figure](fig_substitution.png)

The high-price stress contexts have a large positive reserve shadow price; the
calm and negative-price contexts have a slack shield, where the learned value
sets the action.

## Numerical verification

`tests/test_substitution_theorem.py` checks:

- the finite-difference derivative of \(J_R\) equals \(\pi_R\) in the binding
  region;
- the shield is slack when \(\lambda(R)>A\);
- the value gap equals \(V_L(R)-V_H(R)\) when both shields bind;
- the integral decomposition reproduces \(J_0-J_R\).

## Code and artifacts

- Full proof: `docs/v24_substitution_theorem.md`
- Figure: `fig_substitution.png` / `.pdf`
- Summary: `v24_substitution_summary.json`
- Figure builder: `scripts/build_substitution_figure.py`
- Tests: `tests/test_substitution_theorem.py`

## Scope

The theorem is a one-step local result with a differentiable concave
continuation value. The scenario LP is a risk-weighted implementation; the
envelope and multiplier relation extend, but the scalar equality is replaced
by a risk-weighted dual sum. The theorem does not claim that the empirical
premium is monotone for every value function; it explains why a binding shield
removes the action channel through which learned value can act.
