# Conditional inventory guarantee for the spike-reserve carve-out

**Status:** V21 correctness note.

## 1. The constraint

Let \(q_{d,b}\ge 0\) be the discharge quantity offered in band \(b\), with
price \(p_b\).  The spike reserve \(R\ge 0\) is enforced by the deterministic
constraint

\[
\boxed{
\frac{\Delta t}{\eta_d}
\sum_{b:\,p_b<5000} q_{d,b}
\le
\max(0,E_t-R).
}
\]

This is stronger than the V19/V20 per-scenario version: it does not depend on
which lower-price bands happen to clear in the sampled scenarios.  It bounds
the **sum of all ordinary-price bands**, so every possible clearing subset is
covered.

The total post-dispatch energy remains

\[
E_{t+1}
=
E_t+\eta_c c_t\Delta t-\frac{d_t\Delta t}{\eta_d},
\]

with \(c_t\ge 0\), \(d_t\) the realized discharge, and
\(\frac{d_t\Delta t}{\eta_d}\le
\sum_{b:p_b<5000}\frac{q_{d,b}\Delta t}{\eta_d}\) whenever no spike-price
band clears.

## 2. Conditional guarantee

**Theorem.** If

1. \(E_t\ge R\),
2. every ordinary-price band that clears is included in the constraint above,
3. no band with \(p_b\ge 5000\) clears, and
4. charging is nonnegative,

then

\[
\boxed{E_{t+1}\ge R.}
\]

**Proof.**

\[
\frac{d_t\Delta t}{\eta_d}
\le
\sum_{b:p_b<5000}\frac{q_{d,b}\Delta t}{\eta_d}
\le
E_t-R.
\]

Therefore

\[
E_{t+1}
=
E_t+\eta_c c_t\Delta t-\frac{d_t\Delta t}{\eta_d}
\ge
E_t-(E_t-R)
=
R.
\]

If \(E_t<R\), the right-hand side of the constraint is zero, so ordinary
discharge is zero and \(E_{t+1}\ge E_t\) (with nonnegative charging).  The
constraint cannot create energy that is not present.

## 3. What the guarantee does and does not mean

**It does mean:**

- If the battery starts with at least \(R\) MWh, ordinary-price clearing
  cannot reduce inventory below \(R\).
- The reserve is available for the spike-price bands.
- The property holds for every possible ordinary-band clearing subset, not
  only the sampled scenarios.

**It does not mean:**

- that the high-price bands have positive offered quantity;
- that the battery will capture a spike;
- that the reserve is economically optimal;
- that the reserve survives a spike-band clearing (by design, a spike band may
  release the reserve).

A bid with zero discharge in every high-price band satisfies the reserve
constraint and captures nothing.  The V20 empirical study is therefore about
the **combination** of the inventory guarantee and the learned/hand-designed
bid quantities, not about the constraint alone.

## 4. Verification

`tests/test_stress_reserve.py` verifies:

- the deterministic reserve row exists in the differentiable QP;
- every subset of ordinary-price bands satisfies the energy bound;
- the conditional transition \(E_{t+1}\ge R\) for \(E_t\ge R\);
- the \(E_t<R\) case leaves ordinary discharge at zero;
- the evaluation scenario LP applies the same deterministic row.

The V20/V21 reserve studies report the realized pre-spike SOC and spike
capture, which are empirical consequences of the guarantee plus the bid
quantities, not consequences of the guarantee alone.
