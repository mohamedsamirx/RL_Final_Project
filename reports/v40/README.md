# V40 correction: joint value–constraint completion is C1 alone

**Status:** corrected after the V40 audit. The fixed-value set cover that
selected \(C_1+C_2\) is **not globally minimal**. With the original cap \(C_1\)
and \(V_0=0\), the target is already cap-optimal. The joint
value–constraint minimum is therefore **\(C_1\) alone**, with **zero additional
constraints**.

## 1. The two different problems

The fixed-value completion asks

\[
\min_R\ \Omega(R)\quad\text{subject to}\quad
q^\star\in\arg\max_{q\in\mathcal Q(R)}J(q;\widehat V,E),
\]

where \(\widehat V\) is the particular value function returned by the
unshielded inverse certificate. The V40 set cover solved this problem and found
\(C_1+C_2\).

The desired joint problem is

\[
\min_{V,R}\ \Omega(R)\quad\text{subject to}\quad
q^\star\in\arg\max_{q\in\mathcal Q(R)}J(q;V,E).
\]

These are not the same. Fixing \(\widehat V\) overstates the protection needed,
because changing the value function can make the original cap sufficient.

## 2. Joint check

With the original cap

\[
C_1:\quad q_{d1}+q_{d2}\le0.57
\]

and \(V_0=0\), the reduced full-model LP returns exactly

\[
q_d^\star=(0.57,0,4.43),\qquad q_c^\star=0
\]

at both states. This is the cap-optimal target, so \(C_1\) alone implements it.
No top-band cap or charge cap is needed.

| Quantity | Value |
|---|---:|
| Fixed-value set cover | \(C_1+C_2\) |
| Fixed-value completed candidates | 5 actions |
| Joint value–constraint minimum | **\(C_1\) alone** |
| Additional constraints | **0** |
| Target cap-optimal with \(C_1,V_0=0\) | **True** |

## 3. Why the blocker analysis was misleading

The 9 blockers are alternatives that beat the target under the **unshielded**
value function \(\widehat V\). Once the cap \(C_1\) is enforced, the feasible
set changes and the relevant value function can be \(V_0=0\). The blockers are
then irrelevant: the target is the constrained optimum by construction.

This is the key lesson for the structural-completion algorithm:

> The inverse certificate identifies why the target fails **without**
> protection. It does not directly tell us how much protection is needed
> **with** protection, because the protection changes the value function and
> the feasible set.

A correct algorithm must jointly optimize \(V\) and \(R\), or at least
re-optimize \(V\) after adding each candidate constraint.

## 4. What remains useful

- V41 failed that standard and is withdrawn: its threshold did not change the
  feasible set, and filtering old simplex vertices was not the constrained
  polytope. V42 implements the exact normal-cone LP over capped vertices and finds the original cap is
  already sufficient (30/30 capped-optimal).
- The fixed-value set cover remains a diagnostic of which alternatives the
  unshielded certificate regards as blockers, but it is not the minimality
  result.
- The constructive research direction survives; its optimization formulation
  and solution method were wrong in the first V40 pass.

## 5. Files

- `scripts/v40_structural_completion.py` — now reports both the fixed-value
  set cover and the joint \(C_1,V_0=0\) check.
- `reports/v40/v40_structural_completion.json` — corrected fields.
- `tests/test_v40.py` — regression tests.
