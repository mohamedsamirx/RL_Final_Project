# V49.3.2 audit: forward reconstruction and CVaR fixed points

**Scope.** This note records the response to the prior V49.3.2 forward-reconstruction
and CVaR audit. Two implementation problems were real; one proposed
diagnosis was too strong. The economic search is not reopened.

## 1. The left-flat supporting line was a real bug

The old reconstruction in `v49_representability_full.py` and
`v49_representability_joint.py` appended a flat line at the minimum saved
value:

```python
s_list = [0.0] + s_list + [0.0]
b_list = [float(V[0])] + b_list + [float(V[-1])]
```

The forward LP evaluates the continuation value as the minimum over supporting
lines. For the February 2024 certificate the saved knots are

| Energy (MWh) | V (AUD) |
|---:|---:|
| 15.665682 | −45.433969 |
| 16.104889 | 0 |
| 16.500172 | 20.099582 |

The extra left line is `L(E) = −45.433969`. At `E = 16.104889` the forward
value is therefore `min(0, −45.433969, 20.099582) = −45.433969`, not the
certificate value `0`. The old forward test was evaluating a different
function.

**Repair.** The forward LP now uses the inverse solution's own supergradients:

\[
V(E)=\min_s\{V(E_s)+g_s(E-E_s)\}.
\]

No flat left extension is added. The reconstructed function reproduces every
saved knot to about `1.7e-8` AUD.

**Consequence.** The earlier "5 MW forward mismatch" was a reconstruction
artifact. With the repaired function the forward LP reproduces the target bid
and has negligible objective regret:

| State | Max q difference | Objective regret |
|---|---:|---:|
| February 2024 cluster, t=516 | `3.6e-14` MW | `2.6e-8` AUD |
| November 2024 long, t=2216 | `3.5e-9` MW | `2.8e-8` AUD |
| April 2025 short, t=1073 | `3.8e-9` MW | `9.0e-9` AUD |

The single-state full 10-band CVaR/charging certificates are valid for the
tested fixed CVaR weights. The V49.2 "model-class reversal" remains withdrawn;
there is no reversal, because the single-state model is representable.

## 2. The CVaR consistency flag was real but the proposed criterion was too strong

The old code computed `w_new` from the inverse value function and checked that
`w_new` was a valid CVaR weight vector. That check is nearly tautological: it
does not check the weights actually used to solve the inverse LP. The audit in
v40 correctly identified this.

v40 proposed requiring `w_new = w_LP`. That is sufficient but stronger than
necessary. For scenario payoffs \(y\), lower-tail CVaR is the concave function
\(C(y)=\min_{w\in W}w^\top y\), where
\(W=\{w:0\le w_i\le 1/(\alpha S),\ \sum_i w_i=1\}\).
The fixed-point check requires

\[
\boxed{w_{\mathrm{LP}}\in \operatorname{argmin}_{w\in W}w^\top y.}
\]

These minimizing weights are supergradients of \(C\) with respect to
payoffs. With losses \(\ell=-y\), upper-tail CVaR is convex and the same
weights maximize \(w^\top\ell\), giving subgradients with respect to losses.
Ties can admit several valid weights.

**Repair.** The code now tests risk-envelope feasibility and equality of the weighted
payoff with lower-tail CVaR. A damped fixed-point
iteration is used to find a valid weight vector. Runs that do not find one are
reported as `joint_unconverged_subgradient`, not as nonrepresentability
certificates.

**Results after the repair.**

| Test | Total | Converged certificates | Unconverged | Representable |
|---|---:|---:|---:|---:|
| Controlled joint, six caps | 18 | **13** | **5** | **0** |
| Seven initializations × three caps | 63 | **49** | **14** | **0** |

Every one of the 18 and 63 runs reports positive tested slack. A converged run
certifies nonrepresentability for the weights used. The unconverged runs are
not counted as impossibility certificates, and the full CVaR subgradient space
is not exhausted. The earlier **"63/63 nonrepresentable"** wording is therefore
retracted as a theorem claim; the supported statement is:

> No tested configuration is representable. 49/63 runs are converged
> fixed-weight certificates, 14/63 are unconverged, and all report positive
> tested slack. The full CVaR subgradient space is not exhausted.

## 3. Literature anchors

- Chan, Mahmood & Zhu (2025), *Inverse Optimization: Theory and Applications*,
  Operations Research 73(2):1046–1074: inverse linear programs are
  characterized by primal-dual feasibility/complementary slackness, so an
  inverse certificate must be checked against the forward optimality
  conditions, not only against a stored residual.
- Rockafellar & Uryasev (2000), *Optimization of Conditional Value-at-Risk*:
  CVaR is a convex risk measure with a scenario LP representation; the
  risk envelope yields the payoff minimum and the loss maximum described
  above. This is the basis for the membership test.
- Li (2021), *Inverse Optimization of Convex Risk Functions*: inverse risk
  problems are convex programs when the risk function class is convex, which
  supports treating CVaR weights as a convex subdifferential object rather than
  a single deterministic selection.

## 4. Tests added

`tests/test_v49.py` now checks:

- supporting hyperplanes reproduce the inverse knot values within `1e-7` AUD;
- the old flat-left extension corrupts the reconstruction;
- the value function is nondecreasing and its segment slopes are nonincreasing;
- `cvar_subgradient_valid` accepts a valid subgradient, rejects a perturbed
  one, and `cvar_projection` returns a valid subgradient;
- forward objective regret, not only bid equality;
- converged and unconverged joint runs are counted separately;
- the unconverged runs are never reported as certificates.

Full suite: **511 passed**.

## 5. Claims retained

- The corrected boundary layer `0.4392067575` MWh and boundary-local
  equivalence.
- The tuned-constant challenge (`R = 15.80` captures 90.1% of the total gain).
- The local shadow versus long-term advantage result (Spearman `−0.098`).
- The reduced three-state nonrepresentability result.
- The single-state full CVaR/charging representability, now forward-verified.
- The joint family-level separation: no representable case in the tested
  configurations, with 49/63 converged certificates and 14/63 unconverged.
- The reduced-model CVaR certificate (`18.1904761905` finite,
  `24.7065155` continuous; `315.09` witness withdrawn).

## 6. Claims not made

- No universal full-model CVaR-subgradient impossibility theorem.
- No claim that the 14 unconverged robustness runs are nonrepresentable.
- No claim that representability implies profitability.
- No new reserve sweep; the V48 prospective branch remains provenance only.
