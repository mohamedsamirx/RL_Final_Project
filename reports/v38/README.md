# V38 correction: full-model mean-objective and CVaR certificates

**Status:** corrected. The audit’s V38 objection is valid. The inverse inequality
in the first V38 implementation was reversed, and the advertised
**800 / 1875 AUD** CVaR impossibility certificate is **withdrawn**. What
survives is a valid **mean-objective** nonrepresentability certificate with
slack **18.41 AUD**, plus an exact finite-candidate **mixed-CVaR** certificate
with minimum uniform violation **382/21 = 18.190476 AUD** (see V45). The old
14.82 numerical CVaR diagnostic is withdrawn.

## 1. The reversed inequality

The first implementation imposed

\[
U_w(q^\star)-U_w(q)\le t,
\]

which says the **target is no better than the alternative**. Target optimality
requires the opposite:

\[
\boxed{U_w(q)-U_w(q^\star)\le t.}
\]

The code now uses the correct direction. The audit’s regression witness is
reproduced exactly.

### 1.1 The \(V(E)=1000E\) witness

Under the valid nondecreasing concave value \(V(E)=1000E\), with the V38
scenarios, production cash, \(\Delta t=1/12\), \(\eta=0.95\), wear 10, and
\(\beta=0.5,\alpha=0.2\):

| Bid | Mean | Mean-CVaR | Target advantage |
|---|---:|---:|---:|
| **Target \((0.57,0,4.43)\)** | **6,606.83** | **8,585.16** | — |
| Zero bid | 4,000.00 | 6,000.00 | +2,585.16 |
| Middle-only \((0,5,0)\) | 6,552.05 | 8,434.83 | +150.33 |
| Top-only \((0,0,5)\) | 6,630.19 | 8,630.19 | **−45.03** |

At \(E=8\) the same ordering holds. The target beats the zero and middle bids
but **loses to the top-only bid**. Therefore the zero+middle pair is feasible,
and the claimed AUD 800 minimal certificate is false.

## 2. Model and cap target

The reduced full model remains: three discharge bands
\(p_d=(100,300,15000)\), three charge bands \(p_c=(10,50,200)\), three
scenarios \(\pi=(150,500,20000)\), production cash, degradation, mean-CVaR
\(\beta=0.5,\alpha=0.2\), and a 0.05 MWh cap below 5000 AUD/MWh.

The cap-optimal target is

\[
q_d^\star=(0.57,0,4.43),\qquad q_c^\star=(0,0,0),
\]

objective **2789.69 AUD**. The same target is also cap-optimal for the mean
objective (\(\beta=0\), objective 2786.36), so the mean-objective certificate
is aligned with a mean-objective cap-optimal target. The unshielded target is
\(q_d=(5,0,0)\), objective **2893.06 AUD**. The cap binds exactly.

## 3. Corrected inverse results

The candidate set is all 16 \(0/q_{\max}\) discharge/charge patterns plus the
target. The CVaR dual set for \(\alpha=0.2,S=3\) is the simplex
(\(1/(\alpha S)=1.667>1\)).

| Test | Corrected minimum violation | Status |
|---|---:|---|
| Full 17-candidate set, mean objective, nondecreasing \(V\) | **18.41 AUD** | **Certified** |
| Full 17-candidate set, mean objective, unrestricted \(V\) | **10.54 AUD** | **Certified** |
| Minimal pair `d005c005` + `d050c000`, nondecreasing \(V\) | **18.41 AUD** | **Certified** |
| Minimal pair, unrestricted \(V\) | **0.00 AUD** | **Not a certificate** |
| Full 17-candidate set, mean-CVaR \(\beta=0.5\), exact per-bid worst scenario | **18.190476 AUD** | **Certified (V45)** |
| Minimal zero + middle pair, CVaR | **0.00 AUD** | **Feasible** |
| Minimal pair at a single state | **0.00 AUD** | **Feasible** |
| V37 top + middle pair, CVaR | 2.10 AUD | Corrected, not 0 |
| Full set, mean objective, zero + middle | **0.00 AUD** | Feasible |

The **mean-objective certificate** is valid: over the 17-candidate set, no
common concave \(V\) can make the cap target optimal. The minimum uniform
violation is **18.41 AUD** for nondecreasing \(V\) and **10.54 AUD** for
unrestricted concave \(V\). The compact pair `d005c005` (top+charge) and
`d050c000` (mid-only) attains 18.41 AUD for nondecreasing \(V\), but it is
**feasible for unrestricted \(V\)** (slack 0). The full 17-candidate set is the
certificate that survives both function classes. Results are stable across
HiGHS simplex, interior-point, and tight-tolerance solves.

The pair certificate also has a compact **dual/Farkas witness**: weights
0.4394 on the state-0 `d005c005` optimality row, 0.5606 on the state-1
`d050c000` row, and seven concavity rows. The \(V\) and \(g\) coefficients
cancel; the remaining right-hand side is 18.41 AUD. The dual is stored in
`minimal_mean_pair.dual` in the JSON. This is an independently checkable
linear certificate, not just an LP status.

The violated alternatives are charging-assisted top/middle bids such as
`d050c005` and `d005c005` at \(E=4\), and `d050c500` at \(E=8\). They beat the
target by 18.41 AUD in the mean objective.

## 4. The CVaR case is certified (V45)

The earlier **14.82 AUD** extreme-weight diagnostic was wrong: one shared
worst-scenario selector modelled \(\min_s A_s-\min_s B_s\) as
\(\min_s(A_s-B_s)\), and the mean continuation value was omitted. V45 replaces
it with the exact disjunctive MILP: one worst-scenario selector per bid, one
auxiliary \(m_k\) per bid, the mean value on both sides, and the correct
\(-Mz\) lower-bound sign. The result is

\[
t^\star=\frac{382}{21}=18.19047619047619\ \text{AUD}
\]

over the 17-candidate set, attained by `d050c500` at state 1 and by
charging-assisted alternatives at state 0. No common nondecreasing concave
\(V\) can make the cap target optimal.

The mixed-weight objection is resolved for this model. For
\(\alpha=0.2,S=3\), \(1/(\alpha S)=5/3>1\), so the CVaR dual set is the full
simplex; the minimum of a linear function over the simplex is attained at a
one-hot vertex. Mixed risk weights therefore do not change the evaluation of a
fixed bid. A fixed-selection LP with no binaries or big-M reproduces the
certificate to \(6.8\times10^{-14}\), and the \(\beta=0\) cross-check returns the
published mean certificate 18.414742952064728.

This is a **finite-candidate** certificate, not a continuous-model claim:
fractional band splits can attain larger violations at the returned \(V\)
(e.g. \(q=(0,0.57,0,0,0,5)\), 315.09 AUD). See `reports/v45/README.md`.

## 5. What survives and what is withdrawn

**Survives:**

- The cap-optimal target \(q_d=(0.57,0,4.43)\), \(q_c=0\).
- A valid **mean-objective** full-model nonrepresentability certificate with
  slack **18.41 AUD**, including production cash, charging, and degradation.
- The V37 production-scaled 3-band separation and the \(V=1000E\) regression
  witness.
- An exact finite-candidate **mixed-CVaR** certificate at **18.190476 AUD**
  (V45), verified by a fixed-selection LP and a mean cross-check.

**Withdrawn:**

- The AUD **800** zero+middle minimal certificate.
- The AUD **1875.91** full-set CVaR impossibility claim.
- The statement that the zero bid is the essential full-model alternative.
- The claim that the V37 top+middle pair is representable with CVaR (corrected
  slack 2.10).
- The **14.82 AUD** “CVaR open” diagnostic and the open status.
- Any claim that a CVaR gap larger than 18.190476 follows from the reduced
  model; the continuous-model extension is still open.

## 6. Next steps

1. **Continuous CVaR separation.** The 17-candidate certificate does not cover
   fractional band splits. A continuous separation oracle (solve the inverse
   LP for a candidate \(V\), add the worst fractional bid, re-solve the master)
   is the natural next step.
2. **Full 20-band extension.** The current model is a 3-band/3-scenario
   reduction. The same exact per-bid selector formulation can be embedded in
   the 20-band synthesis.
3. **Mean-objective V38 as the conservative claim.** The 18.41 AUD gap is small
   but valid; it shows the cap target survives charging and degradation.

## 7. Files

- `scripts/v38_full_model_certificate.py` — corrected sign, V=1000E witness,
  mean-objective certificate, CVaR status.
- `reports/v38/v38_full_model_certificate.json` — corrected results.
- `scripts/v45_cvar_exact.py` — exact mixed-CVaR MILP and checks.
- `reports/v45/v45_cvar_exact.json` — CVaR certificate.
- `tests/test_v38.py`, `tests/test_v45.py` — regression tests.
