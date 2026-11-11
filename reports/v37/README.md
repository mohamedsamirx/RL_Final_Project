# V37: a minimal production-consistent absolute-cap certificate

**Status:** analytic certificate plus exact numerical verification. A 2-state,
3-band, 3-scenario instance with production cash coefficients and units is
nonrepresentable: the cap-optimal target cannot be made unshielded optimal by
any nondecreasing concave continuation value. The explicit contradiction has a
**57.48 AUD** margin; the occurrence-specific exact LP has Phase-I slack
**4.87 AUD** and the max-regret LP gives **4.91 AUD**. The original V33
certificate remains the larger quantitative separation at **166.67 AUD**.

## 1. The instance

| Object | Value |
|---|---|
| Bands \(p\) (AUD/MWh) | \((100,300,1000)\) |
| Scenarios \(\pi\) (AUD/MWh) | \((150,500,2000)\) |
| Weights | \((1/3,1/3,1/3)\) |
| Wear | 0 AUD/MWh |
| Dispatch | \(\Delta t=1/12\) h |
| Discharge efficiency | \(\eta_d=0.95\) |
| Capacity | \(q_{\max}=5\) MW |
| Absolute cap | \(q_1+q_2\le 0.57\) MW (0.05 MWh below 5000) |
| States | \(E_L=4\), \(E_H=8\) MWh |
| Target | \(q=(0.57,0,4.43)\) at both states |

The production cash coefficient is

\[
c_b=\Delta t\sum_s w_s\,\mathbf 1\{\pi_s\ge p_b\}\,\pi_s
=(73.6111,\ 69.4444,\ 55.5556).
\]

Because \(c_1>c_2>c_3\), the cap-constrained cash optimum for \(V_0=0\) is
\(q_1=0.57\), \(q_2=0\), \(q_3=4.43\): put the capped quantity in the
highest-cash low band and the remainder in the top band. The unshielded cash
optimum is \(q=(5,0,0)\), so the cap changes the bid.

The target is generated and verified by `scripts/v37_cap_certificate.py`; the
cap LP returns exactly the target at both states. This is a reduced certificate
distilled from the 20-band event, not the full deployed LP.

## 2. Analytic contradiction

Let \(a=0.57\), \(Q=5\), \(h=\Delta t/\eta_d=0.0877193\). The target
post-energies are

\[
\text{low}:\ (3.95,3.95,3.5614),\qquad
\text{high}:\ (7.95,7.95,7.5614).
\]

### 2.1 Low state

Compare the target with the top-only bid \(q'=(0,0,5)\). The target earns
\(a(c_1-c_3)=10.2917\) AUD more immediately. The top-only bid leaves 0.05 MWh
more energy in the two scenarios where the top band does not clear, so target
optimality implies

\[
\frac{2}{3}\bigl(V(4)-V(3.95)\bigr)\le 10.2917
\quad\Longrightarrow\quad
V(4)-V(3.95)\le 15.4375.
\]

### 2.2 High state

Compare with the mid-only bid \(q'=(0,5,0)\). It earns

\[
5c_2-a c_1-(5-a)c_3=59.1528
\]

AUD more immediately. It leaves 0.05 MWh more energy in scenario 1 and
0.3886 MWh less in scenario 2. Define

\[
D=V(7.95)-V(7.5614).
\]

Target optimality implies

\[
59.1528+\frac{1}{3}\bigl(V(8)-V(7.95)\bigr)-\frac{1}{3}D\le 0.
\]

Since \(V\) is nondecreasing, \(V(8)-V(7.95)\ge0\), hence

\[
D\ge 3(59.1528)=177.4583.
\]

### 2.3 Concavity

On the ordered points \(3.95<4<7.5614<7.95\), concavity gives

\[
\frac{V(4)-V(3.95)}{0.05}
\ge
\frac{V(7.95)-V(7.5614)}{0.3886},
\]

so

\[
D\le \frac{0.3886}{0.05}(15.4375)=119.9792.
\]

This contradicts \(D\ge177.4583\). The margin is **57.4792 AUD**. No
nondecreasing concave continuation value can make the target unshielded
optimal.

## 3. Exact numerical verification

`scripts/v37_cap_certificate.py` constructs the instance, verifies the cap LP
returns the target, and runs the occurrence-specific exact and max-regret LPs:

| Quantity | Value (AUD) |
|---|---:|
| Phase-I slack, monotone \(V\) | **4.8739** |
| Phase-I slack, unrestricted \(V\) | **4.8739** |
| Max-regret LP, monotone \(V\) | **4.9099** |
| Max-regret LP, unrestricted \(V\) | **4.9099** |
| Analytic contradiction margin | **57.4792** |

The exact LP is infeasible for both the monotone and unrestricted classes. The
analytic proof covers the economically natural nondecreasing class; the
numerical certificate is stronger for this instance.

## 4. Relation to the 20-band result and V33

- The 20-band production-consistent reduction is **24/30** binding-cap cells
  nonrepresentable, fixed ladder **0/5** (`reports/v36/README.md`). The
  single15k event is the representable exception.
- V37 shows the 20-band gap is not a high-dimensional artifact: a 3-band,
  3-scenario reduction already contains the mechanism.
- The mechanism is the cap-forced split between the **high-cash low band** and
  the **lower-cash top band**, combined with a mid-band alternative that forces
  a large value drop over a short energy interval. Concavity cannot supply that
  drop while respecting the low-state bound.
- V33 remains the larger quantitative certificate: 3 bands, 3 scenarios,
  2 states, every cap \(c<5\), and **166.67 AUD** objective regret. V37’s
  contribution is minimality and production consistency, not a larger number.

## 5. Limitations and next steps

- V37 is a **reduced discharge-only, risk-neutral** model. It does not include
  charging, CVaR, or the deployed continuation value. The full-model extension
  is the next theoretical step.
- The analytic proof assumes \(V\) nondecreasing. The exact test is infeasible
  unrestricted as well, but a separate unrestricted analytic certificate is not
  given here.
- The single15k event in the 20-band reduction is representable despite a
  binding cap. Characterizing that exception is the natural complement to the
  V37 mechanism.
- The certificate is a **static** cap. It does not claim that an adaptive or
  learned cap beats the scalar reserve; the economic frontier in
  `reports/v35/experiments.md` still has the scalar at 96,032 AUD/event and the
  best cap at 80,933.

## 6. Files

- `scripts/v37_cap_certificate.py` — instance, cap LP, exact slack, max regret.
- `reports/v37/v37_cap_certificate.json` — all certificate quantities.
- `tests/test_v37.py` — regression tests.
- `scripts/v35_common.py` — `exact_slack_occ`, `feasible_exact_occ`,
  `max_regret_occ`.
