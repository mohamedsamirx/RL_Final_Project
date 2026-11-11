# V38: full-model certificate with charging and CVaR

**Status:** certified reduced full-model nonrepresentability result. The
production-consistent cap target survives charging, degradation, and mean-CVaR;
it is not representable by a common concave continuation value in the reduced
full model. The certificate is a finite-candidate LP infeasibility with a large
margin, not a diagnostic.

## 1. Model

The reduced full model has:

- three discharge bands \(p_d=(100,300,15000)\) AUD/MWh;
- three charge bands \(p_c=(10,50,200)\) AUD/MWh;
- three scenarios \(\pi=(150,500,20000)\) AUD/MWh, equal weights;
- \(\Delta t=1/12\) h, \(\eta_d=\eta_c=0.95\), wear \(=10\) AUD/MWh;
- \(q_{\max}=5\) MW, capacity \(20\) MWh;
- mean-CVaR with \(\beta=0.5\), \(\alpha=0.2\);
- absolute cap \(q_1+q_2\le 0.05\) MWh below 5000 AUD/MWh.

The decision variables are \(q_d\in\mathbb R_+^3\), \(q_c\in\mathbb R_+^3\),
scenario continuation values \(z_s\), VaR \(\zeta\), and tail slacks \(u_s\).
The objective is

\[
\mathbb E[\text{cash}_d+\text{cash}_c+z]
-\beta\left(\zeta+\frac{1}{\alpha S}\sum_s u_s\right),
\]

with the exact hypograph cuts and CVaR epigraph rows. Target generation uses
the same production cash coefficient as the inverse test:

\[
\text{cash}_{d,s}=\Delta t\,M^d_s(\pi_s-c_{\rm wear})q_d,\qquad
\text{cash}_{c,s}=-\Delta t\,M^c_s(\pi_s+c_{\rm wear})q_c.
\]

## 2. Cap-optimal target

At \(E=4\) and \(E=8\) MWh, the cap-constrained LP with \(V_0=0\) returns

\[
q_d^\star=(0.57,0,4.43),\qquad q_c^\star=(0,0,0),
\]

with objective **2789.69 AUD**. The cap binds exactly (0.05 MWh below 5000).
The unshielded LP returns \(q_d=(5,0,0)\), \(q_c=0\), objective **2893.06 AUD**.
The cap changes the bid and costs 103.37 AUD in the single-period objective.

CVaR is active: the target's worst scenario is the low-price scenario, with
loss \(-6.65\) and CVaR penalty \(3.325\). The target does not charge because
the total discharge power limit binds; charging would not increase the total
MW offered.

## 3. Inverse test

The target must be optimal for a common concave \(V\) in the **unshielded**
full model. The CVaR dual set for \(\alpha=0.2\), \(S=3\) is the simplex
(\(1/(\alpha S)=1.667>1\)), so its extreme points are the one-hot scenario
weights. For each state we enumerate the CVaR dual weight, solve a linear
max-slack problem in \(V\), and take the minimum over dual weights.

The candidate set contains every \(0/q_{\max}\) discharge/charge pattern that
is energy-feasible at both states, plus the target: 17 actions.

### 3.1 Results

| Test | Minimum uniform violation |
|---|---:|
| Full 17-candidate set, \(\beta=0.5\) | **1875.91 AUD** |
| Minimal zero + mid pair, \(\beta=0.5\) | **800.00 AUD** |
| Minimal pair at a single state | **800.00 AUD** |
| Full set, mean objective \(\beta=0\) | **1614.08 AUD** |
| Minimal pair, mean objective \(\beta=0\) | **1039.87 AUD** |
| V37 top + mid pair, \(\beta=0.5\) | **0.00 AUD** |

A positive minimum is a nonrepresentability certificate: no common concave
value and no CVaR dual can make the cap target optimal. The full-set value is
larger than the minimal pair because the full set contains additional
alternatives that the target also fails to dominate.

The V37 top+mid pair is **representable** in the full model. The new essential
alternative is the **zero bid** \(q=0\): the cap target must be better than
doing nothing at both states, while the mid-only bid \(q_d=(0,5,0)\) earns more
immediate cash and leaves different post-energy levels. The two constraints
conflict across the cap target's post-energy profile.

## 4. What this establishes

- The absolute-cap gap survives **charging, degradation, and active CVaR** in a
  reduced full model with production units and cash coefficients.
- The gap is **not** a CVaR artifact: it remains positive with \(\beta=0\)
  (1614.08 full, 1039.87 minimal).
- The gap is **not** removed by allowing charging: the full candidate set
  includes all 0/qmax charge patterns and remains infeasible.
- The V37 top+mid mechanism alone is representable with CVaR/charging; the
  zero bid is the new full-model ingredient.
- Infeasibility over a finite candidate subset is a genuine gap: a larger
  candidate set cannot restore representability. Feasibility over the subset
  would only have been a diagnostic.

## 5. Limits

- The model is a 3-band/3-scenario reduction, not the 20-band production LP.
- The target and conflicting alternatives do not charge; charging is present
  and included in the candidate set, but the certificate does not rely on a
  charge-active alternative.
- The max-slack is a uniform violation metric, not the exact CVaR regret. It is
  a valid impossibility margin, not an economic revenue loss.
- A full 20-band + CVaR + charging separation oracle remains open. The natural
  next step is a column-generation inverse test: solve the full unshielded LP
  for a candidate \(V\), add the violating bid, and re-solve the master.

## 6. Files

- `scripts/v38_full_model_certificate.py` — full LP, target generation, exact
  CVaR dual enumeration, max-slack inverse test.
- `reports/v38/v38_full_model_certificate.json` — all targets, candidates,
  slacks, and ablations.
- `tests/test_v38.py` — regression tests.
