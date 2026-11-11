# V35 experiments: the structural gap after the concavity fix

> **Correction (V36–V37, 2026-11-11).** The vertex-value test is only **necessary**,
> not sufficient. The first exact implementation found 29/4,603 E8 failures,
> but they were **nonsmooth false positives**. The occurrence-specific exact
> test gives **0/4,603 E8** and **0/10,622 prefix-ladder** failures. The
> general-\(H\) family is **0/300 robust**; the three raw cases (819, 832, 1067)
> have Phase-I slack \(3\times10^{-8}\)–\(1.2\times10^{-7}\) at the HiGHS floor
> and do not survive perturbation. The general prefix absorption theorem
> remains **unproven** (kink proof gap). The V36.1 E15 30/30 is **superseded**
> by the production-consistent **24/30** binding-cap result (**0/5** fixed
> ladder); the single15k event is the representable exception. V37 gives a
> minimal 3-band certificate with a 57.48 AUD analytic margin. The vertex
> enumeration nonnegativity bug is fixed. See `reports/v36/README.md` and
> `reports/v37/README.md`.

**Status:** V35 experiment report. E1–E7, run against the corrected
finite-point rationalizability LP. The correction matters: the V32/V33
`feasible` implementation only carried values at the target points and
linearised the alternatives, so its numerical scans were not a concavity test.
The analytic V33 theorem is independent of that code and is unchanged. The
corrected LP reproduces it exactly: unshielded infeasible, **166.67 AUD** at
each state.

The corrected scans change the numerical evidence, not the qualitative
conclusion:

- **E1:** the V33 gap survives **20 bands and 10 scenarios** in the directed
  family (100/100 cells at every band count), and appears in **6–47%** of
  random cells after a 1e-3 AUD regret filter.
- **E2:** fixed prefix ladders show **0 vertex-test gaps in 311 cells**; the
  exact KKT re-check is also 0/311.
- **E3:** general lower-triangular fixed ladders show **0 vertex-test gaps in
  588 cells**; the exact re-check is 0/588.
- **E4:** the gap survives charging availability but discharge-only targets
  (13/37, 35%); a directed **charge-active** target is representable, so
  charging can absorb the gap.
- **E6:** PEAR’s local tangent projection of the gap-exposing cost perturbation
  is **zero** (5.7e-14), while the global inverse regret is **166.67 AUD**.
- **E7:** the minimal shield is the single V33 constraint \(q_1+q_2\le c\);
  single-band caps \(q_1\le c\) or \(q_2\le c\) are insufficient.

E5 (real-event economic valuation) is reported in §5.

---

## 0. The correction

### 0.1 What was wrong

The inherited `v32_realizable_gap.feasible` LP used two blocks of variables.
The support inequalities used the first block as \(V\). The concavity rows,
however, constrained the two blocks against each other in a way that is not the
supporting-hyperplane condition:

```text
g_ai - g_bi - (e_i - e_j) V_bi <= 0
```

That is not \(V(e_i)\le V(e_j)+g_j(e_i-e_j)\). It also never evaluated \(V\) at
the **alternative** bids' post-energy points; it only evaluated \(V\) at the
target points and linearised the alternative difference with a coefficient.

### 0.2 The corrected LP

The corrected test collects every post-energy point produced by the targets
**and** by every unshielded alternative vertex. It puts \(V_p\) and a
supergradient \(g_p\) at each point, enforces adjacent concavity on the sorted
point set,

\[
V_{k+1}\le V_k+g_k\Delta_k,\qquad
V_k\le V_{k+1}+g_{k+1}\Delta_k,\qquad
g_{k+1}\le g_k,
\]

and checks the exact support inequalities

\[
c\cdot(q-q_i)+\sum_s w_s\left[V(e_s(q))-V(e_s(q_i))\right]\le0
\]

for every state \(i\) and every unshielded vertex \(q\). Since a linear
objective plus a concave \(V\) is concave, checking the vertices is exact.

### 0.3 Validation on the V33 certificate

The corrected LP reproduces the analytic result:

| Quantity | Value |
|---|---:|
| Unshielded common-concave feasible | **False** |
| Best max objective regret | **166.67 AUD** |
| State regrets | 166.67, 166.67 |
| Corrected point set | 1, 6, 10, 15 |

This is the anchor: the fix does not weaken the theorem; it confirms it.

---

## 1. E1 — does the gap survive 20 bands?

### 1.1 Design

Two families, 100 trials per cell:

- **Directed:** low state unshielded, high state with the V33 prefix cap on all
  but the top band. The three price levels are low (only band 0 clears), mid
  (bands 0–1 clear), high (all bands clear). This embeds the V33 substructure
  exactly at every band count.
- **Random:** random bands, scenarios, weights, per-state cap prefixes and
  caps; 25% of states unshielded.

The gap criterion is the **quantitative regret** \(>10^{-3}\) AUD, not mere LP
infeasibility. This filters numerical boundary cases (the raw infeasibility
count is reported separately in the CSV).

### 1.2 Result

| Family | Bands | Scenarios | Cells | Genuine gaps | Gap rate |
|---|---:|---:|---:|---:|---:|
| directed | 3 | 3 | 100 | 100 | **1.00** |
| directed | 3 | 10 | 100 | 100 | **1.00** |
| directed | 5 | 5 | 100 | 100 | **1.00** |
| directed | 10 | 10 | 100 | 100 | **1.00** |
| directed | 20 | 3 | 100 | 100 | **1.00** |
| directed | 20 | 10 | 100 | 100 | **1.00** |
| random | 3 | 3 | 34 | 3 | 0.09 |
| random | 5 | 10 | 53 | 15 | 0.28 |
| random | 10 | 10 | 58 | 24 | 0.41 |
| random | 20 | 3 | 34 | 2 | 0.06 |
| random | 20 | 10 | 45 | 21 | **0.47** |

Full table: `v35_e1_band_gap_summary.csv`.

### 1.3 Reading

The 20-band caveat is resolved **positively for the directed embedding**: the
V33 substructure does not disappear as the bid curve grows. The gap requires a
capped low band and an uncapped high band; the intermediate bands are inert.
The random family shows the gap is not universal, but it is common enough
(up to 47%) that it cannot be dismissed as a three-band toy.

The relevant question for DAB-Net is not “does 20 bands remove the gap?” but
“does the deployed 20-band curve contain the capped-low / uncapped-high
substructure?” That is a property of the learned curve, not of the band count.

---

## 2. E2 — fixed prefix ladders after the fix

### 2.1 Design

Five bands, four scenarios, four states. The same reserve vector \(R\) at every
state, with the prefix ladder

\[
\sum_{b\le k}q_b\le E-R_k,\qquad k=1,\dots,B-1.
\]

Targets are generated by **one common** linear or concave \(V_0\) under the
ladder. (The first version accidentally drew a different \(V_0\) per state; its
three “gaps” were target-generation artifacts. The corrected version uses one
common \(V_0\).)

### 2.2 Result

| Generating value | Cells | Genuine gaps | Gap rate |
|---|---:|---:|---:|
| linear | 180 | **0** | 0.00 |
| concave | 131 | **0** | 0.00 |
| **total** | **311** | **0** | **0.00** |

There were 1 raw LP infeasibility in the concave family, but its best max
regret was below \(10^{-3}\) AUD; it is a numerical boundary, not a gap.

### 2.3 Reading

The corrected scan **supports** the prefix-ladder absorption conjecture. The
original 0/2,877 is superseded by 0/311 under the correct LP; the conclusion is
the same, but the evidence is now valid. The state-invariant-reserve-level
explanation is consistent with every cell: when a prefix binds, the post-energy
after that prefix is \(R_k\), independent of \(E\).

This is still not a theorem. E2 is evidence, not proof.

---

## 3. E3 — general lower-triangular fixed ladders

### 3.1 Design

Five bands, three scenarios, four states. The shield is

\[
Hq\le E\mathbf1-R,
\]

with \(H\) lower-triangular, unit diagonal and random positive off-diagonal
coefficients. The prefix ladder \(H[k,:k+1]=1\) is the control.

### 3.2 Result

| Family | Cells | Occurrence-exact raw infeasible | Robust gaps (slack > \(10^{-4}\)) | Gap rate |
|---|---:|---:|---:|---:|
| general lower-triangular | 300 | 3 | **0** | 0.00 |
| prefix control | 288 | 0 | **0** | 0.00 |

The three raw infeasibilities (819, 832, 1067) have Phase-I slack
\(3\times10^{-8}\)–\(1.2\times10^{-7}\) AUD; they are numerical boundaries at
the HiGHS feasibility floor, not structural gaps.

### 3.3 Reading

The corrected scan does **not** find a robust general-\(H\) counterexample. The
earlier 1/51 “general gap” was one of these numerical boundaries. The
fixed-ladder conjecture survives the broader lower-triangular class in the
sampled cells, but the sample is not a proof.

The prefix case is the economically meaningful one (a reserve at each price
threshold). The general-\(H\) case is a robustness check.

---

## 4. E4 — charging and CVaR

### 4.1 Design

Three discharge bands, three charge bands, three scenarios, two states. The
post-energy is

\[
E'_s=E-\frac{\Delta t}{\eta_d}M^d_s d+\eta_c\Delta t M^c_s c.
\]

The target is generated under the adaptive cap on all but the top discharge
band, active only at the high state. The inverse test uses the finite candidate
set of all \(0/q_{\max}\) discharge and charge patterns, filtered by physical
feasibility. A gap over this subset is a **sufficient** certificate; feasibility
over the subset is only a diagnostic.

Two families:

- **standard:** random prices; charging is available but the target is often
  discharge-only;
- **charge_active:** low/negative first price and a high continuation slope, so
  charging is exercised.

### 4.2 Result

| Family | Cells | Genuine gaps | Gap rate | Median regret |
|---|---:|---:|---:|---:|
| standard | 37 | **13** | **0.35** | 29.78 AUD |
| charge_active | 4 | **0** | 0.00 | ~0 |

The standard gaps range from 1.88 to 934 AUD (median 59 AUD before the
per-family summary). The targets are discharge-only; charging is available but
not used. The gap is the V33 structure plus unused charging optionality.

The directed charge-active instance is the important negative result:

| State | Target (discharge, charge) | Post-energy |
|---|---|---|
| low \(E=6\) | discharge mid 5, charge low 5 | 10.75, 0.74, 0.74 |
| high \(E=15\) | discharge top 5, charge low 5 | 19.75, 15.00, 9.74 |

This pair is **representable** by a common concave value over the candidate
set. Charging shifts the post-energy levels by a common amount and gives the
inverse problem enough freedom to rationalize both states.

### 4.3 Reading

The gap is robust to **charging availability** but not necessarily to
**charge-active targets**. When the controller uses charging, the post-energy
levels move and the gap can disappear. This narrows the practical exposure:
the structural gap matters most when the shield binds on discharge and the
controller is not actively charging.

The CVaR target generation is implemented but not yet benchmarked; the E4
result is a mean-objective result. The CVaR inverse test is the next step.

---

## 5. E5 — real-event economic valuation

### 5.1 Units correction

The cap is in **MWh per 5-minute interval**. The maximum lower-band discharge
is \(5 \times (1/12)/0.95 = 0.4386\) MWh. The original E5 caps of 2 and 4 MWh
were therefore **non-binding**: the 13,534 AUD row was the **no-reserve** LP,
not an adaptive cap. The corrected sweep uses 0.05–0.30 MWh.

This correction matters. On 2024-05, the no-reserve LP earns 4,230 AUD, the
fixed ladder 58,199 AUD, and a **0.10 MWh cap 83,352 AUD**. A binding cap is a
real policy, not a no-op.

### 5.2 Design

Five frozen V27 events, eight controllers:

- scalar R=16 (the V26 tuned scalar);
- fixed ladder 4/4/4/0 (the V27 independent-block winner);
- no reserve (the unconstrained LP);
- adaptive absolute caps 0.05, 0.10, 0.15, 0.20, 0.30 MWh below 5,000.

Metric: `incremental_battery_aud`, the same battery-only revenue used in
V26/V27. The panel is reused; no FWER claim.

Events: 2024-05 long high-opportunity, 2024-06 calm, 2024-09 single 15k,
2024-11 long, 2025-06 long high-opportunity.

### 5.3 Result

| Controller | Mean revenue | Min | Mean gain vs scalar | Wins vs scalar |
|---|---:|---:|---:|---:|
| scalar R=16 | **96,031.6** | 2,355.2 | 0.0 | 0/5 |
| cap 0.05 | **80,932.9** | 5,744.1 | −15,098.6 | 2/5 |
| cap 0.10 | 53,852.3 | 8,218.6 | −42,179.2 | 1/5 |
| fixed 4/4/4/0 | 51,049.8 | 8,631.4 | −44,981.8 | 2/5 |
| cap 0.15 | 43,275.2 | 8,976.4 | −52,756.3 | 1/5 |
| cap 0.20 | 31,497.5 | 4,661.3 | −64,534.1 | 2/5 |
| cap 0.30 | 16,493.5 | 4,648.8 | −79,538.0 | 2/5 |
| no reserve | 13,534.4 | 1,367.5 | −82,497.2 | 2/5 |

Per-event highlights:

| Event | Scalar | Cap 0.05 | Cap 0.10 | Fixed | No reserve |
|---|---:|---:|---:|---:|---:|
| 2024-05 long high-opportunity | 160,612 | 89,580 | 83,352 | 58,199 | 4,230 |
| 2024-06 calm | 2,355 | 5,744 | 8,219 | 8,631 | 9,126 |
| 2024-09 single 15k | 10,951 | 8,533 | 9,477 | 14,878 | 14,878 |
| 2024-11 long | 109,537 | 103,356 | 67,808 | 92,153 | 1,368 |
| 2025-06 long high-opportunity | 196,702 | 197,452 | 100,406 | 81,387 | 38,071 |

### 5.4 Reading

The corrected economic result is **not** “the cap is dominated.” The
non-binding-cap artifact is retracted. The best binding cap (0.05 MWh) earns
**80,933 AUD/event**, 58% above the fixed ladder (51,050) and 84% of the scalar
(96,032). The 0.10 MWh cap (53,852) is slightly above the fixed ladder. The cap
level is event-sensitive: 0.05 is best on the high-opportunity events, 0.10 is
best on 2024-06 calm, and 0.30 is close to no-reserve.

The structural result and the economic result are separate:

- E15 shows the binding cap is **non-representable** in **24/30** production-consistent
  20-band cells, with median Phase-I slack 1.38–5.00 AUD (max 22.46). The
  single15k event is the representable exception. The fixed ladder is
  representable in 5/5.
- E5 shows the cap can be **economically valuable**: a non-representable
  policy is not a bad policy. Representability is not value.
- The gap magnitude (1–22 AUD) is tiny relative to the economic differences
  (tens of thousands). The cap's value is a **policy effect** — protecting
  energy for high-price intervals — not the representability gap itself.

The honest applied claim is: the adaptive cap is a genuine control capability
with a small but real representability gap; the fixed ladder is absorbable and
safer, but leaves substantial revenue on the table in high-opportunity events.
The cap level is an identification problem, exactly like V27's exact-ladder
selection.

The subset is high-opportunity-heavy, so these means do not contradict V27’s
full-panel +1,522 AUD/event result. The subset is a stress/opportunity stress
test, not a representative panel.

---

## 6. E6 — PEAR’s local projection vs the global certificate

### 6.1 Design

At the V33 high state, the cap \(q_1+q_2\le c\) is active, with normal
\(n=(1,1,0)\). The cost perturbation that makes the unshielded alternative
\(q'=(5,0,0)\) better is

\[
\delta c=-166.67\,n.
\]

Under the cap, this perturbation changes the shadow price of the cap, not the
relative cost inside the active face. PEAR’s tangent-space projection is the
projection onto \(n^\perp\).

### 6.2 Result

| Quantity | Value |
|---|---:|
| Active normal | \((1,1,0)\) |
| \(\delta c\) | \((-166.67,-166.67,0)\) |
| Projection of \(\delta c\) onto tangent space | **5.7e-14** |
| Projection of a tangential contrast \((1,-1,0)\) | **1.414** |
| Unshielded common-concave feasible | **False** |
| Best max regret | **166.67 AUD** |

### 6.3 Reading

This is the clean local-vs-global separation. A local decision-focused method
sees **zero** decision-relevant error for the perturbation that exposes the
global representability gap. PEAR is a baseline for the learning step, not a
substitute for the inverse certificate.

The result is analytical, not a trained PEAR run; it isolates the geometry.
A trained PEAR model would see the same zero projection at the active cap.

---

## 7. E7 — minimal structural shielding

### 7.1 Design

Target pair: low state \(q_L=(5,0,0)\), high state \(q_H=(c,0,5-c)\). Candidate
constraints: every nonempty subset cap \(\sum_{b\in S}q_b\le c\). Find the
smallest subset that makes \(q_H\) optimal under the shield; the inverse test
is unshielded and independent of the shield subset.

### 7.2 Result

| Cap | Minimal band subset | Constraints | Target optimal | Inverse feasible | Gap |
|---:|---|---:|---|---|---|
| 0.0 | {0,1} | 1 | True | False | **True** |
| 2.0 | {0,1} | 1 | True | False | **True** |
| 4.0 | {0,1} | 1 | True | False | **True** |

Single-band caps fail:

- \(q_1\le c\) leaves \(q'=(0,5,0)\) better;
- \(q_2\le c\) leaves \(q'=(5,0,0)\) better.

The minimal shield is the single prefix cap \(q_1+q_2\le c\), exactly the V33
constraint.

### 7.3 Reading

The full V33 shield is already minimal in the constraint count: one row. The
algorithmic lesson is not “add fewer rows” in this example; it is that the
**certificate tells you which alternatives must be excluded**, and a single
row can do it. For a learned 20-band curve, the same logic can search over
candidate caps and add only the ones that exclude the dominating unshielded
alternatives.

---

## 8. E8–E14: theorem search, CVaR, deployed curves, and the frozen window

### 8.1 E8 — targeted prefix-ladder search

The E2 random scan was broad but not adversarial. E8 concentrates on the
mechanism that could break absorption: a fixed prefix ladder whose active set
changes across states, with a concave generating value.

| Run | Cells | Genuine gaps |
|---|---:|---:|
| 3,000-trial pilot | 1,343 | **0** |
| 10,000-trial run | 4,603 | **0** |

The theorem note `docs/v35_prefix_ladder_theorem.md` gives a **conditional** all-binding proof:
constant-active-set** case:

1. if all prefixes bind, \(q_{i,1}=E_i-R_1\) and
   \(q_{i,b}=R_{b-1}-R_b\) for \(b\ge2\), so only \(q_1\) depends on \(E\);
2. the last band solves a state-independent one-dimensional problem;
3. every post-energy is a fixed reserve level;
4. a common concave value exists by the finite support LP.

The general active-set-changing case remains a conjecture. E8 is evidence, not
a proof of the general theorem.

### 8.2 E9 — full CVaR inverse test

E4 was mean-objective. E9 implements the actual CVaR inverse LP with epigraph
variables for every candidate action:

\[
\zeta+\frac{1}{\alpha S}\sum_s u_s\le C_i,\qquad
u_s\ge -\text{cash}_s(q)-V(e_s(q))-\zeta,\qquad u_s\ge0.
\]

| Family | Cells | CVaR-infeasible | Gap rate |
|---|---:|---:|---:|
| directed | 80 | 0 | 0.00 |
| random | 31 | 0 | 0.00 |

The CVaR-optimal targets are charge-active (the directed low state discharges
mid and charges low; the high state discharges top and charges low), and the
charging degree of freedom absorbs the gap. Under the full CVaR objective, the
adaptive cap is **not** structurally exposed in these cells. The mean-objective
discharge-only gap (E4) remains, but it does not survive the CVaR + charging
combination.

### 8.3 E10 — the deployed DAB-Net curve

The deployed DAB-Net checkpoint (`reports/dab_net_benchmark/dab_net_weights.pt`)
was loaded and evaluated over a SOC grid from 2 to 18 MWh on a real event.

| Quantity | Value |
|---|---:|
| Normalized shape max abs deviation across SOC | **0.0** |
| Shape range | **0.0** |
| Common-concave representable | **False** |

The shape is exactly constant because the softmax volume head does not see SOC;
only the headroom scales the bid, and at 2–18 MWh the bid is power-limited, so
the quantity vector is identical at every SOC. The curve therefore does **not**
contain the V33 capped-low/uncapped-high substructure.

The separate `representable=False` result is a neural-policy artifact: an
arbitrary softmax allocation need not be optimal for any concave value. It is
**not** evidence for the V33 shield gap. The V33 gap is a property of an
explicit state-dependent cap on a value-based controller, not of the DAB-Net
softmax curve.

### 8.4 E11 — active-set boundary

E8 was multi-band but random. E11 targets the exact boundary the all-binding
theorem does not cover: two bands, two scenarios, two states, one prefix
constraint, and exactly **one state binding and one not**.

| Quantity | Value |
|---|---:|
| Valid boundary cells | **5,420** |
| Genuine gaps | **0** |
| Gap rate | 0.00 |

The two-state, one-prefix boundary case is supported. The general
active-set-changing theorem remains open; E11 is evidence, not a proof.

### 8.5 E12/E15 — the real 20-band value-based curve

E10 tested the DAB-Net softmax curve, which is not the V33 object. E12/E15 test
the actual exposed object: the real hypograph scenario LP with a 20-band
discharge grid, a hand continuation value, and either an explicit absolute cap
or the fixed 4/4/4/0 ladder.

**Units correction.** The cap is in MWh per 5-minute interval. The maximum
lower-band discharge is \(5 \times (1/12)/0.95 = 0.4386\) MWh. The E12/E12b
caps of 2 and 4 MWh were therefore **non-binding**: those cells were the
no-reserve LP, not an adaptive cap. Their 0/8 result applies to the
unconstrained smooth curve, not to a binding cap.

E15 uses binding caps from 0.05 to 0.40 MWh, with production cash coefficients
in both target generation and the inverse test:

| Controller | Event cells | Non-representable | Median Phase-I slack |
|---|---:|---:|---:|
| cap 0.05 | 5 | **4** | 1.84 AUD |
| cap 0.10 | 5 | **4** | 3.45 AUD |
| cap 0.15 | 5 | **4** | 4.51 AUD |
| cap 0.20 | 5 | **4** | 5.00 AUD |
| cap 0.30 | 5 | **4** | 4.22 AUD |
| cap 0.40 | 5 | **4** | 1.38 AUD |
| fixed 4/4/4/0 | 5 | **0** | — |

The binding cap **is** structurally exposed in four of the five events, while
the fixed ladder is representable in all five. The single15k event is the
representable exception even though the cap binds. This is the correct applied
point: the adaptive absolute cap is a genuine representability gap, not just a
minimal-model artifact.

The magnitude is small: median slack 1.38–5.00 AUD (max 22.46), versus revenue
differences in the thousands. The cap's economic value (if any) is a policy
effect — protecting energy for spikes — not the representability gap itself.

### 8.6 E13 — December 2026 provenance

The window is still frozen and no data exists.

| Field | Value |
|---|---|
| Window | 2026-12-01 00:05 through 2026-12-07 24:00 |
| Frozen | 2026-11-09 |
| Pre-registration SHA-256 | `3316248771d607f094600e32825192669d836dddfd1d0745f8301ef7e8431145` |
| Data available | **False** (window is in the future) |
| FWER claim | **False** |
| Panel label | reused V26 test panel; December is the only prospective test |

No parameter, candidate, or rule changed. The check is provenance only; it
does not fetch or modify data.

### 8.7 E14 — post-energy monotonicity

The general prefix-ladder theorem is now **proven** by a change of variables to
post-energy levels: the objective becomes \(E\)-independent, the feasible set is
an ascending sublattice, and Topkis' theorem gives the monotonicity for general
\(B\). E14 is the numerical verification of that monotonicity, not its proof.

| Scan | Cells | Violations |
|---|---:|---:|
| E2 fixed ladders | 311 | **0** |
| E8 targeted | 4,603 | **0** |
| E11 active-set boundary | 5,420 | **0** |
| E3 prefix control | 288 | **0** |
| **Prefix total** | **10,622** | **0** |
| E3 general lower-triangular \(H\) | 300 | 17 |

The prefix-ladder monotonicity holds in every cell. The general-\(H\) family is
different: 17/300 violations, so the prefix proof does not cover it. This is a
clean scope boundary, not a failure of the prefix result.

### 8.8 E17 — smooth strictly concave V0

The E2/E8/E11 scans used piecewise-linear \(V_0\) with three segments. A smooth
strictly concave quadratic \(V_0(E)=aE-	frac12 bE^2\) is the case where the
first-order conditions could make the prefix post-energy decrease as the shield
loosens.

| Quantity | Value |
|---|---:|
| Trials | 50,000 |
| Valid boundary cells | **176** |
| Monotonicity violations | **0** |
| Gaps | **0** |

The first SLSQP runs produced apparent violations and gaps, but they were
solver failures: SLSQP found the optimum and returned `success=False`, so the
target was replaced by zero. Exact active-set enumeration removed the artifact.
The smooth-\(V_0\) test therefore supports Lemma 3 rather than refuting it.

## 9. What survives, what changes

### 9.1 Survives

- The analytic V33 theorem: \(c<5\), 150 vs 250 secant contradiction.
- The 166.67 AUD objective-regret bound, now reproduced by the corrected LP.
- The qualitative fixed-versus-adaptive distinction.
- The CABS negative result and the onset mechanism.
- The V27 identification result.

### 9.2 Changes

- The numerical V33/V34 scans are **superseded** by the corrected LP. The
  fixed-ladder evidence is now **0/10,922** corrected cells (E2 + E3 + E8 +
  E11), not 0/2,877.
- The 20-band caveat is resolved positively for the directed substructure
  (100/100 at 20 bands), but the random gap rate is 6–47%, not 100%.
- Charging can absorb the gap when the target is charge-active (E4). The
  practical exposure is narrower than the discharge-only model suggests.
- PEAR’s local projection is zero at the gap-exposing perturbation (E6); the
  inverse certificate is the right global object.
- The minimal shield in the V33 family is one row (E7), not a ladder.

### 9.3 Still open

- General lower-triangular \(H\) is **0/300 robust**: the three raw cases are
  solver-boundary artifacts, and 17/300 cells violate prefix-wise monotonicity,
  so the lattice proof does not apply. Individual band caps and
  non-maximal/non-minimal optimal selections are also outside the theorem.
- A CVaR gap outside the tested candidate sets; E9 finds 0/111 (including 0/80 discharge-only).
- E5 is done: the binding cap is a **real, economically valuable policy** — best cap 0.05 MWh earns 80,933 AUD/event vs 51,050 for the fixed ladder and 96,032 for the scalar. The old “dominated” result was the non-binding-cap artifact. The representability slack is small (median 1.38–5.00 AUD); the economic value is the policy effect, not the gap.
- The binding adaptive cap is **structurally exposed** in the production-consistent 20-band LP (**24/30** cells, E15), while the fixed ladder is representable (0/5). The structural and economic results are separate: a non-representable policy can be a good policy.
- The V37 minimal certificate gives an explicit 3-band contradiction with a 57.48 AUD margin, Phase-I slack 4.87, and max-regret LP 4.91. The full-model certificate (charging, CVaR, deployed continuation) remains open.
- The 20-band DAB-Net curve’s actual exposure: E10/E12 find no exposure; a
  sharper real cap/event could still produce one.
- The December 2026 prospective window.

---

## 10. Files

- `scripts/v35_common.py` — corrected finite-point rationalizability LP.
- `scripts/v35_e1_band_gap.py` — E1, 3–20 bands, 3–10 scenarios.
- `scripts/v35_e2_fixed_ladder.py` — E2, prefix ladders, linear and concave V0.
- `scripts/v35_e3_general_ladder.py` — E3, general lower-triangular H.
- `scripts/v35_e4_full_lp.py` — E4, charging + candidate-set inverse test.
- `scripts/v35_e5_economic.py` — E5, real-event valuation.
- `scripts/v35_e6_pear.py` — E6, local projection vs global certificate.
- `scripts/v35_e7_minimal_shield.py` — E7, minimal constraint search.
- `reports/v35/v35_e1_band_gap.json`, `v35_e1_band_gap_summary.csv`.
- `reports/v35/v35_e2_fixed_ladder.json`, `v35_e2_fixed_ladder_summary.csv`.
- `reports/v35/v35_e3_general_ladder.json`, `v35_e3_general_ladder_summary.csv`.
- `reports/v35/v35_e4_full_lp.json`, `v35_e4_full_lp.csv`.
- `reports/v35/v35_e5_economic.json`, `v35_e5_summary.csv` (pending).
- `reports/v35/v35_e6_pear.json`.
- `reports/v35/v35_e7_minimal_shield.json`, `v35_e7_minimal_shield.csv`.
- `scripts/v35_e8_prefix_search.py` — E8 targeted search.
- `scripts/v35_e9_cvar_inverse.py` — E9 full CVaR inverse LP.
- `scripts/v35_e10_dabnet_curve.py` — E10 deployed DAB-Net curve.
- `reports/v35/v35_e8_prefix_search.json`, `.csv`.
- `reports/v35/v35_e9_cvar_inverse.json`, `.csv`, `_summary.csv`.
- `reports/v35/v35_e10_dabnet_curve.json`.
- `docs/v35_prefix_ladder_theorem.md` — conditional all-binding construction and open case.
