# Experiment index

The repository contains research families developed across the course. The
final course conclusion is **V49.3.2**. Earlier families are retained as
provenance and motivation; their metrics are not automatically evidence for the
final V49 claims.

| Family | Question | Strongest baseline | Outcome | Status |
|---|---|---|---|---|
| V18 | Numerical correctness and causal isolation | Fixed initialization | Training improves over identical initialization on 5/5 seeds, but V17 advantage does not generalize to a fresh calm window | Diagnostic |
| V21 | Does learning add value beyond reserve and optimization? | Hand value + LP; fixed threshold | Learned critic adds +3,695 AUD stress over default hand value at R=6; not robust to tuning the hand value | Negative/regime-dependent |
| V22 | Can a price-contingent inventory ladder move the frontier? | Tuned hand value at R=6 | Exploratory frontier shift; not a held-out tuned winner | Exploratory |
| V23 | Is there causal per-state reserve opportunity? | Best fixed reserve | Residual switching opportunity is small; causal RF does not capture it | Negative |
| V24 | Continuous reserve curve and independent events | Scalar R=8 | Curve dominates scalar on selected stress/calm windows; RL refinement is worse than hand value | Exploratory |
| V25 / V25.3 | Strict chronological evaluation and severe validation | Tuned scalar | Hand continuous ladder +1,567 AUD/event on frozen test; critics still select mild ladder; DC-PCIS inert | Mixed |
| V26 | Does protection cap the value of learning? | Tuned scalar | Value spread collapses as reserve rises; hand shield wins, learned critics select mild | Negative for learning |
| V33–V42 | Structural representability and minimal constraints | Concave value class | State-dependent shields create gaps; fixed ladders show no genuine tested gap; minimal capped completion | Theory/diagnostic |
| V45 | Finite-candidate CVaR certificate | 17-candidate set | Finite value `382/21 = 18.190476` AUD | Certified finite |
| V46 | Does a state-dependent reserve rule improve revenue? | Scalar R=16 | `+147.218` AUD/event, 14/14 | Historical |
| V47 | Does a tuned constant explain the gain? | Constant R=15.80 | Captures 90.1% of total gain; residual +14.55 AUD/event, 5/14 | Corrected baseline |
| V48 | Prospective December evaluation | Frozen protocol | No data evaluated; archive URLs 404 | Pending/provenance only |
| V49 | Boundary, counterfactual advantage, representability | V46 and tuned constant | Exact 0.4392 MWh layer; shadow/advantage Spearman −0.098; joint inverse no representable case in tested configurations | Final |
| V49.3.2 | Forward reconstruction and CVaR fixed-point repair | V49.3.1 | Single-state full certificates forward-verify; 13/18 + 49/63 converged; 5 + 14 unresolved; no universal theorem | Final audit |

## Where to read

- V21 attribution: `reports/v21_attribution/README.md`
- V22 shield: `reports/v22_pcis/README.md`
- V25/V25.3: `reports/v25_chronological/README.md`, `reports/v25_3/README.md`
- V33–V42 representability: `reports/v33/README.md` through `reports/v42/README.md`
- V46/V47 economics: `reports/v46/README.md`, `reports/v47/README.md`
- V48 provenance: `reports/v48/README.md`
- V49 final: `reports/v49/README.md`, `reports/v49/v49_3_2_audit.md`

## Important corrections

- V38 CVaR certificate direction and numerical witness were corrected; old
  315.09 and 800/1875.91 claims are withdrawn.
- V49.2 model-class reversal is withdrawn.
- V49.3.1 “63/63 nonrepresentable” is retracted as a universal statement; the
  supported statement is fixed-weight with disclosed unresolved runs.
- The 14-event panel is reused; no FWER claim.
