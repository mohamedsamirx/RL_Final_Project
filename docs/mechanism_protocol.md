# V4 mechanism protocol

## Material Passport

Mode: experiment execution and descriptive validation. Inputs: v4 review,
`configs/mechanism.json`, preserved confirmatory data/models/results. Raw data
remain local. This is a new exploratory analysis of already observed periods,
not a new confirmatory holdout, public preregistration or independent replication.

## Research question

Within the existing common-open-loop solar–battery planner, what changes realized
value: replacing the point forecast by ensemble means, adding the price–solar
cross-moment, imposing the ensemble solar envelope, or adding CVaR?

Freeze the existing course artifacts. Use December's seven days and March's
fourteen days without selecting more favorable dates. No fitting of selectors,
new hyperparameter search, direct RL algorithm or commercial features.

## Algebra before experiments

For each lead, let p, q and z denote ensemble energy price, reserve price and
solar. A common action uses charge c, discharge d, curtailment fraction f, reserve
r and terminal energy e_H. At zero activation, its decision-dependent expected
return is

    sum_h dt [mean(p)(d-c) - mean(p*z) f + mean(q) r - wear(c+d)]
    + terminal_mark * e_H.

The omitted solar/passive baseline and initial-inventory terms do not depend on
the decision. Connection constraints use only min(z) and max(z), because the
remaining solar coefficient 1-f is nonnegative. SOC and modes are scenario
independent. Therefore this risk-neutral MILP uses only means, within-lead
price–solar cross-moments and solar extrema. It has no scenario-dependent future
recourse. Higher temporal dependence cannot affect this zero-risk one-plan
problem once those quantities are fixed. This is a model-specific algebraic
observation, not a new general theorem about stochastic control.

CVaR acts on complete scenario horizon returns and can depend on joint temporal
structure that disappears at zero risk. For a single deterministic path,
CVaR(-R)=-R, so maximizing R-lambda*CVaR(-R) equals maximizing (1+lambda)R.
Reuse the mean-only policy for this equivalent cell; different numerical ties
are not independent algorithm gains. Receding-horizon feedback does not create
scenario-dependent recourse inside any individual solve.

## Controlled cells

The exact same causal ECC paths are cached once per block. Fully matured residual
access is checked against the preserved B trace. Each cell uses identical local
ridge initialization, raw inputs, horizon, terminal mark and physical execution.

| Cell | Curtailment coefficient | Planned solar connection envelope | Risk |
|---|---|---|---|
| M | mean(p) mean(z) | mean(z), mean(z) | 0 |
| C | mean(p*z) | mean(z), mean(z) | 0 |
| E | mean(p) mean(z) | min(z), max(z) | 0 |
| S | mean(p*z) | min(z), max(z) | 0 |
| B, preserved | full original scenario returns | min(z), max(z) | 0.25 |

M is the collapsed mean-path optimizer, up to a decision-independent constant.
C-M isolates the coefficient intervention at a mean envelope; E-M isolates the
constraint intervention without the cross-moment. S-C-E+M is their descriptive
factorial interaction. S is mathematically equivalent to the original full
scenario optimizer with CVaR removed. B-S isolates CVaR for the same issued bank.
M-A changes the three forecasts to the ensemble means; it does not isolate the
mean correction of any one signal. None of these contrasts is a causal estimate
of actual market reserve access or a pure benefit of a generic distribution.

Run all four new cells for reserve disabled, enabled/no activation and
 enabled/synthetic stress in both blocks: 24 new runs / 72,576 intervals.
Reuse A and B only as explicitly labeled preserved references. Report all cells,
raw cash, inventory mark, daily values, matched reserve effects and solver bounds.
Use paired within-block differences; do not pool unequal periods as independent
identically distributed samples or treat five-minute rows as independent trials.

## Verification and interpretation gates

Before execution: toy/randomized equivalence tests against the untouched solver,
invalid-input tests, source/data fingerprints and a frozen run specification.
After execution: independently reconstruct every physical and monetary field;
check common bank hashes, maturity, local weights, all original primal/dual
bounds, exact difference arithmetic and persistence of prior source hashes.
For sampled actual origins/SOCs, cross-evaluate the compressed and original
risk-neutral solver objectives; action equality is not required with multiple
optima. Source, configuration or data drift blocks resume rather than overwriting.

Some execution-time curtailment can protect the connection under realized solar;
that recourse already exists in all original controllers and stays identical.
No conclusion is made about recursive feasibility without this feedback, learned
activation dynamics, measured R6 compliance, optimal annual profit or emissions.
The study may explain where the observed ranking comes from; it cannot turn
these previously observed windows into an independent paper confirmation set.

## SPO+ priority

Retain every negative SPO+ result. A future training-only ablation should compare
price-channel standardization with the correct chain rule, lower learning rates,
and bounded-output versus hard-clipped heads under equal budgets and seeds.
Global gradient clipping alone is not a remedy demonstrated by current data:
Adam approximately cancels constant per-coordinate gradient scaling in its first
step. Log pre/post-clipping gradients, masks, updates and raw output drift before
claiming a conditioning explanation. No such new training outcome is claimed in
this mechanism milestone.
