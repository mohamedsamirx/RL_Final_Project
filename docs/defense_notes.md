# Scientific defense notes

Use these as prompts to work through the code and equations, not a script to
memorize. Each answer should be reproducible from the linked artifacts.

**What is the learning contribution if there is no SAC policy?** Ridge learns
conditional forecasts and the ECC model uses matured forecast errors inside MPC.
SPO+ additionally trains price predictions for an optimization surrogate, although
initialization wins the joint validation selector. The [official project brief](https://pierrelucbacon.com/rlbook/interactive/projects.html)
allows a learned model inside MPC. Do not describe this as a successful deep-RL
policy or a reproduction of the supplied DRL architectures.

**What is the state?** The measured plant state is battery energy. The controller
also uses clock and lagged market/solar information to form forecasts. We do not
prove those observed variables form a sufficient Markov state for the real NEM.
Nominal battery dynamics are deterministic given charge/discharge; realized
activation changes the next observed energy state.

**What action is actually modeled?** Charge, discharge, curtailment and conditional
enabled reserve capacity under a shared connection. There is no offer-stack,
NEMDE acceptance or actual bid submission. Market prices are exogenous. A 4 MW
reserve ceiling and ideal delivery are assumptions, not site registration evidence.

**How does reserve change SOC?** The nominal plan retains enough power and energy
for a full five-minute call. Execution removes activation energy divided by
discharge efficiency. That energy enters market export once and incurs wear.
Capacity cash is price × MW × hours, with no efficiency or activation multiplier.
The five-minute guard is conservative modeling, not a claimed R6 sustain rule.

**Why can allowing reserve lower value?** The optimal forecast-model objective
cannot decrease when reserve is optional and zero remains feasible. Realized
closed-loop value uses different prices, solar and activation. Changes in energy
scheduling, inventory and curtailment can outweigh capacity cash. Compare a
controller with its own disabled-reserve run; comparing two different controllers
does not identify the reserve contribution.

**Why not choose the controller with lower MSE?** The decision is constrained and
depends on which prices matter for actions, not average error alone. In December,
D lowers energy-price MSE versus A but earns less under the same point planner
and solar forecaster. In March, B improves both scores and value. These finite
examples reject an automatic ranking rule, not the usefulness of good forecasts.

**What does scenario MPC actually do here?** It chooses one shared future schedule,
with connection constraints covering scenario solar extrema. There is no
scenario-dependent future control recourse. It executes the first step, observes
the outcome and replans. At zero risk, the exact decision-relevant information
reduces to mean prices, price–solar cross-moments and solar extrema. See the
[derivation](paper/method_decomposition.md) and independent solver comparisons.

**What did the new ablation isolate?** All cells receive the same issued ECC bank.
The cross-moment cell changes one objective coefficient; the envelope cell changes
solar connection constraints; their joint cell matches the original zero-risk
problem. The preserved B adds CVaR. Interactions are reported, and the period-level
contrasts are exploratory because these dates were already evaluated.

**Why does deterministic CVaR not require another run?** For one deterministic
return R, CVaR(-R)=-R. Thus maximizing R-lambda CVaR(-R) is maximizing
(1+lambda)R. The optimizer set is identical. A different numerical tie does not
constitute an independent algorithmic result; we reuse the canonical mean policy.

**What risk is optimized?** Six-hour scenario incremental return relative to
passive solar, with a terminal inventory mark. Observed daily incremental CVaR is
a separate evaluation statistic. Neither is automatically a static episode-risk
objective or a nested conditional risk policy. CVaR does not by itself establish
physical safety, recursive feasibility or an actual contingency probability.

**What does SPO+ optimize?** Its teacher solves using realized price costs in a
fixed forecast-solar context; its adversary solves using reflected costs
2*prediction−truth. A cost-feature difference gives a subgradient, passed through
the output-clipping mask and a linear predictor. The training oracle is not the
full repeated-execution objective under realized solar, SOC and activation.

**Why did SPO+ fail?** We can explain what is observed, not identify a single
cause. Across the tested seeds/rates/budgets, init gives the best validation value.
The new training-only probe confirms many later reserve outputs are below zero
and some nonzero direct gradients are masked. Clipping, optimization scale and
surrogate/closed-loop mismatch are plausible mechanisms. Only an intervention
with controlled budgets can determine whether a particular repair helps.

**What makes the results trustworthy?** Exact archive and source hashes; causally
matured residuals; physical energy/headroom checks; independent cash and inventory
reconstruction; original primal/dual records; explicit aliases; and a clean prior
reproduction. These checks establish the stated numerical experiments, not real
market acceptance, externally replicated scientific conclusions or operational
hardware reliability.

**What would change the paper claim?** Independent regions/seasons locked before
evaluation, stronger recourse with a justified revelation schedule, an actual
training intervention that retains negative outcomes, and realistic activation
and clearing. A profitable short window or improved surrogate loss is insufficient.
Do not treat five-minute observations as independent experimental replications.
