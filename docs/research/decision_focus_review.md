# V2 research: learning prices for decisions

Accompanies `docs/decision_focus_protocol.md`. The review's immediate recommendation is a focused
comparison before adding a larger RL architecture. The existing market, physics
and audit limitations remain applicable; the note's judgments are not independent
experimental verification.

## Primary method

[Elmachtoub and Grigas, Smart Predict, then Optimize, arXiv v5 (2020)](https://arxiv.org/html/1710.08005v5).
Read the framework, SPO+ definition, subgradient proposition and computational
approach. The method trains predictions using downstream optimization costs and
can use mixed-integer linear-objective oracles. It provides a computational
alternative to differentiating through the MILP itself. We adapt its price-space
subgradient to our battery model. We do not transfer the paper's empirical gains
or consistency conclusions to electricity spikes: our bounded predictor, asymmetric
prices and horizonwise training do not establish the required conditions.

The cost-surrogate learning and the closed-loop validation selection are separate.
The former changes model weights through optimization-derived gradients. The
latter chooses a checkpoint using historical validation value. Both must be named
so that a successful selector is not mistaken for successful end-to-end training.

## Derivation for this implementation

For one context, fix initial energy, the frozen solar forecast s, battery parameters
and terminal value v. With controls (c,d,f,E,z), the minimization cost is

    C(p,w) = dt * sum[(p+wear)*c + (wear-p)*d + p*s*f] - v*E_final.

The omitted exogenous solar and initial-inventory constants cancel in regret.
The true-price teacher and reflected-cost oracle use the SAME feasible set:

    w_true = argmin_w C(p_true,w)
    w_adv  = argmin_w C(2*p_pred-p_true,w).

The implemented surrogate is

    L = -C(2*p_pred-p_true,w_adv)
        + 2*C(p_pred,w_true) - C(p_true,w_true).

Its price subgradient is

    dL/dp = 2*dt * [(c_true-d_true+s*f_true)
                   -(c_adv-d_adv+s*f_adv)].

Known wear and terminal coefficients remain unchanged in the reflected oracle.
Finite differences verify this gradient away from optimizer kinks. The reflected
costs can exceed market limits; they are mathematical training coefficients, not
online price forecasts, and clipping them would alter the SPO+ oracle.

Online predictions are clipped to market support. The gradient passes through
that clipping where differentiable, so the model-parameter problem is no longer
a globally convex optimization problem. Adam, finite epochs, gradient clipping and
an anchor toward the ridge initialization provide a practical small adaptation,
not a global-optimum guarantee.

The teacher has price hindsight only inside complete TRAINING horizons and uses
the frozen solar-forecast feasible set. It is not the full actual-solar hindsight
benchmark, and this horizonwise surrogate is not an exact gradient of the final
closed-loop trajectory value. Hypothetical energy contexts cover 2/10/18 MWh.
The deployed forecaster does not receive realized future prices or solar.

## Market support

[AEMC schedule, 2025–26 financial year](https://www.aemc.gov.au/sites/default/files/2025-02/Schedule%20of%20reliability%20settings%20-%202025-26%20financial%20year.pdf)
specifies the AUD 20,300/MWh market cap. The [Australian Government's 2025 market
settings review](https://www.energy.gov.au/sites/default/files/2025-12/national-electricity-market-wholesale-market-settings-review-final-report.pdf)
identifies the -AUD 1,000/MWh floor and AUD 20,300/MWh cap. Official search excerpts
and published settings were checked; direct retrieval of the large AER annual
report and the AEMC news page was unreliable, so no full-read claim is made for
those inaccessible pages.

All new evaluation dates fall in that financial year. All A/B/C online price
forecasts use these same global limits. This does not reconstruct tighter
administered-price periods, publication revisions, enablement or actual bid clearing.
Historical settlement prices are never replaced with model predictions or clipped
for accounting. The common bounded comparison prevents improvements from being
credited to DFL when they merely reflect fixing price support.

## What counts as evidence

A: ridge trained for prediction loss and point MPC.
B: calibration family selected by validation probabilistic score and scenario MPC.
C: actual SPO+-trained prices, checkpoint selected by validation decision value,
   then the same point MPC as A.

Two ablations retain identical SPO+ candidates but select by forecast MSE, and
select a ridge alpha by validation value without changing the training objective.
If C selects its zero-epoch initialization, report that the gradient-trained
candidates did not improve validation, rather than claiming a DFL gain.

All results, including negative stress behavior, stay alongside V1 under its Git
tag. Direct SAC and validated FCAS participation are distinct later milestones.
