# Project narrative

## Central message

**Better predictions do not necessarily produce better energy-market decisions.**
Evaluate closed-loop solar–battery control with matched baselines, uncertainty
and explicit reserve obligations. The [V3 synthesis](../reports/v3_results.md)
is the current entry point; older studies provide supporting evidence.

## Problem

A hypothetical solar-plus-battery plant must decide how much energy to buy/sell
and how much flexibility to reserve, before future Australian NEM prices and solar
production are known. Storage constraints make forecast errors economically
unequal: an error before a price spike can matter much more than an ordinary
error, and reserve delivery can consume energy needed later.

## Method

Use causal learned forecasts inside constrained receding-horizon control. Compare
point ridge forecasts, calibrated joint scenarios with CVaR, and actual
MILP-oracle SPO+ weight training. Separate the training objective from validation
selection. Keep quantile rules and value-selected ridge as serious baselines.
Every experiment has an explicit market contract, data hashes and an independently
coded accounting/physics audit.

## Strong baseline and established result

On V2's 28 March/June calendar days, value-selected ridge earned AUD 132,228.25,
point MPC AUD 123,592.65, and the value-selected SPO+ checkpoint AUD 107,704.33.
This is evidence of a negative result for that configured SPO+ pipeline, not proof
that decision-focused learning is generally inferior. Earlier calibration-selected
scenario MPC also lost badly on an externally documented December stress week.
Those counterexamples are preserved, not replaced by newer experiments.

The [latest conditional FCAS experiment](../reports/fcas/README.md) extends the
comparison with joint energy/R6 learning and explicit delivery. Its 14-day October
calendar test is separate from seven November regression days. The selected joint
SPO+ checkpoint is its unchanged initialization; trained candidates did not improve
validation. Full values and their activation assumptions belong in the linked
report, not in an unqualified profitability claim.

## Latest matched inference and optimization checks

V3 reproduces the latest FCAS milestone from scratch in an isolated environment,
with identical physical/financial trajectories. On the known October synthetic
stress replay, scenario MPC's reserve-enabled value is AUD 161.91 below its own
energy-only value, while point MPC gains AUD 387.91. Scenario MPC's higher total
value is therefore not evidence that FCAS caused the cross-controller advantage.

Three training seeds and checkpoints through twelve epochs still select the ridge
initialization by median validation value. This is a finite optimization diagnostic,
not a universal claim about DFL. Confirmatory December/March dates are locked but
not yet evaluated. See the V3 synthesis for full evidence and limitations.

## Mechanisms to test

Two executable examples clarify the scope. Positive capacity income need not
cover the marked energy cost of activation. Exact price forecasts and zero
fixed-solar-context price SPO+ loss also do not imply optimal control under an
incorrect solar feasible set. These are accounting/model-context demonstrations;
they do not identify the cause of every loss in the historical studies.

A further plausible mechanism is conservatism from one shared open-loop action
sequence across scenarios. That hypothesis still requires a controlled,
nonanticipative recourse comparison using the same forecasts and risk objective.

## Limits and paper direction

The latest reserve model is conditional on accepted/enabled capacity and idealized
response; synthetic stress requests do not establish historical FCAS delivery,
market clearing or registration compliance. The current price forecaster is small,
training is short, and the new study has one seed and limited dates. No direct RL
policy, annual commercial profit or emissions reduction is established.

A credible paper would combine these transparent failures with broader locked
chronological evaluation, stronger baselines and mechanistic ablations. See the
[research agenda](paper/research_agenda.md) for hypotheses and the remaining
confirmation work. The working contribution is reproducible evidence about where
prediction and decision quality diverge, with market assumptions visible.
