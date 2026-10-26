# SPO+ checkpoint conditioning diagnostic

This is a **descriptive training-only probe**, not a new training run or a repair.
It uses eight evenly spaced original training origins, fixed 2/10/18 MWh states,
three saved checkpoints and seeds 42/43/44. All targets end before training row
4032. No validation or test rows are passed to the diagnostic. There are 216
executed oracle contexts / 432 channel records and **zero gradient updates**.
Initialization repeats across seeds for paired logging; those are not independent
initial models. The later checkpoints are exactly the previously saved models.

## What is confirmed

| Checkpoint | Reserve raw outputs at/below zero | Mean reserve gradient L2 before mask | Mean L2 after mask |
|---|---:|---:|---:|
| Initialization | 0.00% | 3.2560 | 3.2560 |
| lr 0.1, epoch 1 | 52.20% | 3.2234 | 2.4396 |
| lr 0.1, epoch 12 | 63.83% | 2.9899 | 2.0693 |

These are averages across the fixed contexts, not population estimates or the
earlier validation-wide clipping measurements. At epoch 12, **15.39% of all lead
coordinates have a nonzero reserve oracle subgradient suppressed by the mask**.
This is smaller than the clipped-output fraction because many oracle gradients
were already zero. Energy-price coordinates do not hit their bounds in this
probe. Channel norms are not normalized task importances; their units and the
control-feature scales differ.

The existing update multiplies the SPO+ cost subgradient by the derivative mask
of `clip(raw, lower, upper)`. A negative raw reserve forecast therefore gets zero
direct SPO+ derivative through that output. The anchor gradient still acts on
weights, and shared features can move the prediction, so “permanently dead” would
be too strong. The hard-clipped linear head also need not preserve convexity in
its weights, even though SPO+ is convex in its predicted cost vector.

The mean surrogate loss on these same selected training contexts decreases
from AUD 2,207.37 at init to AUD 1,999.25 at epoch 12. The existing full-validation
study nevertheless selects init. This is another scoped loss/decision mismatch,
not evidence of convergence, generalization or a cause isolated by intervention.

## Why “just scale the gradients down” is insufficient

At Adam's first step, bias correction gives

    delta(theta) = -learning_rate * g / (abs(g) + epsilon).

Ignoring epsilon, replacing g by a positive scalar multiple leaves the step
unchanged. The saved example scales by 0.01 and changes the step by at most
1.98e-6 with epsilon=1e-8 and rate=.1. This is an algebraic first-step example,
not a claim that time-varying gradient clipping or Adam history never matters.
Reducing the learning rate directly changes step size; output standardization
also changes the physical-unit mapping and requires the correct chain rule.

## Interpretation and next intervention

Confirmed: lower-bound saturation and suppression of some informative reserve
gradients occur at the saved later checkpoints. Not identified: whether saturation
caused the validation loss of value, whether output scaling fixes it, or whether
training-context/closed-loop mismatch dominates. No larger network is justified
by this evidence alone. The [targeted research review](../../docs/research/v4_mechanism_review.md)
specifies the next equal-budget parameterization/scaling ablation.

The original [SPO+ framework](https://arxiv.org/html/1710.08005v5) assumes a known
feasible set for its cost-prediction problem. Our training oracles share solar
context, while closed-loop execution later observes different solar and SOC.
That gap is explicitly outside an instance-level surrogate guarantee. The
[Adam paper](https://arxiv.org/abs/1412.6980) provides the adaptive-moment update.

## Reproduce

```bash
PYTHONPATH=src python scripts/diagnose_spo_conditioning.py
```

Requires the preserved `reports/spo_optimization/seed_*/checkpoints.npz` and the
original cached market input (download instructions in the FCAS study). The
diagnostic hashes its sources/checkpoints, verifies target ranges and leaves the
prior selected checkpoint and all course presentation outcomes unchanged.
