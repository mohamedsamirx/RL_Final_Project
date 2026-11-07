# V18 numerical correctness, causal isolation, and fresh evaluation

**Predecessor:** V17 at commit `644faa4`. No V17 checkpoint, benchmark CSV, or
reported number is overwritten.

## What V18 changed

1. **Removed the LP-as-gradient path.** The forward layer now solves one
   regularized QP with Clarabel by default. The SciPy path uses an LP only as a
   warm start. A point is accepted only after full primal, dual, stationarity
   and complementarity KKT certification to $10^{-6}$. If certification
   fails, the layer raises `QPKKTCertificationError` or explicitly records a
   zero-gradient sample; it never silently substitutes an LP solution.
2. **Expanded independent validation from 2 to 38 cases.** The matrix covers
   interior discharge, binding power, binding energy, negative-price charging,
   binding charge capacity, bidirectional flow, slice limits, many scenarios,
   and a degenerate case. Primal solutions agree with independent
   CVXPY/Clarabel solves to $2\times10^{-5}$; implicit gradients agree with
   central finite differences to $2\times10^{-4}$. The draft's earlier
   $10^{-7}$ claim is withdrawn.
3. **Separated activation from gradient coupling.** The legacy 20% active-cut
   fraction is $1/K$ by construction. V18 measures
   $\|\partial q^*/\partial(a,b)\|$ directly.
4. **Matched initialization.** The exact initial critic for each training seed
   is saved and evaluated on the same regimes as the trained checkpoint.
5. **Controlled 2x2x2 factorial.** Decision gradient, co-state cap, and detached
   backbone are toggled independently with a fixed TD target.
6. **Fresh holdout.** A genuinely untouched November 2026 window was acquired
   and frozen before any V18 model result.

## V17 reproduction and corrected-layer retrain

| Run | Max weight delta vs V17 checkpoint | Solver | KKT failures | Elapsed |
|---|---:|---|---:|---:|
| Frozen V17 layer (pre-V18) | 0.0e+00 | SLSQP status 0 (480/480) | 0 | 10.0s |
| Corrected V18 layer | 0.0014 | Clarabel | 0 | 3.6s |

The frozen V17 training path is deterministic and bit-exact reproducible. The
certified layer changes the 30-epoch trajectory only slightly and trains about
three times faster.

## Initialization-matched training deltas (Dec + Jul incremental)

| Method | Mean delta (AUD) | Std | Positive seeds |
|---|---:|---:|---:|
| A: Bellman only | 1,154.34 | 697.74 | 5/5 |
| B: Decision only | 1,843.12 | 612.47 | 5/5 |
| C: Combined | 2,102.02 | 458.97 | 5/5 |

The matched initial critics average
571.65 AUD less
than the old mismatched random critics over six regimes. The old random
baseline was therefore slightly optimistic; using it understates the training
gain.

![Initialization deltas](fig_initialization_deltas.png)

## Gradient diagnostics

| Quantity | Result |
|---|---:|
| Legacy active-cut fraction | 20.0% (1/K) |
| States with any nonzero $\partial q^*/\partial a$ | 12.5% |
| States with any nonzero realized-bid VJP | 0.0% |
| States with nonzero continuation-value $z$ VJP | 100.0% |
| Rank-deficient active sets | 70.8% |
| Mean rank deficiency | 12.1 |

The active-cut fraction is exactly $1/K$ and is not evidence about the bids.
The realized-bid VJP is zero on the sampled states while the continuation-value
VJP is not, so sparse decision gradients arise from bid insensitivity and
market clearing, not from a general absence of crease crossings. At
rank-deficient states the backward returns the minimum-norm generalized VJP;
the forward KKT residuals are certified but the derivative is not unique.

![Gradient diagnostics](fig_gradient_diagnostics.png)

## 2x2x2 factorial

| Cell | Mean combined incremental (AUD) | Std |
|---|---:|---:|
| D1_C1_B0 | 41,337.33 | 593.15 |
| D1_C0_B0 | 40,845.49 | 505.30 |
| D1_C1_B1 | 40,842.16 | 578.14 |
| D0_C0_B1 | 40,754.58 | 682.15 |
| D0_C1_B1 | 40,754.58 | 682.15 |
| D0_C0_B0 | 40,676.23 | 670.24 |
| D0_C1_B0 | 40,676.23 | 670.24 |
| D1_C0_B1 | 40,598.23 | 459.81 |

| Main effect | Mean (AUD) | 95% CI | Positive seeds |
|---|---:|---:|---:|
| Decision gradient | 190.40 | [-400.44, 781.24] | 4/5 |
| Co-state cap (D=1) | 367.89 | [-232.87, 968.64] | 5/5 |
| Detached backbone (D=1) | -371.21 | [-976.40, 233.98] | 0/5 |
| Detached backbone (D=0) | 78.36 | [-0.92, 157.63] | 4/5 |

No single mechanism is statistically distinguishable on the two development
weeks with five seeds. The co-state cap has the most consistent positive point
estimate (5/5 seeds), but its interval includes zero. The detached backbone is
negative under the decision gradient (0/5 seeds), contrary to the V17
three-way attribution. The D=off cap-on and cap-off cells are bit-identical,
confirming that the cap only affects the decision gradient.

![Factorial cells](fig_factorial_cells.png)

![Factorial effects](fig_factorial_effects.png)

![Factorial gradient norms](fig_factorial_grad_norms.png)

The factorial is an internally controlled experiment: its absolute revenue
levels are lower than V17 because the scalar TD target is fixed to the full
target-critic continuation in every cell. The causal effects are the
between-cell differences, not the absolute levels.

## Six-regime robustness

| Method | Six-regime incremental (AUD) | Std | Cycles |
|---|---:|---:|---:|
| V17 C: Combined | 59,167.36 | 595.77 | 24.69 |
| V17 B: Decision only | 58,827.81 | 1,236.27 | 24.06 |
| V17 A: Bellman only | 57,756.26 | 973.64 | 23.79 |
| V18 cap on (D1_C1_B0) | 55,879.93 | 1,393.90 | 22.50 |
| V18 cap off (D1_C0_B0) | 55,151.89 | 1,060.73 | 21.89 |

Paired seed contrasts:

| Contrast | Mean (AUD) | 95% CI | Positive seeds |
|---|---:|---:|---:|
| V17 C - A | 1,411.10 | [-471.48, 3,293.67] | 4/5 |
| V17 C - B | 339.55 | [-1,688.62, 2,367.72] | 3/5 |
| V17 B - A | 1,071.55 | [-583.31, 2,726.40] | 4/5 |
| V18 cap on - cap off | 728.04 | [-777.71, 2,233.78] | 4/5 |

The six regimes are the V14 development set. They are useful for robustness but
are not untouched holdouts. The C$-$A advantage is **not robust** once the four
additional regimes are included: +1,411 AUD (4/5 seeds) with a 95% interval
that spans zero. The December and July weeks carry most of the two-week
advantage. The cap contrast remains positive (+728 AUD, 4/5 seeds) but is also
not statistically significant.


## Untouched November 2026 window

The window and protocol were frozen in `fresh_window_spec.json` before any V18
model was evaluated. November 1 is warm-up/terminal-mark data; November 2-6 is
scored. SHA256: `8e05ed7b15486a19252ce5fe7a4302aaf7c4ed8731fccd13ec150d6f02c6bd7c`.

The fresh window is **calm**, not a spike stress test: mean RRP 92.60 AUD/MWh,
maximum 206.79, minimum -23.50, and 3.0% negative intervals. This matters for
interpretation because the V17 development advantage was concentrated in the
December 2025 extreme-spike week.

| Method | Incremental (AUD) | Std | Cycles |
|---|---:|---:|---:|
| Calibrated SOC Heuristic | 2,629.50 | 0.00 | 1.55 |
| Initial critic (matched) | 2,034.15 | 232.54 | 1.78 |
| V17 Method A: Bellman Regression Only | 2,714.10 | 159.05 | 2.22 |
| V17 Method B: Decision Loss Only | 2,765.65 | 66.36 | 2.26 |
| V17 Method C: Combined Grounded Loss | 2,724.15 | 24.82 | 2.29 |
| V18 factorial D1_C0_B0 | 2,144.64 | 378.73 | 1.83 |
| V18 factorial D1_C1_B0 | 2,295.69 | 386.37 | 1.95 |

Paired seed contrasts:

| Contrast | Mean (AUD) | 95% CI | Positive seeds |
|---|---:|---:|---:|
| V18 cap on - cap off | 151.05 | [-224.84, 526.93] | 4/5 |
| V17 C - A | 10.05 | [-169.17, 189.27] | 2/5 |
| V17 C - B | -41.51 | [-150.50, 67.49] | 2/5 |
| V17 C - initial | 690.00 | [404.20, 975.79] | 5/5 |

All three V17 methods improve over their identical initialization on 5/5 fresh
seeds: A +679.95 AUD, B +731.50 AUD, C +690.00 AUD. The method ranking does not
transfer: C$-$A is +10.05 AUD (2/5) and C$-$B is -41.51 AUD (2/5). The cap
contrast is +151.05 AUD (4/5) with an interval spanning zero. The deterministic
SOC heuristic is competitive (2,629.50 AUD) in this calm window. The honest
conclusion is that **training adds value, but the December/July advantage of
Method C does not replicate on the fresh calm window.** This is exactly the
evaluation-reuse risk the V18 audit raised.

## What is supported

- The forward QP is certified and the LP-as-gradient path is gone.
- The implicit gradient matches an independent solver on a diverse
  nondegenerate matrix.
- All three V17 methods improve over identical initialization on 5/5 seeds on
  the two development weeks and on 5/5 seeds on the fresh window.
- The 20% active-cut figure is an artifact; the crease-crossing explanation is
  not general.
- The training-state KKT system is frequently degenerate; the VJP is a
  minimum-norm generalized derivative.
- The co-state cap is a custom surrogate, not an exact Bellman gradient.

## What is not established

- That the cap improves generalization: its fresh point estimate is +151 AUD
  (4/5 seeds) but the interval includes zero.
- That Method C reliably beats Method B.
- That the minimum-norm VJP is the unique derivative of the degenerate QP.
- That any method generalizes to all unseen market regimes.

## Conclusion

V18 separates three questions that V17 had conflated. **Numerically**, the
forward QP is now certified and the LP-as-gradient path is gone; the implicit
gradient matches an independent solver on a diverse nondegenerate matrix, but
degenerate training states make the VJP a minimum-norm generalized derivative
rather than a unique one. **Causally**, no single mechanism is statistically
significant on two development weeks with five seeds: the cap is the most
consistent positive factor (5/5 at B=1, 4/5 at B=0), while the detached
backbone is negative under the decision gradient. **Empirically**, training
improves over identical initialization on every seed and every tested window,
but the Method C advantage over Method A does not survive the four additional
regimes or the fresh calm window. The defensible claim is therefore narrower
than V17's: the learned critic is useful, the cap is a plausible but unproven
surrogate, and the extreme-spike development advantage is not a general
superiority result.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/download_v18_fresh.py
PYTHONPATH=src:scripts python scripts/v18_diagnose_v17_pipeline.py
PYTHONPATH=src:scripts python scripts/v18_initialization_baselines.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_gradient_diagnostics.py --samples 48
PYTHONPATH=src:scripts python scripts/v18_factorial_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_six_regime.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_fresh_holdout.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v18.py
PYTHONPATH=src:scripts python -m pytest -q
```
