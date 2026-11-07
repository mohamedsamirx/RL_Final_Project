# V19 literature review and research design

**Status:** V19 design note, 2026-11-07. Predecessor: V18 at commit `7fa9a4d`.
V18 established that the hypograph QP is correctly certified, but also that
(1) the realized-bid VJP is often zero because market clearing is hard and the
bids are pinned, (2) the KKT system is frequently rank-deficient, and (3) the
V17 Method C advantage does not replicate on a fresh calm window.

V19 asks a different question: **can a stress-aware, differentiably smoothed
training objective preserve the value of the learned critic when the market
enters a rare spike regime?**

---

## 1. Differentiable optimization and degenerate QPs

- **Amos & Kolter (2017), OptNet.** Differentiates strictly convex QPs through
  the KKT conditions. The standard active-set adjoint used in V17/V18 comes
  from this line of work.
- **Agrawal et al. (2019), Differentiable Convex Optimization Layers.** Extends
  differentiable optimization to cone programs and documents the practical
  importance of solution uniqueness and problem conditioning.
- **dQP (NeurIPS 2025), Differentiation Through Black-Box QP Solvers.** Shows
  that, given the primal QP solution and the active set, the derivative can be
  computed explicitly from a reduced linear system; this avoids a full
  primal-dual KKT solve and clarifies the role of the active set.
- **Linghu, Liu & Deng (2026), dXPP: A Penalty Approach for Differentiation
  Through Black-Box QP Solvers.** Replaces KKT differentiation with a smoothed penalty problem whose
  backward pass is a primal-dimensional SPD system. The paper explicitly
  argues that this remains well-defined under degeneracy because of smoothing.
  This is the closest numerical remedy to the V18 rank-deficiency finding.
- **Pacaud et al. (2025), sensitivity analysis for degenerate nonlinear
  programs.** Confirms that non-unique dual solutions require additional
  theory; a tighter solver tolerance alone does not restore a unique derivative.

**V19 implication.** The backward should not pretend that a singular KKT
system has a unique solution. Two practical options are: (i) a smoothed
penalty/SPD backward, or (ii) a smoothed clearing objective that gives the
upstream gradient a well-defined local shape. V19 tests the second and keeps
the first as a documented extension.

---

## 2. Decision-focused storage bidding

- **Yi et al. (2025), A Decision-Focused Predict-then-Bid Framework for
  Strategic Energy Storage.** A tri-layer price-prediction / storage /
  market-clearing model. The key lesson for V19 is that the market-clearing
  layer is piecewise constant, so the authors add a perturbation-based
  differentiability mechanism. Exact price-level regression is not the same as
  a useful bidding signal.
- **Smets et al. (2025), SPO+ with neural forecasters and interior-point
  training.** Extends Smart Predict-then-Optimize to nonlinear forecasters and
  shows that task-aware losses improve storage profit over accuracy-based
  losses.
- **Paredes et al. (2025), Decision-Focused Learning for BESS reserve
  markets.** Uses a KKT primal-dual mapping and reports up to 9.5% profit
  improvement over predict-then-optimize.
- **Kang & Kim (2026), Decision-Focused Learning in reserve markets.** Reports
  up to 23.2% cumulative revenue improvement with MLP models over standard
  approaches.
- **Yinjun-Wang & Udell (2026), Battery Bidding under Price Uncertainty in
  Wholesale Electricity Markets.** A mean-CVaR asset-level bid-curve model.
  Two findings matter for V19: withholding can be rational without market
  power because scarce stored energy is valuable, and uncertainty effects
  depend on the state of charge. Risk management produces layered bid curves
  that preserve exposure to rare but valuable spikes.

**V19 implication.** A useful stress policy is not necessarily a better price
forecaster. It is a policy that (a) holds energy when the state of charge is
scarce and a spike is plausible, and (b) keeps some exposure to the spike tail.
The training objective should reward tail participation, not only average
revenue.

---

## 3. Risk-aware and distributionally robust storage

- **Zhu et al. (2025), Decision-Centric Uncertainty Sets for Storage
  Arbitrage.** Learns the uncertainty set through a decision-centric gradient
  and reports 35.1% higher profit than robust optimization and 12.2% higher
  than DRO, with risk coverage.
- **Wessel, Smets & Delarue (2024), Risk-aware DA/RT balancing market
  participation.** Adds CVaR to a two-stage storage optimization and shows
  improved out-of-sample profit over risk-neutral storage.
- **Zahraoui et al. (2026), Stochastic Mean-CVaR Framework for BESS
  Multi-Market Bidding.** Uses KDE-generated joint price scenarios and a
  mean-CVaR objective; emphasizes that BESS profitability is dominated by
  tail events.
- **DRO portfolio management for wind-storage (2019).** A moment-based DRO
  formulation for multi-market wind-storage portfolios; reduces risk at a
  modest profit cost.

**V19 implication.** Mean-CVaR is the right family of objectives, but the
scenario distribution matters. A stress test should include both a real
extreme event and a synthetic tail distribution, not only historical averages.

---

## 4. Extreme-price tails and NEM evidence

- **Paraschiv, Hadzi-Mishev & Keles (2016), Extreme value theory for heavy
  tails in electricity prices.** Fits a generalized Pareto distribution (GPD)
  to AR-GARCH-filtered price changes; separates spikes from the core
  distribution and forecasts extreme quantiles.
- **Kim, Heo & Kim (2026), Battery bidding strategies under extreme price
  events.** Using Belgian Elia data, finds that the top 5% of price events
  account for about 61% of achievable profit. Missed-spike rate and pre-spike
  state of charge matter more than exact price-level regression.
- **NEM 2026 events.** Public reporting documents a 12 October 2026 NSW event
  with prices at AU$23,107/MWh and a two-hour battery revenue of about
  AU$5.63 million; a 21–22 June 2026 South Australian wind-drought event with
  prices at the AU$20,300 cap; and an October 2026 fleet revenue concentration
  where five days produced 38% of monthly BESS revenue. A 10 October 2026
  interval reached the AU$23,200 cap.
- The repository's `data/expanded/october_recent/market.csv` contains the
  exact 10 and 12 October 2026 intervals, including 12 intervals above
  AU$5,000/MWh. This is a real stress window available without downloading new
  data.

**V19 implication.** A stress test should measure spike-window revenue,
pre-spike state of charge, discharge during the spike, and missed-spike
intervals, not only total weekly revenue. The 12 October 2026 event is the
primary real stress test.

---

## 5. Concave value functions and ICNNs

- **Amos, Xu & Kolter (2017), Input Convex Neural Networks.** A network whose
  output is convex in selected inputs by constraining weights and using convex
  nondecreasing activations.
- **Learning Optimal Power Flow Value Functions with ICNNs (2023).** ICNNs are
  a natural value-function approximator when the value must be embedded in a
  larger optimization.
- **ICNN modeling for battery optimization (2024).** Uses ICNNs to approximate
  nonlinear part-load efficiency while keeping the battery optimization
  convex.
- **Reservoir optimization and machine learning (2021).** Notes that Bellman
  values of storage problems are concave in the stock level and can be
  approximated with concave neural networks and conditional cuts.
- **Partially input-convex networks for decision-centric uncertainty sets
  (OpenReview).** Uses PICNNs to represent convex uncertainty sets learned
  through a downstream decision loss, with conformal calibration.

**V19 implication.** The current `ConcaveValueCritic` is already a valid
concave architecture (positive softplus weights and exponential basis). An
ICNN upgrade is a plausible V20 direction, but V19 keeps the critic fixed so
that the stress-training effect is isolated.

---

## 6. Synthetic scenario generation and stress testing

- **Electricity GANs (2024).** GANs generate realistic electricity price
  scenarios for strategy testing and risk-model validation.
- **TSS-CGAN (2024).** Conditional GAN + 1D CNN + BiLSTM generates short-term
  price scenarios conditioned on forecasts and fundamentals.
- **Operation-adversarial cGAN (2021).** Generates net-load scenarios that are
  not only statistically credible but also "stressful" to the downstream
  dispatch decision. This is the closest methodological precedent for
  decision-aware stress generation.
- **Cramer et al., validation methods for energy time-series scenarios.**
  Warns that no single metric validates synthetic scenarios; PDF, ACF, PSD and
  multifractal detrended fluctuation analysis should be combined.

**V19 implication.** A full GAN is unnecessary for a first stress test. A
transparent **block-bootstrap + GPD tail injection** simulator preserves
temporal dependence, diurnal shape, negative prices and joint price/solar
structure while making the tail severity controllable. It also gives a
reproducible, auditable stress distribution.

---

## 7. V19 research design: Stress-Aware Decision-Focused Learning (SDFL)

### Idea

Train the same concave-critic / hypograph-QP policy with three changes:

1. **Smoothed clearing (straight-through estimator).** During training the
   hard band indicator is replaced in the backward pass by a temperature-
   controlled sigmoid. The forward cash flow and physical transition remain
   exactly the hard market clearing. This gives a nonzero, locally smooth
   gradient where V18 measured zero realized-bid VJPs.
2. **Stress-augmented training data.** A block-bootstrap + GPD simulator
   generates stress days from the training-period distribution, with
   controllable spike frequency and magnitude. The model trains on a mixture
   of historical and stress days.
3. **Tail-aware evaluation.** Evaluate on the real 12 October 2026 NEM event
   and on a held-out synthetic stress set. Report total incremental value,
   spike-window revenue, pre-spike SOC, discharge during the spike, missed
   spike intervals, and cycles.

The method is deliberately **not** another architecture. It changes the
training signal and the evaluation protocol, which is what V18 showed is
missing.

### Hypotheses

- **H1 (clearing).** STE clearing increases the fraction of nonzero
  decision gradients and improves stress-window revenue relative to hard
  clearing, without changing the forward policy.
- **H2 (stress).** Stress-augmented training increases pre-spike SOC and
  spike-window revenue at a modest cost in calm-period revenue.
- **H3 (robustness).** The V19 variants beat the frozen V17 C and V18
  factorial cells on the real October 2026 stress window, while remaining
  competitive on the Dec/Jul development weeks.

### Falsification

If STE clearing and stress augmentation do not improve the real stress
metrics, or if they improve them only by over-cycling in calm periods, the
idea is rejected and reported as a negative result.

### Stress-test data

- **Real:** `data/expanded/october_recent/market.csv`, 7-day window starting
  8 October 2026, containing the 10 October cap event and the 12 October
  AU$23,107 event.
- **Synthetic:** block-bootstrap days from the training period with GPD tail
  injection; a held-out simulator seed is used for evaluation.

### What V19 will not claim

- It will not claim that the smoothed clearing is the true market clearing;
  it is a training surrogate.
- It will not claim that the synthetic stress distribution is a calibrated
  probabilistic forecast.
- It will not claim general superiority on calm windows.

---

## 8. V19 empirical result

The V19 implementation is in `src/solar_bidding/stress.py`,
`src/solar_bidding/differentiable_hypograph_lp.py` (reserve rows),
`src/solar_bidding/scenario_lp.py` (reserve carve-out),
`scripts/v19_stress_dfl.py`, `scripts/v19_benchmark.py`, and
`scripts/v19_stress_holdout.py`. The full report is
`reports/v19_stress_dfl/README.md`.

Key findings:

- **October 2026 real NEM event.** The frozen V17 C and V18 C1_B0 policies
  entered the first spike with 0 MWh and captured 33-37% of the
  perfect-foresight spike revenue. A 4 MWh (20% SOC) reserve raised capture to
  94%; a 6 MWh (30% SOC) reserve reached 100%. The paired four-window gain
  over V18 C1_B0 is +33,882 AUD (4 MWh) and +34,944 AUD (6 MWh), 5/5 seeds.
- **June 2025 real NEM event.** V17 C and V18 C1_B0 captured 0.7-0.9%; the
  4 MWh reserve reached 33.6% and the 6 MWh reserve 43.8%. The incremental gains
  over V18 C1_B0 are +59,552 and +78,766 AUD (5/5 seeds). The June event is
  longer, so the one-time reserve is depleted before the end.
- **Synthetic boundary condition.** In three severe held-out synthetic stress
  scenarios the baseline already had 3-16 MWh before the spike and captured
  67-100%. The reserve then only paid its opportunity cost (0/5 seeds). The
  reserve is insurance for low-SOC severe events, not a universal improvement.
- **Mechanism.** The extra AU$5,000 band alone did not explain the gain; the
  reserve carve-out did. Training-only tail weights and soft reserve penalties
  did not fix the empty-battery behavior. A causal spike-probability head had
  AUC 0.88 on stress-augmented validation but did not anticipate the sudden
  12 October jump; holding charge is more robust than forecasting the event.

The next research step is a **risk-conditioned reserve** that activates when
the battery is scarce and a spike is plausible, rather than a fixed reserve
that also charges an opportunity cost in already-charged states.
