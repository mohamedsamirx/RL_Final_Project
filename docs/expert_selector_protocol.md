# State-aware expert selection: finite-horizon fitted Q development

## Material Passport

- Date: 2026-10-27, Toronto.
- Question: can sequential, SOC-aware learning choose between four feasible energy/reserve controllers more profitably than myopic selection or any fixed controller?
- Scope: first bounded development experiment, not an independent final-method claim.
- Existing simulator and numerical source files remain frozen.

## Data roles and conditional holdout

Meta-training uses the existing January 20–26, February 17–23, April 21–27 and June 23–29, 2025 market weeks, with their original cached causal forecasts and request paths. Each underlying forecast model fitted its own preceding 14-day training period; the new learner uses the four later historical weeks as transition data. All transition rewards and next observations precede July 2025. July 21–27 is reused development validation: its previous controller outcomes informed the research direction, so it is not a fresh test or pristine model-selection holdout.

Reserve the disjoint 28-day window starting August 4, 2025, with test August 25–31 and 14 training / 7 context days. Lock its timestamp exclusion against all current processed inputs before fitting. Do not acquire or inspect its signals until the validation promotion criterion below passes. If the criterion fails, record that the conditional test remains unacquired; do not search for a better seed, alter hyperparameters or extend training in this experiment. A future changed method requires a separate design.

## Policy and observations

A meta-action selects one existing expert **for one five-minute action**: energy-only MPC, original joint MPC, reserve-price-persistence joint MPC, or the energy-first fixed-mark reserve filter. Recompute that expert at the learner's current SOC; do not borrow a control from another controller's different SOC trajectory. Reconsider next interval. This is a finite expert action library, not unrestricted dispatch optimization or a temporally extended option commitment.

Observations include SOC/20, the current training-median inventory mark, issued current and future summaries of energy/reserve/solar forecasts, past price/reserve/solar lags, recent historical summary statistics, and known clock/weekday. Use fixed asinh price scales (energy/100, reserve/10), solar/20; no test-based standardization. Forecast features must use the cached issue at that origin. Raw observed signals at current or future intervals are forbidden in policy features. The no-SOC ablation removes the SOC feature entirely, while its selected expert still executes feasibly at actual SOC.

## Counterfactual transition design

For each training week, consider offsets 0..2014 (exclude the last, so causal next context at offset+1 exists). Include an origin with Bernoulli probability 1/12, except include all origins with |actual energy price|>=1000 or actual reserve price>=100 with probability one. These are training-only outcome-based sampling strata. Use SeedSequence([20261027, training_window_index]) for inclusion draws and store every propensity/draw. Each included origin is paired with SOC grid [0,0.5,1,5,10,15,19,19.5,20] MWh and all four expert actions. Regression weights are inverse inclusion probabilities; no false claim of extra independent market days from synthetic SOC states.

Compute the original, zero-reserve and persistent-reserve MPC first controls at the same state using exact cache identities; the fixed-mark expert reuses the zero-reserve action then the existing exact reserve filter. For each expert, simulate **both** no-call and full-call outcomes, using actual training energy/reserve prices and solar. Their probabilities are 95/96 and 1/96. Preserve distinct next SOC and reward for each branch; never evaluate a nonlinear continuation at an average SOC. Current capacity payment is earned in both branches, activated energy/wear once.

Let v be that window's original training-median price. The per-step scaled reward is

r = [cash − passive_solar_cash + v(E_next−E)] / 100.

For a finite sequence and gamma=1, these rewards telescope to incremental cash plus the same linear final-inventory adjustment used in evaluation, divided by 100. The passive-solar term is action independent. No learned value is added to reported cash. Known physics generates counterfactual labels; this is model-based batch RL, not a reproduction of model-free logged-data learning.

## Learners and Bellman updates

Q0=0. For k=1..24, fit four-output ExtraTrees regression on the same sampled states, with one output per expert:

Y_k(s,a) = sum_b P(b) [r_b + max_a' Q_(k−1)(context_next, SOC_next_b, a')].

Use 64 trees, depth<=8, min_samples_leaf=16, n_jobs=1, seeds 42/43/44, fixed across iterations within each seed. Use all sampled states and inverse-propensity weights. No validation-based tree, iteration or feature selection. Twenty-four undiscounted backups approximate a finite two-hour allocation horizon; they do not imply infinite-horizon convergence, a fully observed stationary market MDP, or true global optimality. The four expert planners themselves retain six-hour forecasts. Future context/SOC extrapolation and Bellman approximation error remain possible.

Save the first update as the identical **myopic** learner. Save update24 as **FQI**. Independently train update24 without the SOC column as the **no-SOC** ablation, with the same seeds, data, weights and hyperparameters. These give nine prespecified learned policies. Choose the highest predicted expert value; ties within 1e−9 prefer the earlier library index. No best-seed selection or ensemble invented after outcomes. Store iteration target/prediction hashes and numerical diagnostics, final/first models and fixed probes; independently retrain to verify updates.

## Constant controls and development replay

Retain all four fixed experts. Select a separate best constant expert using equal-weight training-week means of the three original IID path returns. Most trajectories already exist and are reused with explicit provenance. Generate only the six missing persistent-reserve IID training trajectories (three each for February/June), on those weeks' original request paths. Do not select the constant from July. Existing no-call persistence trajectories are reused rather than invented IID aliases. This constant is an additional alias of a fixed expert in validation.

Run each of nine learned policies on July's original zero-request and three IID paths, identical across methods, from the common 10 MWh initial SOC without resets. That is **36 new trajectories / 72,576 intervals**, plus the existing four fixed expert logical cells per path. Store every choice, all four predicted Q values, score gap, switching, actual state/action/cash and source solve/query/filter identity. Reuse only exact origin/SOC float.hex/reserve-limit/forecast-variant planning matches; no SOC rounding. All forecasting, physical constraints, pricing and final marks remain matched. Activation rate and full-five-minute duration remain declared engineering assumptions, not observed contingency statistics.

For each seed/method, average marked value over its three IID paths. Primary contrasts are FQI versus the training-selected constant, and paired FQI-minus-myopic and FQI-minus-no-SOC. Also show all four fixed experts, every seed, zero-call cases, capacity/activation accounting and descriptive daily downside scores. Request seeds share a market week; forest seeds share the same transition dataset. Neither creates independent market samples.

## Promotion and stop rule

Advance the fixed FQI family to the already locked August test only if **all** hold:

1. Median over forest seeds of IID mean value exceeds every fixed expert's IID mean.
2. Median paired FQI-minus-myopic IID difference is positive.
3. Median paired FQI-minus-no-SOC IID difference is positive.
4. At least two of three FQI seed IID means exceed the training-selected constant.
5. Median over FQI seeds of the mean empirical daily CVaR loss (0.75) across IID paths is no worse than the constant's corresponding score.

These are development go/no-go conditions, not significance tests or risk guarantees. If they pass, evaluate all fixed experts and all nine fixed learned policies on the one reserved August block under shared zero/IID requests (new salt20261027, seed, index0), without fitting the learner again or selecting a forest seed. If data fail completeness, retain the failure; never substitute dates or interpolate. If conditions fail, finish with a negative development result and leave August unacquired. No additional method variants are authorized by this experiment's stop rule.

## Verification and interpretation

Lock config/protocol/exposure before new teacher labels, execution sources before dataset generation/fits, model artifacts before validation outcomes, and the go/no-go decision before conditional acquisition. Check existing source/data hashes, sampling/propensities, causal contexts, same-state expert controls, branch transitions and shaping, exact cache/solver/filter records, Bellman target reconstruction/retraining, selection using training only, every validation choice/cash/state, all contrasts and the promotion rule. Run tests for future-signal invariance, two-outcome nonlinear continuation, potential telescoping, cache/selection ties and no-SOC removal.

A good result is only within this four-expert library, assumed acceptance/physics and synthetic activation model. FQI, controller switching and RL/MPC hybrids have prior art; neither novelty, commercial readiness nor a final winning solution follows from development validation.
