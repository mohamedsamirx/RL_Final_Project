# Locked disjoint-date reserve forecast validation

## Material Passport

- Question: does the causal reserve-price persistence control improve marked value over the original joint policy on new outcome-unseen dates, and does that result persist under matched synthetic activation?
- Study: retrospective historical evaluation, with design locked before acquisition of these derived windows and execution sources locked before forecasting/controller outcomes.
- Prior motivation: exploratory February/June 2025 forensics and one post-hoc persistence control. These motivating windows are excluded from the new data.
- Status of lock: local execution record, not a prospective deployment backtest or public preregistration.

## Dates and exposure

Use the first Monday on or after the 20th in September 2024, January 2025, April 2025 and July 2025 as the beginning of a seven-day scoring week. The 21 prior days supply 14 training and 7 context days. This yields a spring, summer, autumn and winter calendar sample for the same region/asset; it does not guarantee representative weather or spike coverage. Do not inspect outcomes to shift dates, extend weeks or drop a period.

Record every existing processed market CSV's path, interval range, full timestamp digest and file hash before acquisition, and check no new window timestamp overlaps. Record pre-existing raw archive filenames/bytes, including required monthly archives already cached. January 2025 archive data were previously downloaded for the later inventory-value study; raw archives may contain earlier dates even though the new window was never used as a processed evaluation. Thus these are disjoint controller-outcome holdouts, not pristine raw-data-blind observations. Neither non-overlapping weeks nor three request seeds guarantee independent market samples.

Acquire consolidated DISPATCHPRICE and DISPATCH_UNIT_SCADA for NSW1/NYNGAN1. Use interval-end fixed UTC+10, 288 intervals/day, SCADA scaled 20/102 MW and negative SCADA clipped to zero with counts. Keep source URLs, exact SHA256 and byte counts. Require 8,064 finite, unique five-minute observations per window, with no interpolation/date replacement. Fail and document missing archives or gaps rather than substitute dates. The observed SCADA is dispatched generation, not unconstrained solar availability. Consolidated data do not reconstruct historical publication vintages.

## Fixed model and controllers

Keep the asset and accounting in `configs/reserve_validation.json` and the original numerical sources unchanged: hypothetical 20 MW solar, 10 MW/20 MWh battery, 15 MW connection, 0.95 charging/discharging efficiency, AUD 1/MWh modeled throughput wear. Capacity assumed accepted/enabled; reserve restricted to idle/discharging, 4 MW cap, conservative full-interval delivery guard. No NEMDE, trapezium, real activation-rate, detailed aging or emissions claim.

Fit the original JointForecaster with alpha 100 strictly on the first 14 days, using causal lag/clock features and its original clipping. Seven context days provide lag history; no residual calibration, test refit or hyperparameter search is performed. Predict at every test origin with fixed H=72, including beyond the scoring boundary using issued forecasts. Terminal mark is the training energy-price median, used both in planning and realized final inventory adjustment.

Four methods:

1. `energy_only`: original joint solver, reserve limit zero.
2. `joint_nominal`: original solver, reserve cap 4 MW, original issued energy/reserve/solar forecasts and zero-activation nominal planning.
3. `q_persistence`: same joint solver and energy/solar forecasts, but all 72 reserve forecast leads equal observed RAISE6SECRRP at t−1. It retains nominal zero-activation planning; it does not gain knowledge of future requests.
4. `fixed_mark`: first solve the energy-only MPC; hold its first charge/discharge/fractional-curtailment action fixed and choose first reserve using the existing exact piecewise-linear filter. Use original issued current prices/solar, probability 1/96, grid 0..20 by 1 MWh and V(E)=training-median-price×(E−10). This is the previously implemented energy-first filter, without new value learning.

Subsequent actions may diverge through actual SOC feedback. No learned curve is fitted. Cash, capacity payment, activation energy, wear and terminal marks follow the original executor exactly; an undeliverable commitment raises, not silently clips. No learned/planned objective is credited as realized income.

## Matched requests and exact reuse

Each method faces four cases: zero requests (`none`) and three IID full-interval requests. For window index w and seed in [1701,1702,1703], draw 2,016 uniforms from `default_rng(SeedSequence([20261026,seed,w]))`, with activation one iff uniform<1/96, zero otherwise. Requests are identical across methods. The rate and full-five-minute duration are engineering assumptions, not historical event estimates. `fixed_mark` retains the same planning probability in the zero-request case; no policy knows future requests. The original joint and persistence planners remain activation-blind controls.

Cache original first controls only when origin, SOC float.hex, reserve limit and complete forecast variant match exactly. Separate original and persistent-reserve forecast keys; no SOC rounding or reuse between windows. Each request records solve identity, exact input state and hit/first-use. Save original MILP primal/dual bound telemetry and all first controls. Energy-only outcomes with any activation are exact physical/cash aliases of the canonical zero-request run because enabled reserve is zero. Make all twelve seeded energy-only aliases explicit; activation request columns can be reconstructed separately. Do not count aliases as independent runs.

## Outcomes, comparisons and stopping

Execute all **52 actual trajectories / 104,832 intervals**, representing **64 logical cells**, across the four blocks. Never stop because rankings look favorable or unfavorable. Save every result and failure; no new parameter choices from these tests.

Primary: for each window calculate mean over the three IID paths of persistence-minus-original-joint marked weekly value, then report the equal-weight mean/median/min/max across the four windows and the number with positive mean difference. Also retain each paired seed difference. Secondary: the same contrasts against energy-only and fixed-mark, all zero-request comparisons and activation effects within each method. Report capacity cash and activation MWh separately from total value; total policy differences include changed energy scheduling.

Also report daily incremental-to-passive-solar value, worst observed day and empirical daily CVaR at 0.75, clearly as small-sample descriptive statistics. Price spikes (energy>=1,000) are counted after acquisition, never required for inclusion; correlated intervals are not independent events. Three request seeds share the same market week and do not create twelve independent market regimes. No p-values, confidence guarantee, universal winner or production suitability is inferred from four selected seasonal weeks. A positive aggregate does not erase negative blocks or poor downside.

## Verification

Check design/config/protocol and execution source hashes, raw archive hashes, timestamp exclusion and exact acquisition coverage. Independently rebuild training forecasts and marks, verify request streams, every cache identity/control, original solver bound certificate, physical/cash transition and all reported summaries. Independently re-enumerate fixed-mark reserve optima. Run focused tests for forecast variant separation, t−1 alignment, seeded reproducibility, aliases and cash/activation accounting; preserve all older numerical sources/results. Runners must refuse output overwrite; fresh reruns require an isolated empty output directory.

The result can support or reject continuing this simple baseline, not establish a research breakthrough. A learned method will need to beat these fixed controls under an independently specified follow-up before being selected.
