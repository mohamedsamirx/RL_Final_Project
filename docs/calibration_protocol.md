# Causal calibration and fresh spike stress protocol

Exact configuration: configs/calibration.json. Dates were fixed before data
acquisition. Before any new controller fitting or evaluation, the selection metric
was refined from an iid-fair correction to empirical CRPS, appropriate for an
issued stratified ensemble. The superseded draft is retained under configs/archive.
No dates, methods, assets or controller-profit results changed in that amendment.

## Separate questions

1. How much of earlier apparent undercoverage came from the eight-member quantile
   convention? Recompute old forecasts without changing any controller decision.
2. Does a causally rolling residual bank improve forecasts and decisions?
3. Does ECC-Q marginal quantization improve on random sampling with the same bank?
4. Do improvements survive an externally documented, previously unevaluated spike week?

## Chronology

| Window | Forecast train | Initial error calibration | Selection/validation | Test |
|---|---|---|---|---|
| December stress | Nov 20–Dec 3, 2025 | Dec 4–10 | Dec 11–17 | Dec 18–24 |
| June calendar | May 4–17, 2026 | May 18–24 | May 25–31 | June 1–14 |
| October recent | Sep 17–30, 2026 | Oct 1–7 | Oct 8–14 | Oct 15–21 |

December is selected from AEMO/AER event reports, not controller profits; report
it separately from the calendar tests. New test timestamps must be disjoint from
both earlier studies. This is a historical hindcast with a method designed after
prior project work, not a controller that was actually deployed in December 2025.
All fitted weights, library entries and December selection observations nevertheless
obey the historical information boundary. No event warning enters observations.

## Fixed assumptions and candidates

The existing fractional-curtailment physical interface and shared open-loop scenario
MILP are unchanged. Forecast horizon 72 five-minute steps; ridge alpha 100; 8 paths;
CVaR alpha 0.75; risk weight 0.25 preset in the protocol. Same battery, solar proxy,
connection limit, degradation and inventory valuation as the preceding uncertainty
study. Reserve earnings remain excluded. No synthetic spikes are injected.

Candidates: point MPC; risk MPC with a fixed seven-day error bank; risk MPC with
a rolling 14-day mature-error bank; risk MPC with that same rolling bank and ECC-Q;
a validation-tuned sign-aware rule; and hindsight. Point/rule/hindsight have no
CVaR penalty; the simulator's generic risk_weight call argument is ignored by its
point/rule/oracle branches. Reports distinguish that call argument from effective
solver weight. Three scenario policies share the same effective penalty.

For the rolling bank at decision index t, retain only origins u aligned with the
one-hour sampling stride such that u>=train_end, u>=t-14*288 and u+72<=t.
Read target prices/solar only after that test. Select clock-near origins within
circular +/-2 hours, with nearest-clock fallback. Even cached records generated in
a later replay cannot enter an earlier decision. Log the latest used target index,
which must be strictly less than t, for all decisions and diagnostic origins.

ECC-Q replaces each sampled residual's marginal rank with the conditional rolling
bank quantile i/(8+1), retaining the joint historical rank template across leads
and signals. It is an empirical adaptation, not proof of tail calibration. Solar
is clipped to [0,20] MW, just as in the preceding study.

## Selection and metrics

Use only December 11–17 validation to select the calibration variant with the
lowest mean empirical CRPS over price and solar, each normalized by its training-
only standard deviation. Score hourly origins with overlapping horizons; do not
treat them as independent trials. This forecast selection never uses test revenue.
A large training price standard deviation can reduce price's normalized weight;
both individual signal scores are therefore reported. There is no claim that a
forecast-score winner necessarily maximizes trading value.

Select rule quantile levels from the same 3x3 grid as before, using December
validation mean daily increment minus 0.25*CVaR75 of daily incremental loss.
Freeze these levels for all three tests. Numerical thresholds may use local
pretest history. Risk weight is not retuned on the stress week or later holdouts.
Each test starts at 10 MWh and has no daily battery reset.

Report all variants, selection, empirical CRPS, widths, coverage with BOTH linear
and Weibull conventions, daily inventory-adjusted value, empirical downside,
worst day, throughput, intervention and solver gaps. The old coverage correction
is labelled a measurement correction, not model performance improvement. Financial
results for this phase are not pooled with older differently configured studies.
No significance, annual return, guaranteed tail protection, emissions saving or
operational market-compliance claim follows from these three blocks.
