# Calibration research, measurement correction and stress selection

Reviewed 2026-10-24. This phase first audits the measurement, then tests calibration
changes with fixed controls and causal error availability.

## Finite-ensemble coverage interpretation

[NumPy's quantile reference](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html)
documents distinct plotting-position conventions, including default linear and
Weibull quantiles. Both are sample-quantile algorithms; Weibull here does not mean
fitting a Weibull distribution to electricity prices.

For eight independent Uniform(0,1) members, each order statistic has expectation
k/9. Linear 12.5th and 87.5th percentile endpoints interpolate order positions
1.875 and 7.125, so expected interval width—and coverage of independent uniform
truth—is (7.125-1.875)/9 = 58.33%. With Weibull plotting positions, those endpoints
have expected coverage 75% in this uniform example. This is our analytic check,
not a distribution-free theorem for time series or arbitrary price distributions.

The previous report's linear coverage numbers were reproduced exactly. The same
old forecast paths have price coverage 76.09%/69.91% under Weibull endpoints,
instead of 58.75%/53.56%. Therefore the earlier interpretation of severe undercoverage
was overstated. No old economic results were altered. See the preserved
[measurement audit](../../reports/calibration/coverage_correction.md).

## Dependence-preserving quantile ensembles

[Schefzik, Thorarinsdottir and Gneiting (2013), Uncertainty Quantification in Complex
Simulation Models Using Ensemble Copula Coupling](https://arxiv.org/html/1302.7149v2).
Read the ECC-Q formulation and its discussion of quantization, reordering and
verification ranks. ECC-Q uses marginal quantiles i/(M+1) and reorders them using
an existing ensemble's multivariate rank template. This motivates a small empirical
adaptation: compute marginal quantiles from a causally available historical error
bank and retain the sampled joint price/solar error path ranks. No meteorological
model or external implementation is copied. Historical forecast residuals are not
weather-model perturbations, and clipping solar at physical bounds introduces ties;
rank preservation cannot establish calibrated multivariate tail probabilities.

The primary selection score is empirical CRPS of the actual eight-member issued
distribution. It is applicable to a discrete forecast regardless of how members
were generated. The iid fair correction is not used to select ECC-Q, whose members
are stratified and not iid. All methods also retain both interval conventions,
so a measurement-only improvement is not counted as a new-model gain.

## Causally rolling calibration

The earlier [2025 time-series conformal screening](uncertainty_review.md) motivates
responding to changing errors, but our rolling empirical bank is **not conformal
prediction**. It keeps only errors from origins in the latest 14 days for which
the complete six-hour target path has matured. At decision t, origin+72<=t is
required; origin<t alone would leak future targets. Fixed model weights preserve
a clear training/error split. The bank may use previous validation/test observations
after they mature, just as an online controller could. All access times are saved
and independently checked. No coverage or exchangeability guarantee is claimed.

## External stress-window selection

[AEMO Q4 2025 Quarterly Energy Dynamics, Table 2](https://www.aemo.com.au/-/media/files/major-publications/qed/2025/qed-q4-2025.pdf)
identifies high NSW five-minute price events on December 18–19, 2025.
The [AER's Q4 2025 high-price report](https://www.aer.gov.au/publications/reports/performance/prices-above-5000mwh-october-december-2025)
independently identifies December 19 using its then-applicable 30-minute reporting
threshold. These are different aggregation criteria, not contradictory event lists.
We freeze December 18–24 as an event-targeted retrospective stress week before
seeing any controller profit on those days. The event flag is never an input to
the controllers. June 1–14 and October 15–21 are separate calendar holdouts.
The stress week is not a random or representative sample, so it must not support
an annual-return or frequency-of-success claim.
