# Correction: interpreting eight-scenario interval coverage

The previous report's numerical linear-quantile coverage was reproduced exactly.
The interpretation of 54–59% price coverage as strong evidence of poor calibration
was overstated. Those numbers alone confound forecast quality with finite-ensemble
quantile estimation. No trading decisions, economic values or scenario paths have
been changed by this audit.

For eight independent Uniform(0,1) samples and an independent truth, NumPy's
linear 12.5th/87.5th percentile endpoints have expected coverage
7 * 0.75 / 9 = 58.33%. The Weibull plotting-position convention yields 75% expected
coverage in that uniform example. A fixed-seed 100,000-case check reproduces both.
This is not a distribution-free coverage theorem for financial time series.
`weibull` here names a sample-quantile convention, not a fitted Weibull distribution.

On the SAME saved forecast procedure, price coverage is 58.75%/53.56% with linear
endpoints and 76.09%/69.91% with Weibull endpoints in May/September. September
still differs from the nominal level; there is no proof of joint path calibration.
Solar results are retained in old_coverage_audit.csv. Horizon observations overlap.

The new experiment reports both conventions for every method and also empirical
CRPS of the actual eight-member forecast distribution. A convention-only coverage
increase is not credited as a model improvement. Selection uses empirical CRPS,
not its iid fair correction: ECC-Q members are stratified, not iid draws.

Sources:
- [NumPy quantile methods](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html)
- [Schefzik, Thorarinsdottir and Gneiting (2013), ECC](https://arxiv.org/html/1302.7149v2)

The old report is retained with a prominent correction link. The original copy is
preserved under reports/archive/uncertainty_v3/README_original.md.
