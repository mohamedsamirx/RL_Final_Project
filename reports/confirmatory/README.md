# Locked December/March controller evaluation

The dates and selection rule were locked during V3, before these controller outcomes were evaluated. This study uses the fixed September A/B/D settings and the completed V3 SPO+ selector. No selector, date or model family was retuned on these test results. It is a local predeclared evaluation, not public preregistration or independent data acquisition.

**C is an initialization fallback:** the predeclared three-seed selector chose init. New local ridge models are fitted on each block's first 14 days; all three seed initializations are verified equal to A. They reuse A's results explicitly. There are zero new SPO+ gradient updates and no demonstrated trained-SPO+ advantage.

**Observed pattern:** point MPC beats the scenario pipeline in December, while the scenario pipeline beats point MPC in March. Allowing reserve reduces all four pipelines' realized marked value in both blocks, including the no-activation condition. This is a result for these forecasts/policies and conditional model, not a statement that the best attainable value of reserve access is negative.

Both locked blocks contain zero energy-price intervals at or above AUD 1,000/MWh. They test chronological transfer in ordinary-price regimes, not new extreme-spike protection. Prior spike-regression results stay separate and unchanged.

## Complete operating-value comparison

Values are AUD gross operating cash less modeled wear, plus the change in stored energy at a common training-median mark. Capacity is assumed accepted/enabled; activation is synthetic. Raw cash and component ledgers are saved separately. Neither commercial profit nor actual FCAS delivery is established.

| Locked block / controller | Reserve disabled | Enabled, no activation | Enabled, synthetic stress |
|---|---:|---:|---:|
| december_confirmatory / rule | 6,476.67 | 6,432.41 | 6,419.10 |
| december_confirmatory / A_point | 11,884.09 | 11,862.51 | 11,850.56 |
| december_confirmatory / B_scenario | 10,668.82 | 10,633.53 | 10,627.89 |
| december_confirmatory / D_value_ridge | 10,922.35 | 10,825.12 | 10,815.66 |
| march_confirmatory / rule | 66,317.34 | 63,607.02 | 63,719.15 |
| march_confirmatory / A_point | 72,965.82 | 72,448.82 | 72,337.11 |
| march_confirmatory / B_scenario | 77,578.46 | 77,373.98 | 77,346.34 |
| march_confirmatory / D_value_ridge | 73,941.62 | 73,350.38 | 73,353.54 |

C (seeds 42/43/44) equals A in every condition; it is not another independent controller. The rule, point, scenario and value-selected ridge pipelines are all retained, including unfavorable outcomes.

![Operating value](operating_value.png)

## Matched reserve contribution

| Block / controller | Enabled minus disabled, no activation | Enabled minus disabled, synthetic stress |
|---|---:|---:|
| december_confirmatory / rule | -44.26 | -57.57 |
| december_confirmatory / A_point | -21.58 | -33.53 |
| december_confirmatory / B_scenario | -35.28 | -40.93 |
| december_confirmatory / D_value_ridge | -97.23 | -106.70 |
| march_confirmatory / rule | -2,710.32 | -2,598.19 |
| march_confirmatory / A_point | -517.00 | -628.70 |
| march_confirmatory / B_scenario | -204.48 | -232.12 |
| march_confirmatory / D_value_ridge | -591.24 | -588.08 |

These differences isolate allowing reserve for the same frozen controller, not the value of capacity payments alone. Energy scheduling, curtailment, activation, wear and terminal inventory may change. [value_decomposition.csv](value_decomposition.csv) reconstructs every difference exactly.

![Reserve contribution](reserve_contribution.png)

## Factorial interpretation

| Block | Scenario minus point reserve effect, no activation | Same difference under stress | Change under stress |
|---|---:|---:|---:|
| december_confirmatory | -13.71 | -7.40 | +6.31 |
| march_confirmatory | +312.51 | +396.58 | +84.07 |

The point/scenario contrast compares configured pipelines, including forecast centering and CVaR. It does not isolate probabilistic information alone. Scenario paths model price and solar uncertainty, not a learned activation distribution. Results across these two short blocks do not establish a general winner or an actual contingency probability. No five-minute independence, statistical significance, annualized profit or emissions inference is made.

The three-way interaction is positive on these new blocks (+AUD 6.31 in December, +AUD 84.07 in March), unlike its negative sign on the earlier October/November regression blocks. That is descriptive regime dependence, not a replicated universal benefit of probabilistic planning or a statistical interaction test.

## Forecast accuracy versus decision value

The December point-planner comparison is particularly useful: D's energy-price forecast MSE is 900.02 versus A's 1,194.45, yet its enabled/stress value is AUD 10,815.66 versus A's AUD 11,850.56. Both use the same point MPC and solar forecaster. This is a bounded counterexample to assuming a lower average price error guarantees more realized value; it does not show that improving a forecast generally causes losses.

Forecast scores summarize complete six-hour horizons at hourly origins, whereas control executes every five minutes and replans. They are not identical loss functions or observation counts. In March, B improves forecast scores and value together. See [forecast_summary.csv](forecast_summary.csv) for every signal and method, including counterexamples to any universal ranking claim.

## Data, forecasts and original solver evidence

![Every used market/solar signal](input_signals.png)

Exact monthly observations cover both locked windows without gaps, duplicate intervals or interpolation. Raw archive sizes, URLs and SHA256 manifests remain under the corresponding `data/expanded` directories; market CSVs and raw ZIPs are excluded from Git. Solar is scaled observed NYNGAN1 production, not unconstrained availability. Historical publication vintages are not reconstructed. Raw monthly archives could already contain some observations before this evaluation.

Forecast scores are computed after execution from complete within-test horizons and never used for selection. [forecast_scores.csv](forecast_scores.csv) contains marginal empirical CRPS, normalization by training standard deviation and ensemble MSE. C has the same forecasts as A. Forecast-score differences alone do not establish decision-value improvements.

Independent audit passed **24 actually executed controller/block/case runs**, **72,576 actual intervals**, **8 unique archive hashes**, **54,432 original solver records**, and **18,144 mature-error accesses**. The 56 logical cells and 28 method/seed/activation pairs include explicitly identified equivalences and are not 56 independent runs.

There are 0 relative-gap flags above the requested relative tolerance. Every flagged solve is checked against its original absolute primal–dual bound, not a later reconstruction. All solves pass the 1e-6 relative criterion or the 1e-6 AUD absolute criterion. Rule cases have no optimization calls.

The preserved frozen config contains three inherited narrative strings referring to the earlier October study. They are non-operative; structured `windows` and `fixed_selection` define this execution. [metadata_notes.json](metadata_notes.json) records the descriptive corrections without rewriting the frozen snapshot or changing any numerical setting.

## Limits and next deliverable

The 4 MW eligibility ceiling, ideal response, accepted capacity, constant interval base schedule and full-interval energy guard are model assumptions. NEMDE clearing, registration, measured fast-service compliance, hardware response, PFR/FPP, recovery charges, network constraints, loss factors, capex and detailed degradation remain outside the model. Newly evaluated periods strengthen a bounded chronological comparison, not a commercial or universal-learning claim.

Presentation milestone: these audited outputs now drive the [interactive website and A1 poster](../../website/README.md), with one central message about forecasting/decision objectives and matched reserve obligations. No new tuning or scientific experiment was performed for the presentation. Preserve this study rather than tune models to make these test periods favorable.

## Reproduce

```bash
PYTHONPATH=src python scripts/download_confirmatory.py
PYTHONPATH=src python scripts/run_confirmatory.py
python scripts/verify_confirmatory.py
PYTHONPATH=src python scripts/report_confirmatory.py
pytest -q
```

[Audit](verification.json) · [Protocol](../../docs/confirmatory_protocol.md) · [Original date lock](../../configs/confirmatory_lock.json) · [V3 evidence](../v3_results.md) · [Exposure audit](exposure_audit.json)
