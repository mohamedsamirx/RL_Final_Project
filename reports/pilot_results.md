# Pilot results — 2026-10-24

## What ran

Real AEMO NSW energy and Raise-6-second prices plus NYNGAN1 measured solar telemetry.
4,032 consecutive five-minute observations, from 2026-10-01 00:05:00+10:00 to
2026-10-15 00:00:00+10:00. Eight days train, two validate, four test. Test window:
2026-10-11 00:05:00+10:00 through 2026-10-15 00:00:00+10:00. Battery state is continuous across
test days. No future realized prices or solar enter causal controllers.

Energy price range over all fourteen days: AUD -9.59
to 23,200.00/MWh. Missing intervals: 0; duplicates: 0.
Ridge alpha selected on validation: 100. Planning horizon:
24 intervals. Fixed terminal value: AUD 105.625/MWh.

## Economic comparison

Net value includes cash plus the common final-minus-initial inventory valuation.
Passive solar exports min(replayed output, connection limit), without a battery
or price-responsive curtailment; its four-day cash value is AUD 15,783.90.
Incremental battery value subtracts that common counterfactual. Energy-only has
zero passive generation. Comparisons across configurations change the asset setup;
compare controllers within a configuration to assess learning.

| Configuration | Controller | Net value (AUD) | Increment over passive solar (AUD) | Oracle regret (AUD) | Projected intervals |
|---|---|---:|---:|---:|---:|
| energy | rule | 124,127.80 | 124,127.80 | 15,912.46 | 818 |
| energy | persistence_mpc | 591.88 | 591.88 | 139,448.39 | 0 |
| energy | seasonal_mpc | 2,701.91 | 2,701.91 | 137,338.35 | 0 |
| energy | ridge_mpc | 7,049.06 | 7,049.06 | 132,991.21 | 0 |
| energy | perfect_foresight | 140,040.27 | 140,040.27 | 0.00 | 0 |
| solar | rule | 139,911.70 | 124,127.80 | 15,928.96 | 818 |
| solar | persistence_mpc | 16,380.19 | 596.29 | 139,460.48 | 0 |
| solar | seasonal_mpc | 16,364.12 | 580.22 | 139,476.55 | 0 |
| solar | ridge_mpc | 22,831.30 | 7,047.40 | 133,009.36 | 0 |
| solar | perfect_foresight | 155,840.67 | 140,056.77 | 0.00 | 0 |
| solar_reserve | rule | 139,911.70 | 124,127.80 | 15,962.94 | 818 |
| solar_reserve | persistence_mpc | 16,211.28 | 427.39 | 139,663.36 | 0 |
| solar_reserve | seasonal_mpc | 16,536.95 | 753.05 | 139,337.70 | 0 |
| solar_reserve | ridge_mpc | 23,116.65 | 7,332.75 | 132,758.00 | 0 |
| solar_reserve | perfect_foresight | 155,874.65 | 140,090.75 | 0.00 | 0 |

In the joint configuration, ridge MPC differs from the stronger classical forecast
MPC (seasonal_mpc) by **AUD +6,579.70** on these four days. This is a
pilot observation, not a claim of statistically significant or general improvement.
**The rule-based controller is the strongest deployable baseline in this pilot:**
its joint net value is AUD 139,911.70, compared with ridge MPC's
AUD 23,116.65. Thus the pilot does **not** demonstrate that learning
beats a strong simple policy. See spike_attribution.json and the event comparison
plot for cash earned during prices above AUD 1,000/MWh versus other intervals.
That threshold is descriptive, chosen after the run, not a tuned trading rule.

A simpler controller winning is a valid result; do not select a favorable subset
of test days after seeing outcomes.

## Forecast comparison

Forecasts evaluated in non-overlapping 24-interval test blocks;
all three modeled signals are scored. Forecast accuracy and control value are
separate outcomes.

| Forecast | Energy MAE (AUD/MWh) | Reserve MAE (AUD/MWh) | Solar MAE (MW) |
|---|---:|---:|---:|
| persistence | 164.426 | 0.0225 | 0.430 |
| seasonal | 365.171 | 0.0298 | 0.653 |
| ridge | 207.866 | 0.0221 | 0.427 |

## Feasibility and practical limits

Recorded post-projection constraint violations: **0**.
Safety projections are reported separately. A safe execution does not imply the
original requested action was feasible. Oracle timings in trajectories exclude
its one full-window planning solve; they are not comparable to online solve times.

Solar is rescaled instantaneous dispatched SCADA, not available irradiation or
settlement generation. Reserve capacity is **assumed enabled**, with zero activation;
reserve earnings are hypothetical under this assumption. This is not verified
Australian market bid clearing. Degradation is a simple throughput charge.
No claims of actual profits, emissions savings, or annualized returns are supported.

Four days do not establish seasonal/market-shift robustness or reliable tail risk.
No direct RL policy, SDP, calibrated scenarios or CVaR optimization ran. The learned
component here is a causal joint forecast feeding constrained MPC.

## Artifacts

- [Signal plots](figures/signals.png)
- [Revenue comparison](figures/revenue.png)
- [Battery/reserve/cash trajectories](figures/trajectories.png)
- [Spike and strongest-baseline comparison](figures/spike_comparison.png)
- [Independent accounting and archive audit](verification.json)
- [Metrics](metrics.csv), [full trajectories](trajectories.csv)
- [Forecast errors](forecast_metrics.json)
- [Run metadata and validation scores](run_metadata.json)
- [Data checks](data_quality.json)
- [Model contract](../docs/formulation.md), [next experiments](../docs/roadmap.md)

## Reproduce

See the root README. Run `scripts/run_experiment.py`, then this report generator.
Provenance includes SHA256 of every downloaded archive and source/config files.
Runtime package versions are in run metadata and requirements-observed.txt.
