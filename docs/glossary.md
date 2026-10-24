# Project glossary

| Term | Meaning here |
|---|---|
| NEM | Australian National Electricity Market. |
| AEMO | Australian Energy Market Operator; source of public market reports. |
| NSW1 | New South Wales market region identifier used in this study. |
| RRP | Regional reference price, expressed in AUD/MWh. |
| FCAS | Frequency Control Ancillary Services. Reserve capacity is distinct from energy sold. |
| Raise 6-second | The one contingency reserve price modeled in the original pilot; not enabled in the main seasonal energy benchmark. |
| DUID | Dispatchable unit identifier; NYNGAN1 identifies the solar telemetry source. |
| SCADA | Operational telemetry. A sampled MW reading is not an interval-integrated settlement meter or unconstrained sunlight availability. |
| MW / MWh | Power / energy. Five minutes at 10 MW delivers 10/12 MWh before battery-efficiency accounting. |
| MPC | Model predictive control: solve a finite plan, execute its first action, observe and repeat. |
| MILP | Mixed-integer linear program; our planning model uses a binary charge/discharge mode. |
| Terminal value | The value assigned to energy remaining at the planning or evaluation endpoint. The internal planning and common reporting values are distinguished. |
| Ridge forecast | Regularized linear regression predicting several future price/solar intervals directly from lagged observations and clock features. |
| Lexicographic tie rule | First optimize the economic objective; then choose earlier export among plans with essentially equal primary value. |
| Holdout | Observations excluded from model fitting and parameter selection for the evaluated historical period. It does not mean the entire study is a prospective trading experiment. |
| Hindsight / oracle | Benchmark with realized future information, unavailable to a deployable controller. Its upper bound applies only to the same modeled constraints and endpoint valuation. |
| Net value | Simulated cash plus the common final-minus-initial inventory valuation; not corporate net profit or return on invested capital. |
