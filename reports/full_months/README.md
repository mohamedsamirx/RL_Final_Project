# Full-month extension

Frozen calendar extension: February (28 days) and August (31 days), each with
14 preceding training days and 7 validation days. Planner settings remain fixed
from January validation; no test-profit tuning. See the [combined study report](../study_results.md)
for results, adaptation disclosure and limitations.

| Controller | august | february |
| --- | --- | --- |
| Rule | 115,223.09 | 198,796.60 |
| Persistence | 103,072.62 | 187,271.97 |
| Persistence + tie rule | 106,482.09 | 207,699.78 |
| Previous day | 108,068.69 | 194,145.38 |
| Ridge 2 h | 123,712.02 | 234,760.73 |
| Ridge 6 h (selected) | 126,051.02 | 236,697.98 |
| Hindsight | 164,320.37 | 327,625.17 |

## Test price coverage

| Window | Days | Negative intervals | Spike intervals >1000 | Min AUD/MWh | Max AUD/MWh |
| --- | --- | --- | --- | --- | --- |
| february | 28 | 305 | 11 | -82.96 | 20,300.00 |
| august | 31 | 207 | 0 | -18.51 | 311.91 |

Audit: 14 controller runs, 118,944
executed intervals, 202 archive hash references passed.
Shared cached archives across study phases are deduplicated in the combined report.

- [Comparison figure](figures/comparison.png)
- [Cumulative cash](figures/cumulative_cash.png)
- [Metrics](metrics.csv), [daily values](daily_values.csv)
- [Frozen run specification](run_spec.json), [independent verification](verification.json)

Per-controller trajectories and completion checkpoints are in the monthly folders.
