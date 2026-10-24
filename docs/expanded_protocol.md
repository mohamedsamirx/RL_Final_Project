# Expanded evaluation protocol

Frozen before reading new holdout prices or controller results. Machine-readable
settings and freeze time: `configs/expanded.json`. The October pilot is preserved
under `reports/archive/pilot_v1`, including source snapshots. October diagnostics
are exploratory; they do not supply new out-of-sample evidence.

## Sampling and information boundaries

Use the first 28 days of January, April and July 2026, chosen by calendar spacing
rather than observed profits or known events. These are three seasonal samples,
not three complete months and not a multi-year study. Per window: 14 days train,
7 days validation, 7 days test. All five-minute intervals are retained. Each window
starts its test with the same 10 MWh inventory and carries energy continuously
through its seven days. There is no overnight reset. Windows are separate assets'
replays with independent initial inventory; no continuity is claimed across gaps.

These are newly acquired historical holdouts, not prospective live evaluation.
Algorithm design follows the exploratory October study; report that researcher
exposure explicitly. Each fitted forecast and each local price threshold uses only
observations preceding the relevant historical test week.

January validation alone selects a ridge planning horizon (1, 2, 6 hours) and
planning terminal multiplier (0.5, 1, 1.5). Choose by validation economic value,
using a **common train-only inventory value** across candidates. Freeze these two
settings for all test weeks; do not select a new winner after viewing test cash.
Forecast ridge alpha is chosen on each local validation block for the needed
horizon by standardized forecast MSE, then the model is refit through validation.

Report test cash and net value separately. Every planner is scored using the same
local train+validation median inventory value, regardless of the terminal value it
uses internally. Changing scoring valuations between candidates would be unfair.

## Comparisons

Rule, original persistence MPC, persistence MPC with economic-optimum-preserving
lexicographic early export, previous-day MPC, default ridge MPC, validation-selected
ridge MPC, and a full-week hindsight benchmark. Original methods are preserved;
the extra persistence comparator tests a diagnosed optimizer tie behavior rather
than silently replacing the old result.

Use solar plus energy for the primary benchmark. This removes hypothetical reserve
enablement from the explanation of the energy-controller gap. The October joint
reserve experiment remains exploratory evidence under its original assumptions.
No claim of compliant FCAS bidding is added in this phase.

For the lexicographic comparator, first solve the unchanged economic MILP, then
maximize earlier net export subject to primary economic objective within AUD 1e-6
of that optimum. This is a deterministic tie rule, not knowledge of realized
future prices. It can improve or harm realized cash; compare it empirically.

## Diagnostics and reporting

- Plot October spike prices, forecasts, pre-action energy, signed battery actions,
  and cumulative cash. Count empty-battery spike intervals and expensive charging.
- Evaluate the 3x3 planner sensitivity on October validation, labelled exploratory.
- Evaluate the declared 3x3 selection grid on January validation, before test runs.
- Save every interval and daily cash/inventory-adjusted attribution.
- Report each month separately plus totals; compare learned methods to the rule
  and the stronger persistence baseline, not only the weakest MPC.
- Describe negative-price and >AUD 1,000/MWh intervals after acquisition without
  dropping windows or retuning methods by regime.
- Independently audit physics, accounting, chronology, raw hashes and oracle bounds.

Twenty-one held-out days in three weeks are too few for strong tail-risk,
statistical significance, annual-return or market-shift claims. Do not manufacture
confidence intervals by treating five-minute observations as independent trials.

## Coverage-driven extension, frozen separately

After the three initial test weeks had completed, their price-regime report showed
no prices above AUD 1,000/MWh. A separate protocol, `configs/full_months.json`,
therefore adds **all of February and all of August 2026**, with 14 training and
7 validation days immediately preceding each month. The already-selected six-hour
horizon and terminal multiplier 1 remain frozen. Local alpha selection still uses
only preceding validation observations.

This is an adaptive *evaluation coverage* extension and is reported separately
from the original predeclared sample; it is not retrospectively described as part
of the initial protocol. New test dates are disjoint from all earlier test dates.
Pretest history can overlap earlier studies' test weeks, as in ordinary causal
walk-forward fitting; no future observations enter a month's model. The original
three-week results are retained even if the new months contradict them.

Full-month output is under `reports/full_months`; the combined study report is
`reports/study_results.md`. No further date selection is triggered by controller
rankings. Whether the extension contains price spikes is reported honestly.
