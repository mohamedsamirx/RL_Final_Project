# Independent mechanism confirmation: design requirements

Status: preparation, **not** an executed confirmatory study or a date preregistration. The executed next step is the July signed-advantage diagnostic. No new data acquired here. Earlier learner gates and August 2025 restrictions remain in force.

## Scientific question and fixed comparison

Do short continuation proxies systematically misrepresent signed weekly improvements under feasible solar–battery control across additional market blocks? Freeze the original joint MPC and all three saved learned-policy families with every seed; do not choose the best July seed. For each block and activation path, use identical realized prices/solar, initial SOC, feasible execution, accounting and issued information for every method. Average all predeclared seeds and paths **within each method/block**; market blocks, rather than time steps or SOC grid points, are the primary replication units. Numeric seeds from different learners are not a matched-pair design.

Primary descriptive economic output: untrimmed mean block-level marked AUD difference from fixed joint. Primary mechanism output: per-block difference between full-week signed sums and H24 sums, plus per-block material sign-disagreement rates. Report every block, all seeds, path variation, physical equivalence, gross positive/negative mass and cancellation. Median/IQM and leave-one-block-out summaries are secondary; trimming away price spikes changes the economic question. No stable CVaR claim from seven days. No superiority claim or gate change from this diagnostic.

## Exposure and chronological restrictions

The [metadata exposure ledger](exposure_ledger.json) conservatively marks every acquired quality-file range as exposed, including forecast warm-up. It contains no new market outcomes. It is **not a complete audit of all historical access**, and candidate dates need a full check against raw manifests, notes and prior reports before being called unseen. Most post-June-2025 seasonal ranges have already been acquired. Thus the review's suggested twelve spread-out weeks is a feasibility idea, not an available fresh panel or a statistically sufficient sample size.

All evaluation dates must follow the latest data/continuation labels used to fit every frozen policy being compared. Earlier seasonal blocks would require a separate rolling-origin refit protocol. Forecast training/issue timing must be documented per block; a future model cannot be retrospectively applied to an earlier week and called causal. The reserved August 2025 window remains ineligible until the original promotion restriction is satisfied.

Future calendar weeks could avoid prior exposure, but prospective results do not yet exist and a short contiguous future panel would not establish four-season robustness. No automation or acquisition was started. Select dates by a calendar-only rule after auditing eligibility; never choose them by spikes, apparent action opportunity or policy return.

## Required lock before acquisition

1. Exact eligible/date manifest and causal cutoffs, including warm-up coverage and replacement dates. Freeze a deterministic missing-data rejection rule applied jointly to every method; publish every rejected block and reason.
2. Full source/model hashes, forecasting procedure, battery/reserve settings, inventory mark, activation generation and fixed path seeds. State clearly that IID activation is synthetic and historical prices are not market-clearing feedback.
3. Exact origin/SOC sampling and weighting if a common-state panel is added. Keep it separate from own-policy occupancy accounting. Use training-defined event thresholds and aggregate repeated states within common events before event summaries.
4. Exact aggregation and analysis script, exercised on existing development/synthetic data. Report uncertainty only under a stated block/dependence model; few nonstationary blocks can make even cluster bootstrap intervals unreliable.
5. A predeclared compute budget, finite block count and stopping rule independent of outcomes. If inferential tests are desired, freeze nulls, multiplicity control and power assumptions beforehand. Negative or inconclusive findings complete the study.

## Candidate later method, conditional on replication

If continuation mismatch recurs and useful action differences are identifiable from causal observations, train with training-only full-episode continuation targets and occupancy-aware data collection, compare against simple terminal-value/MPC tuning, and consider conservative updates. The reviewed API/AGGREVATE/CPI/NMPC methods are established prior art; their assumptions must be checked rather than cited as guarantees. If the useful alternatives are too sparse or unpredictable, a strong fixed MPC plus an empirical failure analysis may be the defensible scientific outcome.
