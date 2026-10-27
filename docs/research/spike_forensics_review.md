# Forecast-channel forensics: research context

## Material Passport

- Type: primary-source review accompanying an exploratory computational diagnosis.
- Date: 2026-10-26.
- Question: why did the nominal joint reserve policy lose energy revenue during the June 2025 spike, even with zero reserve activation?
- Evidence: exact historical trajectories, matched-state channel interventions and closed-loop oracle interventions; no new generalization test.
- Scope: conditional accepted R6 capacity, hypothetical solar/battery, one selected NSW week.

## Closest newly located paper

Ebrahimi, Mohiti Ardakani, Sridhar, Steen and Tuan (2026),
[Economic Impact of Forecast Errors on BESS Participation in Day-Ahead Electricity and Reserve Markets](https://research.chalmers.se/publication/554147/file/554147_Fulltext.pdf),
25th Wind & Solar Integration Workshop. Full seven-page repository PDF read.

The authors solve a daily joint MILP for Nordic energy and three reserve products.
Their synthetic forecasts perturb actual prices with market-specific bias and dispersion;
schedules are then settled at actual prices. Sections 4.3–4.4 explain that errors matter
when they change decisions, with losses concentrated on a few days; the direction of
errors across markets affects the allocation. This is close prior art for our mechanism,
not evidence for a new general discovery. Their hourly Nordic products, activation,
endurance constraints and forecast perturbations differ from our five-minute learned
AEMO forecasts and repeated feedback replanning. Their reported reserve-dominated
revenue mix does not establish that reserve forecasts dominate in our application.

The PDF's extracted equations 21–22 have ambiguous hat notation, so this review uses
the adjacent textual description of forecast scheduling and actual settlement rather
than asserting a literal transcription of those equations. We have not reproduced
their implementation or independently verified their financial results.

## Australian context: abstract-level only

Prakash, Bruce and MacGill (2025),
[The scheduling role of future pricing information in electricity markets with rising deployments of energy storage: An Australian NEM case study](https://doi.org/10.1016/j.eneco.2025.108191),
Energy Economics 142, 108191. The publisher page was blocked in this session;
only bibliographic/abstract-level information was accessible. It studies future-price
information for Australian battery scheduling. It is contextual evidence, not a
full-text-verified explanation of our joint reserve forecast error.

## What the controlled diagnosis can establish

Holding initial SOC, battery, terminal mark, horizon and solar forecasts fixed,
replace only the energy price path, only the reserve price path, or both.
The same-state probes show whether a specific forecast channel changes a specific
action. Closed-loop replays start from a common SOC and allow subsequent inventory
feedback. Their differences quantify interventions inside this simulator; neither
establishes what a deployable corrected forecast could achieve.

Price-truth inputs keep the solar forecast fixed. They therefore remain partly
misspecified and are not a perfect-information bound for the physical system.
A separate all-truth matched-state probe changes solar as well and is labeled
separately. A finite six-hour oracle still does not establish globally optimal
week-long operation. Current-only versus future-only reserve-price probes distinguish
immediate payment from the future inventory/headroom value of reserve.

## Method implication, conditional on the completed diagnosis

A plausible next learner should estimate the decision loss from reallocating energy
capacity to reserve, conditional on current inventory and the joint forecast context.
First compare simpler alternatives: reserve-price persistence, causal forecast bias
correction, and a cautious reserve forecast with the same joint planner. Compare
against both energy-only and the existing energy-first reserve filter. Use training
and validation for all choices and lock independent dates before evaluation. This is
a proposed method family, not an implemented result, proven improvement or novelty claim.
