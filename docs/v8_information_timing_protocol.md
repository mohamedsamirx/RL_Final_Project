# V8 information timing and issued forecast audit

**Status: locked pilot, 2026-10-30. Scope: single-day informational audit on
block-1, market date 2026-10-26. This is not a policy experiment, not a
forecast-model retrain, and not a change to the eight-block replication.
No decision, policy, or block-1 numerical result is modified.**

## Question

Is the block-1 controller's forecast error explainable by the price forecast
model itself, or also by the **information available at decision time**? A
strong external baseline can separate these two ideas: if AEMO's official
5-minute issued forecast and our learned ridge forecast disagree in ways that
track realized price direction, the market's causal information path contains a
mechanism worth studying.

## Inputs

Only existing saved inputs are used. Block-1 market `market.csv` and the
issued `forecast.npz` are read.P

For the external baseline, the AEMO **5-minute pre-dispatch P5MIN** report dated
2026-10-26 is used, parsed for NSW1 5-minute regional forecast rows. No other
AEMO product is used, and no alternate date is substituted.

This is an**information-level audit**. It does not train, fit, reoptimize, or
select anything, and it does not change the block-1 trajectory.

## Causal contract

For every 5-minute decision interval in the block1 test day, the outer day
archive contains a P5 run at the same interval and a row whose
`INTERVAL_DATETIME` equals that market timestamp. We use the **latest published
AEMO P5 run for the market interval**. This is a 5-minute issued pre-dispatch
forecast issued on the same decision cycle.

Because we only save one day of AEMO P5 data, we do **not** compare the same
minute across adjacent days and therefore do not use a `previous_day_r_rp`
baseline in the report output.

We also have our own **issued ridge forecast** `points[n,0,0]` for the same
interval origin, i.e., the model's lead-0 price path.

Because the AEMO P5MIN file is a 5-minute forecast archive and not an exact
market price source, the comparison is **not** a judgement about whether either
forecast is ultimately optimal. It is a judgement about forecast **consistency
and direction**.

## Core comparison

For each decision interval `t` on 2026-10-26:

- `actual_r_rp`: realized SSE RRP price from `market.csv`.
- `origin_r_rp`: our ridge issued forecast at the same origin.
- `aemo_r_rp`: AEMO P5MIN forecast at the same interval, issued before it.
- `persistence_r_rp`: previous realized market RRP from `market.csv`.

The audit computes MAE, RMSE, bias and signed-direction agreement relative
to persistence. It reports the number of intervals where the forecast
and realization had the same sign, opposite sign, and where the **forecast
missed the direction of the persistence baseline**. These statistics are
descriptive, not inferential.

## Baselines

- `persistence_r_rp`: causal baseline, no parameter fitting.

It is reconstructed from `market.csv` account data and is not an optimizer
output. The AEMO P5MIN forecast is a **published issued forecast**, not a
deployable recommendation.

## What this is not

- Not a learned controller or trading decision.
- Not a market-clearing or bid-decision study.
- Not an inference that either forecast approach "wins" in general.
- Not an expansion into other periods or regions.
- Not a modification of the existing block-1 study or of the eight-block
  replication.

Outputs live in `reports/v8_information_timing/`. Source hashes are frozen
before any numeric evaluation.
