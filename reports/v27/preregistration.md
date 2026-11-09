# V27 prospective pre-registration

**Frozen:** 2026-11-09, before any data for the evaluation window exists.

**Evaluation window:** 2026-12-01 00:05 through 2026-12-07 24:00
(Etc/GMT-10), with 2026-11-30 as causal warm-up. The window is a full
Monday-Sunday week. It does not exist in the AEMO archive at freeze time.

**Why this window.** The V26 test panel is reused. A genuinely prospective
window is the only way to test whether the protective shield and the selection
rules survive a blind post-freeze week. The window is pre-registered before the
data are published; no parameter, candidate, or rule may change after this
file is committed.

## Frozen objects

- Candidate pool: the 17 ladders in `reports/v27/v27_candidate_returns.json`
  (top-8 discrete + top-8 continuous + consensus from the V26 hand pool).
- Hand value: base 110, scarcity 40; scalar reserve 16 MWh.
- Learned ensemble: ten `expanded_seed_*` critics, ladder 2/2/1/0.
- DC static/full/price: the V26 causal configurations.
- Selection rules: `mean_min`, `cvar`, `minimax_regret`, `paired`,
  `paired_minimax`, `regime_weighted`, with the selected ladders recorded in
  `v27_selection_rules.csv` at freeze time.
- FROZEN: 2026-11-09.

Frozen selections on the V26 three-event block:

| Rule | Ladder |
|---|---|
| mean_min | 2/2/1/0 |
| cvar | 2/2/1/0 |
| minimax_regret | 2/2/1/0 |
| paired | 2/2/1/0 |
| paired_minimax | 6/2/2/2 |
| regime_weighted | 2/2/1/0 |

The V26 hand 6/4/2/0 is included as a reference controller even though no
three-event rule selects it; the prospective window is a test of both the
rules and the identification argument, not a rescue of the V26 result.

## Primary endpoint

Daily incremental battery revenue (AUD), averaged over the seven evaluation
days. The primary contrast is each controller versus the tuned scalar, using a
paired day sign-flip test (2^7 = 128 sign patterns) and a day bootstrap.
This is a small window; the result is descriptive and will be reported with its
full uncertainty, not as a confirmatory p-value.

## Secondary endpoints

- Event total and worst day.
- Stress/calm split using the predeclared regime labels.
- Terminal adjustment and cycles.
- Hindsight oracle over the frozen candidate pool (diagnostic only).
- Selection-rule regret relative to the per-controller scalar.

## Controllers

1. Tuned scalar R=16.
2. Hand discrete 2/2/1/0.
3. Hand continuous 6/4/2/0.
4. Relative quantile q95/9/1.1.
5. Learned ensemble (expanded, 2/2/1/0).
6. DC static, DC full, DC dual-only, DC price-only.
7. The six selection-rule ladders.

## Acquisition

`scripts/v27_future_window.py` checks the AEMO daily archive for
`PUBLIC_DISPATCHIS_20261201.zip` through `20261207.zip` and the matching SCADA
files. If they exist, it builds a temporary window, records URLs/bytes/SHA256,
runs the frozen controllers, and writes `v27_future_window_results.json`. If
they do not exist, it exits with `status: not_yet_available` and does not
evaluate anything.

## Bound on the claim

A single 7-day window, even genuinely prospective, cannot certify a 1,432 AUD
event effect. The pre-registration is a bias-control device, not a power fix.
The event-level selection bound in `reports/v26/v26_selection_bound.json`
still applies: the prospective week is one event, not fifteen.
