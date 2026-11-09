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

- Candidate pool: the 14 unique ladders in `reports/v27/v27_candidate_returns.json`
  (top-8 discrete + top-8 continuous + consensus from the V26 hand pool,
  deduplicated).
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

Frozen selections on the scalar-normalized independent 2024 block (2024-01,
2024-05, 2024-06 calm, 2024-09, 2024-11, 2024-12, 2025-03, 2025-05):

| Rule | Candidate | Ladder | Frozen test mean |
|---|---|---|---:|
| mean+min (primary) | pool_2 | 4/4/4/0 | 13,194 |
| CVaR | pool_2 | 4/4/4/0 | 13,194 |
| mean-regret | pool_2 | 4/4/4/0 | 13,194 |
| paired mean | pool_2 | 4/4/4/0 | 13,194 |
| mixture-matched | pool_2 | 4/4/4/0 | 13,194 |
| max-regret | pool_4 | 6/2/2/2 | 9,700 |
| paired minimax | pool_11 | 12/8/4/0 | 12,669 |

The 210-ladder monotone grid (independent of the V26 search) selects
**6/6/6/2** at validation score 1.7423, only 0.0102 above 4/4/4/0; its frozen
test mean is 12,942 (+1,269 vs the scalar), 252 below 4/4/4/0. The exact
ladder is a near-tie; the grid is a robustness check, not a replacement for the
primary.

Frozen selections on the (not independent) clean-six block:

| Rule | Candidate | Ladder | Frozen test mean |
|---|---|---|---:|
| normalized paired minimax | pool_3 | 6/4/2/0 | 13,105 |
| raw mean+min | pool_0 | 2/2/1/0 | 11,215 |

The protocols **disagree**. The three-event block selects the mild 2/2/1/0
(mean+min) or the near-duplicate 6/2/2/2 (paired minimax); the clean-six block
selects 6/4/2/0; the independent 2024 block selects 4/4/4/0. The December 2026
window is the first window that can discriminate among them. The primary
protocol is the independent-block normalized mean+min because its events
predate both the V26 hand-value tuning and the V26 shield validation, and
because its test ranking is the strongest of the three (Spearman rho = 0.565; naive p = 0.035; event bootstrap positive in 82%). **The choice of primary among the three protocols uses the reused
test panel.** The December window therefore tests the frozen protocol; it does
not validate the choice of primary. The 210-ladder grid is the candidate-pool
robustness check.

## Frozen primary protocol

For validation event \(i=1,\dots,8\) and candidate ladder \(\ell\), let
\(G(\ell,i)\) be the incremental battery revenue and \(S_i\) the tuned
scalar's revenue on the same event. Define the normalized return
\(r(\ell,i)=G(\ell,i)/S_i\) and the score

\[
\mathrm{SN\text{-}MM}(\ell)=\frac{1}{8}\sum_{i=1}^{8} r(\ell,i)
+0.25\min_{i=1,\dots,8} r(\ell,i).
\]

The selected ladder is \(\arg\max_\ell \mathrm{SN\text{-}MM}(\ell)\):
**4/4/4/0** at thresholds 350/1500/5000/15000 AUD/MWh. The eight events are
2024-01-21 (long moderate), 2024-05-08 (long high-opportunity), 2024-06-03..10
(calm), 2024-09-29 (single 15k), 2024-11-27 (long), 2024-12-06 (short cluster),
2025-03-15 (clustered), and 2025-05-13 (long). The event list and the 14-ladder
pool are frozen in `v27_frozen_selections.json`. The scalar is the tuned R=16
hand-value controller with base 110 and scarcity 40.

## V28 addendum: ten-event block and normalization secondaries

Frozen on the same date, before the December 2026 window exists. The primary
protocol remains the eight-event 4/4/4/0 rule. The addendum adds two secondary
protocols:

| Protocol | Validation block | Normalization | Selected ladder | Frozen test mean |
|---|---|---|---|---:|
| ten-event ratio | 2024-01, 02, 05, 06, 08, 09, 11, 12; 2025-03, 05 | G/S | 4/4/4/0 | 13,194 |
| ten-event gain-median | same | (G-S)/median(S) | 12/8/4/0 | 12,669 |

The ten-event block raises the rank correlation to 0.824 and the bootstrap
selection frequency of 4/4/4/0 to 53.7% (8/10 leave-one-out). The gain-median
normalization selects 12/8/4/0 (+996). Both are protective; they are distinct
policies. The DASS event-selection prototype did not beat random/chronological
coverage designs, so it is not a frozen controller.

These are secondaries, not a revision of the primary. The December window can
discriminate between 4/4/4/0 and 12/8/4/0.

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
7. The six three-event selection-rule ladders.
8. The independent-block primary protocol (4/4/4/0), the clean-six secondary
   protocol (6/4/2/0), and the 210-grid robustness protocol (6/6/6/2).

## Acquisition

`scripts/v27_future_window.py` checks the AEMO daily archive for
`PUBLIC_DISPATCHIS_20261201.zip` through `20261207.zip` and the matching SCADA
files. If they exist, it builds a temporary window, records URLs/bytes/SHA256,
runs the frozen controllers, and writes `v27_future_window_results.json`. If
they do not exist, it exits with `status: not_yet_available` and does not
evaluate anything.

## V29 boundary conditions

The December 2026 window evaluates the **20 MWh, 5 MW NSW1** protocol. V29
showed that the result does not transfer mechanically: at 10 MWh the selected
ladder loses 3,489 AUD/event versus the scalar, at 40 MWh mild is best, and on
SA1 every NSW1 ladder loses to the scalar. The prospective test is therefore a
test of the 4-hour NSW1 protection class, not a universal storage or regional
claim.

## Bound on the claim

A single 7-day window, even genuinely prospective, cannot certify a 1,432 AUD
event effect. The pre-registration is a bias-control device, not a power fix.
The event-level selection bound in `reports/v26/v26_selection_bound.json`
still applies: the prospective week is one event, not fifteen.
