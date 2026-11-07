# V20 protocol: corrected stress accounting and adaptive reserve

**Status:** frozen before the V20 accounting audit and reserve study, 2026-11-07.
**Predecessor:** V19 at commit `dcfe897`.

## 1. Why V20 starts with accounting, not a new model

The V19 audit found that the reported spike-capture ratio divided **hybrid
plant revenue** (solar plus battery, after curtailment) by a **battery-only
perfect-foresight oracle**. That is not a like-for-like ratio. V19 also
silently converted physically infeasible executions into zero-reward intervals.

V20 fixes both before evaluating any adaptive reserve.

## 2. Corrected metrics

For the set of spike intervals \(S=\{t:p_t\ge 5000\}\), V20 reports:

### Battery discharge capture

\[
\mathrm{Capture}_{\text{battery}}
=
\frac{\sum_{t\in S}(p_t-c_{\deg})d_t\Delta t}
{\sum_{t\in S}(p_t-c_{\deg})d_t^{\text{oracle}}\Delta t}.
\]

The numerator and denominator are both battery-only discharge revenue.

### Hybrid incremental spike revenue

\[
\Delta R_{\text{hybrid,spike}}
=
\sum_{t\in S}\left[
r_t^{\text{policy}}
-
p_t\min(s_t,P_{\text{conn}})\Delta t
\right].
\]

The passive-solar baseline is the same solar resource with no battery. The
policy reward comes from `execute_joint`, so it includes solar curtailment and
connection-limit effects.

### Hybrid oracle

The battery-only oracle schedule is replayed through the same `execute_joint`
physics, connection limit and curtailment rule as the policy. The resulting
hybrid oracle gives a matching-constraints hybrid benchmark. Its incremental
spike revenue is compared with the policy's hybrid incremental spike revenue.

### Infeasibility audit

Every rejected execution is recorded with timestamp, price, energy, attempted
charge/discharge, reason and attempted revenue. The report includes:

- number of infeasible intervals;
- number of infeasible spike intervals;
- reasons;
- total attempted revenue affected;
- infeasibilities in the hybrid oracle.

No benchmark may silently turn a rejected bid into a zero-reward interval.

## 3. Fixed-reserve grid

On the frozen six-band `qp_grid6` critic (five seeds), evaluate reserve
\(R\in\{0,2,4,6,8\}\) MWh as a test-time overlay. For each reserve, report:

- October 2026 and June 2025 incremental value and battery capture;
- December 2025, July 2025 and November 2026 fresh incremental value;
- stress gain (October + June), calm cost (December + July + November), and
  five-window mean;
- pre-spike SOC, missed spike intervals, cycles;
- infeasibility counts.

## 4. Causal adaptive-reserve baselines

All rules use only current SOC, lagged prices, lagged solar and the interval
timestamp. No future prices are used.

| Rule | Logic |
|---|---|
| `soc_scaled` | \(R=0.6(1-E/E_{\max})E_{\max}\), capped at 6 MWh |
| `volatility` | 4 MWh when trailing 12-interval price std > 25 or max > 250 AUD/MWh |
| `evening` | 4 MWh in 06:00–09:00 and 16:00–21:00 |
| `risk_score` | sigmoid risk from evening, trailing price, volatility, low solar and SOC scarcity; \(R=6\sigma(\cdot)\) |
| `spike_guard` | 4 MWh when recent 36-interval max ≥ 1,000 and the lagged price < 500 AUD/MWh |

`spike_guard` is a battery-matched version of the earlier SPI Spike Guard
logic. The full SPI meta-selector uses a different battery (10 MW / 15 MW
connection / 1 AUD wear) and is retained as a separate reference, not a
like-for-like revenue comparison.

## 5. Hypotheses

- **H1 (accounting).** Corrected battery capture is lower than the V19 hybrid
  ratio for the policy models, but the reserve effect remains large and
  statistically consistent.
- **H2 (fixed grid).** Stress gain increases with the reserve, while calm cost
  also increases; the fixed grid exposes the trade-off.
- **H3 (adaptive).** At least one causal adaptive rule preserves most of the
  fixed-reserve stress gain at a lower calm cost.
- **H4 (Spike Guard).** The battery-matched Spike Guard improves stress
  outcomes relative to no reserve, but is not necessarily better than the
  best fixed or adaptive reserve.

## 6. Falsification

The adaptive-reserve idea is rejected if:

- no causal rule beats the fixed 4/6 MWh reserve on the stress-gain versus
  calm-cost trade-off;
- the adaptive rules only win by using future information (they do not);
- the corrected accounting removes the reserve revenue advantage;
- any policy has material hidden infeasibilities.

## 7. Data provenance

The expanded market CSVs are intentionally gitignored. V20 commits:

- `reports/v20_data_provenance.json`: SHA256, row counts, timestamps, source
  manifests and acquisition instructions for the October 2026, June 2025 and
  November 2026 windows;
- `scripts/build_v20_data_provenance.py` and `scripts/verify_v20_data.py`.

The verifier must pass before the V20 results are reported.

## 8. Boundaries

- The adaptive rules are hand-designed baselines, not a learned policy.
- The October event remains a development stress event; June and synthetic
  seeds are the stress holdouts.
- The five-window mean is not an annual expected return.
- No FCAS or Laya/Jev extension is started in V20.

---

## 9. Execution note (post-study)

The protocol was executed on 2026-11-07. Key results:

- **Corrected October battery capture:** V17 C 20.9%, V18 C1_B0 25.8%,
  six-band R=0 29.4%, R=4 93.1%, R=6 100%. The old V19 hybrid ratio was
  32.7/36.7/39.7/94.0/100%; the correction mainly lowers the baseline ratios.
- **Corrected June battery capture:** 0.7/0.9/2.6/33.6/43.8%. Hybrid capture
  is essentially identical because solar is near zero during the evening
  spike.
- **Infeasibility audit:** 0 infeasible policy intervals across ten reserve
  policies plus the MLP selector, five seeds and five windows; the hybrid
  oracle also had 0.
- **Fixed grid:** stress gain rises from 38,458 AUD at R=0 to 167,246 AUD at
  R=8; the calm revenue sacrificed rises from 0 to 8,109 AUD. R=6 is the
  lower-cost compromise (151,325 AUD stress gain, 5,507 AUD calm cost); R=8
  has the highest five-window mean (40,511 AUD).
- **Adaptive rules:** no tested causal rule beats the fixed 6-8 MWh frontier.
  The best adaptive rule (`risk_score`) reaches 132,260 AUD stress gain at
  3,516 AUD calm cost, close to fixed R=4 but below fixed R=6/8. `soc_scaled`
  collapses to fixed R=6. `volatility`, `evening` and the battery-matched
  Spike Guard are dominated by the fixed frontier.
- **Spike Guard comparison:** the battery-matched guard adds only 48 AUD of
  stress gain over R=0, at a 528 AUD calm cost. The earlier SPI Spike Guard
  used a different battery (10 MW / 15 MW connection / 1 AUD wear), so its
  published December 2025 result is a separate reference, not a like-for-like
  comparison.
- **MLP selector:** trained on synthetic stress rollouts; validation accuracy
  27%. It improves over R=0 (51,663 AUD stress gain, 19,048 AUD five-window
  mean) but under-reserves and is far below fixed R=4/6/8.

The adaptive-reserve hypothesis is **not supported** by the tested causal
rules. The fixed 6-8 MWh reserve remains the robust baseline. The next step is
a better risk-conditioned selector with calibrated uncertainty and more
representative stress labels, not a more complex architecture.
