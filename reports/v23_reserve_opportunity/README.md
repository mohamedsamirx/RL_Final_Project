# V23: does per-state adaptive reserve have value?

**Question.** For a collection of states, does the best reserve vary enough
across states to justify learning a causal per-state selector, or does a single
reserve explain most of the value?

**Answer (12 h).** In this scalar reserve class, most of the hindsight
opportunity is explained by choosing a better fixed reserve **for the window**,
not by switching reserve **within the window**. The causal selector does not
capture the residual opportunity.

## 1. Design

- **States:** 147 sampled states from the five windows, using
  the SOC from a frozen R=6 trajectory.
- **Candidates:** R = 0, 2, 4, 6, 8 MWh.
- **Rollout:** 12 h (144 five-minute
  intervals). The reserve is held fixed for the rollout; the bid is replanned
  every interval with the learned critic and the existing scenario LP.
- **Identical future:** every candidate sees the same actual future
  prices/solar/reserve activation, so differences are paired by state.
- **Terminal value:** leftover energy is marked at the window's causal terminal
  mark.
- **Evaluation:** leave-one-window-out. The fixed reserve is selected on the
  four training windows; the reported value is on the held-out window.
- **Causal selector:** RandomForest regressors for each reserve, using only
  causal features (lagged prices/solar, time encodings, trailing statistics,
  and initial SOC).

The future path is used only for evaluation. The policy and selector do not see
future prices.

## 2. Window-level results

| Test window | Train-selected R | Fixed | Hindsight | Total opportunity | Best fixed on test | Window-level gap | Per-state switching | Causal | Capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct 2026 | R=8 | 23,590 | 24,030 | 440 | 23,686 | 96 | 344 | 23,690 | +0.23 |
| Jun 2025 | R=6 | 16,953 | 18,094 | 1,141 | 17,606 | 653 | 488 | 14,545 | -2.11 |
| Dec 2025 | R=8 | 5,522 | 5,810 | 287 | 5,778 | 256 | 32 | 5,555 | +0.12 |
| Jul 2025 | R=8 | 1,344 | 1,470 | 125 | 1,465 | 121 | 4 | 1,371 | +0.21 |
| Nov 2026 | R=8 | 1,399 | 1,426 | 27 | 1,399 | -0 | 27 | 1,368 | -1.14 |

Mean total opportunity: **404 AUD**.
Mean window-level gap: **225 AUD**.
Mean per-state switching: **179 AUD**.
Mean causal capture: **-0.54**.

![Decomposition](fig_v23_decomposition.png)

![Best reserve](fig_v23_best_reserve.png)

![State switching](fig_v23_state_switching.png)

## 3. What this means

Hindsight-best reserve frequency:

| Reserve | States |
|---|---:|
| R=0 | 102 |
| R=2 | 7 |
| R=4 | 3 |
| R=6 | 17 |
| R=8 | 18 |

The best reserve is usually R=0 because most 12 h states do not contain a
valuable spike, and holding reserve costs ordinary revenue. The high-reserve
states are a minority, but they dominate the stress-window mean.

The decomposition is the key result:

- **Window-level selection:** choosing a better fixed reserve for the held-out
  window accounts for about **225 AUD** of the
  **404 AUD** total opportunity.
- **Per-state switching:** after allowing the best fixed reserve for the
  window, only about **179 AUD** remains. Most of that is
  concentrated in a few June/October states.
- **Causal selector:** the RandomForest selector does not capture the residual.
  It is positive on Oct/Dec/Jul, but strongly negative on June and November.
  On June it never selects R=8 and chooses R=0 or R=2 on 20 of 28 states; it
  under-reserves most of the window. The deeper issue is that lagged prices and
  SOC do not reveal whether a future spike will arrive, so a one-step-like
  feature set cannot separate the few high-value R=0 states from the many
  ordinary ones.

This is a **negative result for per-state adaptive reserve learning in this
scalar class and horizon**. It does not prove adaptive reserves are impossible.
It says that, within this state set, a regime-level fixed reserve or a richer
structural shield is the higher-value direction. That is consistent with the
V22 PCIS result: changing *which price region can access inventory* is more
promising than re-choosing one scalar reserve every interval.

## 4. Decision on V24

The audit's decision rule was explicit: if the hindsight-best reserve barely
improves on the best fixed reserve, further adaptive-reserve learning has little
potential. The 12 h and 24 h results both point that way. The residual
per-state switching is small and the causal selector does not capture it
reliably. **We therefore do not invest in a larger CRIC/Laya model yet.** The
next useful test is a richer action class (the V22 PCIS shield or a continuous
reserve), not another scalar-reserve classifier.

## 5. Limits

- The rollout uses the actual future path for evaluation; only the policy and
  selector are causal.
- The reserve is held fixed for 12 h; a shorter commitment or a different
  continuation policy could change the switching value.
- Only one learned-critic seed and 147 states are used.
- The candidate class is scalar reserves 0–8 MWh; PCIS or a continuous reserve
  could have a larger opportunity.
- The five windows are selected, not an annual sample.
- The RandomForest is a small baseline, not a tuned long-horizon RL method.

## 5. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v23_reserve_opportunity.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v23.py
```

The 24-hour variant uses:

```bash
V23_HORIZON=288 V23_STATES=20 V23_OUT=reports/v23_reserve_opportunity_h24 \
  PYTHONPATH=src:scripts python scripts/v23_reserve_opportunity.py --workers 3
```


### 24-hour robustness check

The same paired-future exercise at 24 h uses 97 states and
24 h:

| Test window | Fixed R | Fixed | Hindsight | Opportunity | Best test fixed | Window gap | State switching | Causal | Capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct 2026 | R=8 | 37,848 | 38,318 | 470 | 37,986 | 138 | 332 | 37,909 | +0.13 |
| Jun 2025 | R=6 | 29,012 | 32,270 | 3,259 | 32,098 | 3,087 | 172 | 29,016 | +0.00 |
| Dec 2025 | R=8 | 6,889 | 7,347 | 457 | 7,337 | 448 | 10 | 7,196 | +0.67 |
| Jul 2025 | R=8 | 2,376 | 2,751 | 375 | 2,746 | 370 | 6 | 2,467 | +0.24 |
| Nov 2026 | R=8 | 2,978 | 2,990 | 12 | 2,978 | 0 | 12 | 2,967 | -0.88 |

Mean total opportunity: **915 AUD**;
mean window-level gap: **808 AUD**;
mean per-state switching: **106 AUD**;
mean causal capture: **+0.03**.

At 24 h the best reserve is still R=0 in
51
of 97 states. The absolute opportunity grows, but the
decomposition is unchanged: window-level fixed selection explains almost all of
it, and per-state switching remains small.

