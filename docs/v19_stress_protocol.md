# V19 stress protocol: spike-reserve carve-out and stress holdouts

**Status:** frozen before the five-seed V19 benchmark, 2026-11-07.
**Predecessor:** V18 at commit `7fa9a4d`.

## 1. Motivation

V18 showed that the V17 Method C advantage over Method A did not replicate on
a fresh calm window. A second V18 diagnostic on the real October 2026 NEM
stress event found a sharper failure: the frozen policies entered the first
spike with **0 MWh**, missed 9–10 of 12 spike intervals above AU$5,000/MWh,
and captured only 28–39% of the perfect-foresight spike revenue.

The NEM evidence and the decision-focused storage literature point to the same
mechanism: spike capture is less about forecasting the exact spike than about
**still having charge when it arrives**. The V19 method therefore adds an
explicit spike-reserve carve-out to the hypograph bid.

## 2. Data

### Real stress development window (not a holdout)

`data/expanded/october_recent/market.csv`, 7-day window starting 8 October
2026 (2,016 intervals). It contains:

- 10 October 2026 07:20, AU$23,200/MWh;
- 12 October 2026 14:20–15:35, AU$23,107/MWh and 10 further intervals above
  AU$5,000/MWh.

This window was used to **develop** the reserve size and the extra spike band.
It is a development stress event, not an untouched holdout.

### Real stress holdout

`data/expanded/inventory_june_2025/market.csv`, 7-day window starting
10 June 2025 (2,016 intervals). It contains the 12 June 2025 NEM wind-drought
event, with a maximum of AU$17,026/MWh and 38 intervals above AU$10,000/MWh.
This period was not used for V19 reserve selection.

### Synthetic stress training set

A block-bootstrap + generalized-Pareto tail simulator fit on the V17 training
period (January + April 2025). One historical day block is sampled with
replacement; with probability 0.35 a 1–12 interval window is replaced by a GPD
tail draw, biased toward the evening peak. Generator seed `20261107`, 56 days,
magnitude scale 1.2.

### Synthetic stress holdout

Three 8-day scenarios generated with seeds `999`, `1000`, `1001`, spike
probability 0.55, magnitude scale 1.5, disjoint from the training simulator
seed. The first day is warm-up and terminal-mark data; the remaining seven days
are scored.

### Calm/development checks

- December 2025 (V17 development week, 2,016 intervals);
- July 2025 (V17 development week, 2,016 intervals);
- November 2026 (V18 untouched calm window, 1,440 intervals).

## 3. Method

### Spike-reserve carve-out

The differentiable QP and the evaluation scenario LP are augmented with:

1. a six-band discharge grid `(85, 150, 350, 1500, 5000, 15000)`, adding a
   AU$5,000/MWh spike band;
2. a per-scenario lower-band energy cap

   \[
   \frac{\Delta t}{\eta_d}\sum_{b:\,p_b<5000}D_{s,b}q_{d,b}
   \le \max(0,E_0-R),
   \]

   where \(R\) is the reserve in MWh;
3. the existing total energy feasibility
   \(\frac{\Delta t}{\eta_d}\sum_b D_{s,b}q_{d,b}\le E_0\).

The lower-price bands cannot consume the reserve; the bands at or above
AU$5,000/MWh can. The reserve is therefore offered only when the market price
reaches a spike band, not sold in normal arbitrage.

### Variants

| Variant | Grid | Reserve |
|---|---|---:|
| `stress_base` | 5-band | 0 |
| `qp_grid6` | 6-band | 0 |
| `qp_reserve4` | 6-band | 4 MWh (20% SOC) |
| `qp_reserve6` | 6-band | 6 MWh (30% SOC) |

All V19 variants use the V18 C1_B0 critic protocol: decision gradient on,
co-state cap on, shared backbone, fixed full target-critic continuation. The
training set is historical January + April 2025 plus the synthetic stress set.
Five seeds: 42–46, 30 epochs.

`qp_grid6` isolates the effect of the extra AU$5,000 band from the reserve
itself. `stress_base` isolates the effect of stress-augmented training from
the reserve.

### Frozen baselines

- V17 Method C (combined grounded loss), seeds 42–46;
- V18 factorial C1_B0 (decision gradient, cap on, shared backbone), seeds
  42–46.

Both use the original five-band grid and no reserve.

## 4. Hypotheses

- **H1.** The reserve increases pre-spike SOC, spike revenue and capture on
  the October 2026 development event.
- **H2.** The extra spike band alone (`qp_grid6`) has a smaller effect than the
  reserve (`qp_reserve4/6`).
- **H3.** The reserve generalizes to the June 2025 real holdout and the
  held-out synthetic stress scenarios.
- **H4.** The reserve costs some calm-period revenue, but the four-window
  aggregate (October stress + December + July + November fresh) improves.

## 5. Falsification

The idea is rejected if any of the following holds:

- the reserve does not improve pre-spike SOC or capture on the real stress
  development event;
- the improvement does not appear on the June 2025 real holdout or the
  synthetic holdout;
- the calm-period revenue loss is larger than the stress gain in the
  four-window aggregate;
- the extra spike band alone explains the entire effect and the reserve adds
  nothing.

## 6. Metrics

- Incremental battery value (AUD) over the passive-solar baseline.
- Spike revenue (AUD) for intervals above AU$5,000/MWh.
- Spike capture ratio versus a perfect-foresight battery LP with the same
  window, battery, and terminal mark.
- State of charge before the first spike interval.
- Number of missed spike intervals (discharge < 0.1 MW).
- Full-equivalent cycles.
- Four-window aggregate incremental value.

## 7. Analysis

All comparisons use paired seeds 42–46 and report the mean, standard
deviation, 95% paired-seed interval, and the number of positive seeds. The
October event is labelled as a development stress event. The June 2025 event
and the synthetic seeds 999–1001 are the stress holdouts.

## 8. Boundaries

- The reserve is a modeling/operational choice, not a learned Bellman object.
- The synthetic stress distribution is not a calibrated probabilistic
  forecast; it is a controllable stress test.
- The real stress events are single episodes; they do not span all NEM
  regions or all types of scarcity.
- No FCAS or Laya/Jev extension is started in V19.
- The V17 and V18 artifacts remain frozen.

---

## 9. Execution note (post-benchmark)

The protocol was executed on 2026-11-07. The October 2026 window was used for
development; the June 2025 event and synthetic seeds 999-1001 were the
holdouts. Results are in `reports/v19_stress_dfl/README.md`.

The June 2025 real holdout confirmed the reserve. The severe synthetic
holdout revealed an unanticipated boundary condition: when the baseline
already enters the spike with charge, the fixed reserve only pays its
opportunity cost. This does not falsify the October/June result; it narrows the
claim to low-SOC severe events and motivates a risk-conditioned reserve.
