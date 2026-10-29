# Full-week signed advantage accounting

**Result:** short-horizon signed comparisons can misrepresent the sign and size of weekly value differences on the evaluated policies' own visited states. Full-week reference-policy advantages reconcile all 27 trajectories. This is a retrospective diagnosis on reused July 2025 data, not a superior learner or independent confirmation.

## Main results

Each entry is the equal mean over **all three learner seeds and all three saved IID activation paths** within that family. This differs from the earlier median-of-seed-means promotion statistic; the old failed gate is unchanged. Values are AUD differences from the fixed joint-MPC reference, with the same training-based terminal inventory mark.

| Policy family | H=1 signed sum | H=12 signed sum | H=24 signed sum | Full-week sum = actual weekly difference | H24 omitted continuation correction |
|---|---:|---:|---:|---:|---:|
| Old FQI | +430.21 | +200.25 | +70.67 | **−2.61** | −73.28 |
| Advantage FQI | +436.09 | +81.55 | +60.69 | **−15.70** | −76.39 |
| Q24 ranker | −0.17 | +0.68 | +10.82 | **+0.13** | −10.68 |

H=24 is two hours at five-minute resolution. The shorter sums are counterfactual signed action comparisons, **not deployable strategy returns** and not identical to earlier branch-averaged training labels. We condition on the actual current request and saved future activation path. The comparison changes the remaining continuation horizon while holding base-policy behavior and accounting fixed.

![Horizon reconciliation](horizon_reconciliation.png)

The ranker's mean positive full-week contribution is +35.29 and mean negative contribution is −35.16, leaving +0.13. Their near cancellation is descriptive; neither gross total represents independently recoverable profit. Old FQI has +440.54 versus −443.15. A histogram of positive local opportunity alone would conceal this cancellation.

Seed-mean weekly differences preserve the substantial fitting variability:

| Family | Seed42 | Seed43 | Seed44 | Median seed mean |
|---|---:|---:|---:|---:|
| Old FQI | −119.07 | −19.55 | +130.78 | −19.55 |
| Advantage FQI | −70.14 | −65.79 | +88.84 | −65.79 |
| Q24 ranker | +25.02 | −27.68 | +3.05 | +3.05 |

Among intervals with at least 24 steps remaining, |full signed advantage| > 1 AUD and non-tied H24 comparison, opposite signs occur in **71/655 (10.84%)** for FQI, **72/630 (11.43%)** for advantage FQI and **14/80 (17.50%)** for the ranker. These are repeated seed/path interval counts, not independent market events or inferential sample sizes. The proportion does not establish that the ranker is statistically worse: the selected material states and denominators differ.

![Material signed comparisons](advantage_signs.png)

## Definition and implementation

[Protocol](../../docs/signed_advantage_protocol.md) and [research motivation](../../docs/research/deep_review_2026_10_29/README.md). At each actual learned-policy state, define shaped stage reward u as cash minus passive solar cash plus 96.92 AUD/MWh times SOC change. Evaluate remaining-week joint-MPC value V on the same realized path. Then A=u+V_next−V_current. Summing along each policy trajectory telescopes to its weekly value minus joint's weekly value from the same initial state, with V=0 at the common week end.

The original July solver bank is the sole planning-cache seed. Cache keys retain exact SOC float.hex, time, reserve limit and forecast variant; graph keys additionally distinguish activation path. The original cached actions resolve solver ties at known states; new states use the same MPC configuration. No alternate learner bank was merged. The simulator still uses causal issued forecasts to choose every reference action. Future realized values are used only to score the counterfactual continuation.

The run processed **54,432 policy intervals**, built **16,749 unique base-policy suffix nodes**, and needed **4,813 new MPC solves**. All 27 trajectories completed; the predeclared resource cap was not reached. No model was fitted or selected, and no August 2025 data were acquired.

## Verification and provenance

- [Frozen specification](spec.json), [execution lock](execution_lock.json), [completion](COMPLETE.json), [run state](run_state.json).
- [Separate arithmetic verification](verification.json) reconstructs graph rewards and physical feasibility from raw signals and controls, validates SOC/path/time graph edges and Bellman values, independently rebuilds truncated prefixes, replays every saved policy trajectory, and checks all weekly identities and summary sign counts.
- Maximum weekly reconciliation error: **4.94e−11 AUD**. Maximum graph reward error: 1.71e−13 AUD; maximum graph SOC error: 1.78e−15 MWh.
- [Supplementary verification](supplementary_verification.json) checks the saved reference trajectories, every newly issued forecast against the frozen forecast array, solver statuses and summary totals. New solves have maximum relative gap 9.98e−7 and maximum absolute objective gap 0.00250 AUD. “Full value” means the complete return of this fixed numerical reference controller, **not exact optimal battery value**.
- The initial audit rejected a solar signal difference of 3.55e−15 MW from existing serialization/computation precision. The [audit amendment](audit_amendment.json) changes only raw-signal equality tolerance from zero to 1e−12, preserves the [original frozen verifier](verify_signed_advantage_frozen.py), and checks both source versions. No run result, protocol or financial tolerance was changed. The completion hash status describes the source at run completion; the amendment records the later verifier revision explicitly.
- Full project suite: **152 passed**, including a two-step fixture where short advantage is +2 but full advantage is −3, exact-key/path isolation, horizon clipping, inventory marking and a 2,500-step iterative graph.

This is a separate arithmetic implementation in the same project, not independent data or an independent scientific replication. It evaluates the saved policy action traces; it does not refit learners or independently rerun their action-selection predictions, which belong to the earlier study audits. The graph/solver CSVs preserve all evaluated counterfactuals. Per-trajectory CSVs preserve every action comparison. [summary.csv](summary.csv) and [aggregate.json](aggregate.json) give all numerical summaries. Figures are available as 300-dpi PNG and PDF.

Reproduce verification and figures without re-solving:

```bash
PYTHONPATH=src python scripts/verify_signed_advantage.py
PYTHONPATH=src python scripts/audit_signed_inputs.py
PYTHONPATH=src python scripts/summarize_signed_advantage.py
PYTHONPATH=src python -m pytest -q
```

The run script intentionally refuses to overwrite an existing report directory. Re-solving requires a separate output location and a new execution lock. Do not delete the evidence to rerun in place.

## Scientific boundary and next decision

The telescope is established policy-evaluation mathematics; it is not a new theorem. The new evidence is the size, sign reversals and cancellation of short versus full continuation on these particular trajectories. It strengthens the objective/continuation mismatch diagnosis and corrects the assumption that a lower local score should predict a better episode. It does not uniquely assign failure to the terminal mark, establish that full-horizon training will generalize, or show a profitable causal alternative.

Only one reused market week is involved; seeds and synthetic activation paths cannot create independent market histories. Price-taking energy/R6 settlement and dispatched solar remain modeling limitations. No market-clearing feedback, true available solar, emissions claim or production bidding claim is added.

Next, prepare and lock an eligible multi-block mechanism replication using the [confirmation design](../../docs/research/deep_review_2026_10_29/confirmation_design.md), before another selector architecture or training run. Preserve the failed ranker promotion decision. August 2025 stays sealed.
