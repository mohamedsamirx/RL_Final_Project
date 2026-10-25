# Decision-focused learning: V2 comparison

Actual horizonwise SPO+ training is implemented and evaluated. This is supervised decision-focused learning through a MILP oracle, not direct reinforcement learning.

On the 28 March/June calendar days, point MPC earned **AUD 123,592.65**, score-selected scenario MPC **AUD 122,579.15**, and decision-selected SPO+ **AUD 107,704.33**. SPO+ changed value by **AUD -15,888.32** versus point MPC. These two short calendar blocks do not establish annual profitability or statistical significance.

The seven November stress days are reported separately. Their prices appeared in an earlier study training history; they are a regression stress test, not pristine unseen market data. No November test labels entered these new models or validation selection.

## Matched comparison

All amounts below are AUD net value: realized energy cash less degradation, plus the change in stored energy valued at the same training-only median price. Each block starts at 10 MWh; inventory continues across days. All online forecast prices share the same -1,000 to 20,300 AUD/MWh support. No FCAS revenue or activation is included.

| Controller | November stress, 7 days | March, 14 days | June, 14 days | Calendar total, 28 days |
|---|---:|---:|---:|---:|
| rule | 149,608.87 | 48,312.51 | 77,638.29 | 125,950.80 |
| A_mse_point | 96,123.23 | 38,632.21 | 84,960.44 | 123,592.65 |
| B_score_scenario | 100,502.82 | 32,940.72 | 89,638.43 | 122,579.15 |
| C_spo_decision | 58,431.87 | 39,399.49 | 68,304.84 | 107,704.33 |
| D_ridge_decision | 87,649.91 | 47,237.19 | 84,991.06 | 132,228.25 |
| oracle | 189,281.12 | 66,985.05 | 107,004.16 | 173,989.20 |

`rule` is a validation-tuned quantile rule, A is ridge point MPC, B is forecast-score-selected ECC scenario MPC with CVaR weight 0.25, C is SPO+ price training plus value-based checkpoint selection, D is ridge regularization selected by validation value. Oracle uses realized future prices and solar and is an unattainable upper bound.

Validation selected `lr1_epoch1` by value and `init` by price MSE from the same seven checkpoints. The latter is exactly the original ridge initialization; its `C_spo_forecast` dispatch equals A and is an ablation, not another independent algorithm. D selected ridge alpha 10000. All choices were frozen on November validation before any new test replay and applied globally; local weights use each block's training period only.

The surrogate learns prices against training-only horizonwise optimal decisions at rotating energy contexts. Its training solar context is a common forecast; it does not differentiate through full closed-loop trajectories. Better surrogate fit or validation value need not transfer to rare price spikes. The November and calendar outcomes must both be considered; no test-based retuning was performed.

![Net value comparison](net_value.png)

![Validation checkpoint selection](checkpoint_selection.png)

![Training surrogate loss](training_loss.png)

## Evidence and limitations

Independent audit passed 21 controller/block runs and 70,560 executed intervals, with 240 unique raw archive hashes. It checks source fingerprints, training-target boundaries, selection, physical limits, inventory continuity, cash/terminal accounting, scenario error maturity and the oracle bound. See [verification.json](verification.json).

The March 10 daily archives omit 21 price intervals and 20 solar intervals. Exact values were recovered from AEMO consolidated monthly archives after verifying overlapping observations match; no interpolation was used. Manifests and repair CSVs record the sources. These archives establish event-time values, not contemporaneous publication vintages. Operational availability of previous-interval observations is assumed.

The rule can outperform learned controllers, and incremental battery value can be negative even when combined solar-plus-battery net value is positive. Inspect [metrics.csv](metrics.csv) for passive-solar value, incremental value, worst day, daily CVaR and computational timing; these are sample descriptions, not risk guarantees. Prior V1 negative results remain preserved under Git tag `v1-research-baseline`.

## Reproduce

```bash
PYTHONPATH=src python scripts/download_decision_focus.py
PYTHONPATH=src python scripts/run_decision_focus.py
python scripts/verify_decision_focus.py
python scripts/report_decision_focus.py
pytest -q
```

The runner resumes saved checkpoints and completed controllers. Start a separate output directory or archive existing outputs before changing configuration; source fingerprints guard incompatible caches. Raw ZIPs and processed market CSVs are ignored by Git and must be downloaded for replay.

[Frozen protocol](../../docs/decision_focus_protocol.md) · [SPO+ derivation and primary sources](../../docs/research/decision_focus_review.md) · [FCAS next milestone contract](../../docs/fcas_next_milestone.md) · [User V2 review](../../GPT_Notes/v2.md)

Next: validate a period-appropriate FCAS service, activation and settlement model before joint energy/reserve learning. The website remains a later presentation task.
