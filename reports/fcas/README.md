# Conditional solar–battery energy + R6 experiment

On the newly evaluated October 1–14 calendar block under synthetic activation stress, point joint MPC earned **AUD 53,692.81**, scenario MPC **AUD 56,988.98**, and value-selected ridge **AUD 54,691.28**. The energy-only point baseline earned **AUD 53,304.90**. These are inventory-adjusted gross operating values under assumed accepted/enabled capacity, not commercial profits.

Validation selected SPO+ checkpoint **`init`**, ridge alpha **10000**, and scenario family **`ecc`** before test replay. The selected SPO+ checkpoint is the unchanged ridge initialization, so `C_joint_spo` exactly equals `A_point`: actual joint weight training ran, but its candidates failed to improve validation. No DFL revenue gain is demonstrated.

## What was executed

Six labeled controllers, two activation cases and two chronological blocks. The new calendar block contains 14 days; November contains seven previously evaluated stress days and is a regression replay. Results are shown separately. `energy_only` uses zero reserve; `rule` uses a causal training-quantile rule; A uses ridge MSE training; B uses forecast-score-selected joint residual scenarios/CVaR; C uses joint SPO+ training and value-selected checkpoint; D selects ridge regularization by validation value. C is not an independent test algorithm after initialization wins. The energy-only runs are also identical across the two activation cases.

## Economic comparison

| Block / controller | No activation (AUD) | Synthetic stress (AUD) | Stress minus none (AUD) |
|---|---:|---:|---:|
| october_fcas_fresh / energy_only | 53,304.90 | 53,304.90 | +0.00 |
| october_fcas_fresh / rule | 46,490.84 | 46,275.56 | -215.28 |
| october_fcas_fresh / A_point | 53,651.02 | 53,692.81 | +41.79 |
| october_fcas_fresh / B_scenario | 57,286.62 | 56,988.98 | -297.64 |
| october_fcas_fresh / C_joint_spo | 53,651.02 | 53,692.81 | +41.79 |
| october_fcas_fresh / D_value_ridge | 54,713.55 | 54,691.28 | -22.27 |
| november_dfl_stress / energy_only | 96,123.23 | 96,123.23 | +0.00 |
| november_dfl_stress / rule | 143,152.17 | 137,763.08 | -5,389.09 |
| november_dfl_stress / A_point | 96,207.49 | 90,690.07 | -5,517.42 |
| november_dfl_stress / B_scenario | 100,564.44 | 94,365.07 | -6,199.38 |
| november_dfl_stress / C_joint_spo | 96,207.49 | 90,690.07 | -5,517.42 |
| november_dfl_stress / D_value_ridge | 87,728.81 | 82,215.51 | -5,513.29 |

### Synthetic-stress cash decomposition

| Block / controller | Capacity cash (AUD) | Activation energy cash (AUD) | Activation (MWh) |
|---|---:|---:|---:|
| october_fcas_fresh / energy_only | 0.00 | 0.00 | 0.0000 |
| october_fcas_fresh / rule | 134.57 | -157.14 | 7.7300 |
| october_fcas_fresh / A_point | 278.18 | 26.53 | 4.8137 |
| october_fcas_fresh / B_scenario | 243.60 | 126.95 | 2.7871 |
| october_fcas_fresh / C_joint_spo | 278.18 | 26.53 | 4.8137 |
| october_fcas_fresh / D_value_ridge | 321.67 | 27.48 | 9.1267 |
| november_dfl_stress / energy_only | 0.00 | 0.00 | 0.0000 |
| november_dfl_stress / rule | 53.98 | 96.47 | 4.5233 |
| november_dfl_stress / A_point | 74.81 | -46.85 | 4.2533 |
| november_dfl_stress / B_scenario | 64.37 | -14.64 | 2.3783 |
| november_dfl_stress / C_joint_spo | 74.81 | -46.85 | 4.2533 |
| november_dfl_stress / D_value_ridge | 52.84 | -31.97 | 3.4878 |

These cash components are included in the net-value table, not added on top. Differences between planners cannot be attributed solely to reserve income: their energy decisions also differ. A compares directly with its own reserve-disabled `energy_only` baseline; B and D do not have a matched reserve-disabled planner in this bounded study.

The difference between cases includes feedback changes to later actions and SOC, not just an activation charge added to the same whole-block schedule. Enabling reserve can earn capacity income while reducing energy-market opportunities. The two blocks have different lengths and exposure histories; do not compare their absolute totals as equal-duration samples.

![Gross operating value by activation case](net_value.png)

## Delivery and accounting

The new MILP reserves both inverter/grid headroom and enough energy for a full 300-second request in the committed interval. This is a conservative engineering envelope, not a claim that R6 mandates five-minute sustain. Reserve is restricted to idle/discharging operation. Actual activation consumes SOC with discharge efficiency; metered energy cash, capacity income and wear are separate. Capacity MW are not multiplied by efficiency or activation. Infeasible commitments raise an error instead of silently reducing paid reserve.

`none` requests zero response. `synthetic_stress` requests full response throughout three consecutive five-minute intervals each noon, plus a six-second ramp and hold through second 60 at 18:00 (57 full-power-equivalent seconds). The exact same requests are used for every controller. These are artificial stress scenarios, not reconstructed historical contingencies. Future activation is not an online observation. Nominal planning/SPO+ assumes zero activation; feedback uses actual post-event SOC.

The 4 MW eligible-capacity ceiling and ideal response are assumptions. This prototype does not reproduce NEMDE offer clearing, registered trapeziums, hardware droop/control dynamics, metering verification, ramped reference trajectories, network constraints, marginal losses, PFR/FPP incentives or recovery charges. The notional solar/battery co-location is hypothetical. No registration, measured FCAS compliance or production-bidder claim follows.

Independent audit passed **24 controller/block/case runs**, **72,576 executed intervals**, **74 unique raw archive hashes** and **12,096 mature-error access records**. It reconstructs dispatch, delivery energy, base/activation/capacity cash, continuous inventory, daily CVaR, selection and prior-test overlap. See [verification](verification.json). Counts include equivalent ablations, not independent statistical replications.

Unit checks cover reserve rejection, repeated full activation near empty SOC, unexpected solar/connection headroom, finite-difference joint SPO+ gradients, train-target mutation and online future-label mutation. Previous V2 numerical results are unchanged and frozen under `v2-decision-focus-baseline`.

Two scenario-MPC intervals report relative MIP gap 1.0. The diagnostic replay reproduces the same idle action and objective 7.31e-17 AUD versus dual bound 0: the relative ratio is large only because the objective is effectively zero. Both replay solves report success. Original absolute bounds were not logged, so the diagnostic is labeled a replay, not reconstructed original telemetry. The saved relative gaps remain unchanged; the audit requires an explained replay for every flagged row. See [solver diagnostics](solver_gap_diagnostics.json).

## A small mechanism, not a new theorem

For a fixed feasible base action and a linear terminal energy mark v, activation changes one-step marked value by `(p - wear - v/eta_discharge) * activation_MWh`. The capacity payment does not change. With a full 20 MWh battery, energy price 0, reserve price 12 AUD/MW/h, terminal mark 80 and a 4 MW action:

| Feasible action | No activation | 57-second-equivalent request |
|---|---:|---:|
| idle | AUD 0.0000 | AUD 0.0000 |
| reserve_4mw | AUD 4.0000 | AUD -1.3967 |

Both actions are physically feasible. A positive capacity payment can rank reserve above idle in the nominal objective and below it after delivery. This is an illustrative single-context counterexample, not a historical revenue estimate or an explanation proven for every controller loss. See [numeric example](activation_counterexample.json).

## What a zero surrogate loss does not guarantee

A second executable example has exact prices and zero fixed-context price SPO+ loss, yet an incorrect solar feasible set loses AUD 71.0088 of realized one-step marked value versus a solar-hindsight action. Both are evaluated at the same actual solar. A fixed-solar price surrogate does not bound regret arising from solar mismatch or the full feedback trajectory. This illustrates a limitation, not a defect in the SPO+ theorem. See [numeric solar-context example](solar_context_counterexample.json).

## Signals, learning and paper direction

![Every evaluation input signal](input_signals.png)

![Training losses](training_loss.png)

The new October calendar block contains two price intervals at or above AUD 1,000/MWh; November contains six. Both reach AUD 20,300/MWh. See [signal summary](signal_summary.csv). These are observed properties of the frozen windows, not criteria used to choose replacement test dates. Solar telemetry is observed production and can already reflect historical curtailment; it is not unconstrained plant availability. Full decompositions, passive-solar incremental value, worst day, empirical daily CVaR and timing are in [metrics.csv](metrics.csv), with daily and per-interval files by block. Forecast scores are saved separately and never used for test reselection. Do not infer that a lower training loss or CRPS must imply higher operating value.

Close prior work already covers reserve DFL, storage SPO+, multi-market RL and activation energy. The possible paper contribution is a controlled failure/mechanism benchmark, subject to broader confirmation. Current one-seed, short-block, linear-model and synthetic-activation evidence is insufficient for a general advantage claim. The [paper research agenda](../../docs/paper/research_agenda.md) defines hypotheses, stronger baselines, nonanticipative recourse ablations, frequency/acceptance validation, locked multi-season data and appropriate uncertainty estimates.

## Reproduce

```bash
PYTHONPATH=src python scripts/download_fcas.py
PYTHONPATH=src python scripts/run_fcas.py
PYTHONPATH=src python scripts/diagnose_fcas_solver.py
python scripts/verify_fcas.py
PYTHONPATH=src python scripts/report_fcas.py
pytest -q
```

Raw archives/processed market CSVs are excluded from Git. The new September/October data use consolidated monthly archives because daily retention no longer covers them. Event-time observations are used; contemporaneous publication vintages are not reconstructed. The November data retain their original daily-archive provenance. Source and input hashes prevent silent cache reuse after numerical changes.

[Frozen protocol](../../docs/fcas_protocol.md) · [Rules and literature review](../../docs/research/fcas_review.md) · [Research agenda](../../docs/paper/research_agenda.md) · [Previous decision-focused experiment](../decision_focus/README.md)
