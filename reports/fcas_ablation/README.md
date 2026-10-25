# V3: what is the incremental value of allowing FCAS?

This matched ablation holds each controller, trained weights, forecasting, risk penalty and selected hyperparameters fixed and changes only its reserve limit from 4 MW to zero. These are post-review replays of known October/November periods, not new generalization evidence. Original enabled runs are preserved unchanged.

**Matched attribution finding:** scenario MPC's higher October total value is not evidence of a positive FCAS contribution. Under synthetic activation, its own reserve-enabled value is AUD 161.91 below its own energy-only value. Point MPC gains AUD 387.91.

| Block / controller | FCAS contribution, no activation | FCAS contribution, synthetic stress |
|---|---:|---:|
| october_fcas_fresh / rule | AUD +2,099.11 | AUD +1,883.83 |
| october_fcas_fresh / A_point | AUD +346.12 | AUD +387.91 |
| october_fcas_fresh / B_scenario | AUD +135.74 | AUD -161.91 |
| october_fcas_fresh / C_joint_spo | AUD +346.12 | AUD +387.91 |
| october_fcas_fresh / D_value_ridge | AUD -248.51 | AUD -270.79 |
| november_dfl_stress / rule | AUD +702.12 | AUD -4,686.97 |
| november_dfl_stress / A_point | AUD +84.26 | AUD -5,433.16 |
| november_dfl_stress / B_scenario | AUD +61.62 | AUD -6,137.76 |
| november_dfl_stress / C_joint_spo | AUD +84.26 | AUD -5,433.16 |
| november_dfl_stress / D_value_ridge | AUD +78.90 | AUD -5,434.39 |

The October scenario controller earns AUD 57,150.88 without reserve and AUD 56,988.98 with reserve under synthetic stress. Comparing it with the different point controller's AUD 53,304.90 energy-only result would mix planner and reserve effects.

![Matched reserve contribution](matched_reserve_value.png)

## Factorial result

Scenario-minus-point differences in reserve contribution are negative on both blocks. Synthetic stress makes that difference another AUD 339.43 worse in October and AUD 681.96 worse in November relative to no activation. Thus this configured experiment does not support a claim that scenario planning gains a larger relative benefit from reserve participation under the chosen stress protocol. The scenario forecast models price/solar uncertainty, not a learned activation distribution. The point-versus-scenario factor compares configured pipelines: scenario centering and CVaR also differ, so it does not isolate the effect of probabilistic information alone. No significance or real-market contingency-rate inference is made.

## Value decomposition and interpretation

Reserve income is not incremental FCAS value. The exact decomposition is change in base energy cash + change in capacity cash + change in activation energy cash − change in wear + change in terminal inventory value. [value_decomposition.csv](value_decomposition.csv) verifies this identity for every pair. The rule controller's effect can include additional forced solar curtailment, so even its positive difference is not solely capacity income. These are gross conditional operating values, not commercial profits.

Enabling reserve enlarges the model's feasible decision set, but a forecast-based receding-horizon controller can still lose realized value. Ex ante optimization under forecasts does not guarantee an ex post improvement under actual prices/solar and unmodeled requests.

## Verification and reuse

Independent audit passes 6 new reserve-disabled block runs and 18,144 new executed intervals, with 20 matched method/case pairs. A already had a matched disabled baseline. C selected its unchanged initialization and equals A. Reserve-disabled outcomes are invariant to activation when r=0, so duplicate cells are reused explicitly and do not inflate new-run counts.

All baseline source/result hashes remain unchanged. See [verification](verification.json), [pair table](matched_comparison.csv), [factorial effects](verified_factorial_effects.csv) and the [frozen protocol](../../docs/v3_protocol.md). This intervention retains the original joint-trained C: it does not compare retraining C separately for each market task.

## Reproduce

```bash
PYTHONPATH=src python scripts/run_fcas_ablation.py
python scripts/verify_fcas_ablation.py
python scripts/report_v3.py
```

Separate V3 work: [clean reproducibility](../v3_reproducibility/README.md), [multi-seed optimization diagnostic](../spo_optimization/README.md), and [locked confirmatory dates](../../configs/confirmatory_lock.json). The confirmatory study is locked but not claimed executed by this report.
