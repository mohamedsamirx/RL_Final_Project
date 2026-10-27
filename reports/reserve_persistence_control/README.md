# Reserve-price persistence: a post-hoc causal control

## Material Passport

Completed and independently audited, 2026-10-26. This is a single exploratory control on the **already evaluated** February and June 2025 weeks, motivated by the June forensics. It is not a fresh holdout, selected final method or learned-algorithm contribution.

For each decision t, retain the cached energy and solar forecasts, replace all 72 reserve-price leads with the observed RAISE6SECRRP at **t−1**, and run the original joint optimizer. Initial SOC, asset, six-hour horizon, training-median terminal mark and 4 MW reserve limit are unchanged. Score all 2,016 intervals per week under **zero activation**; capacity is assumed accepted. No future price enters this controller.

| Full week | Control value (AUD) | Versus original joint | Versus energy-only | Reserve capacity cash |
|---|---:|---:|---:|---:|
| February 17–23, 2025 | 10,542.28 | +84.96 | +205.56 | 61.61 |
| June 23–29, 2025 | 221,670.98 | +7,249.12 | +746.56 | 579.61 |

Value includes actual cash and the common linear final-inventory mark, with no learned value added. Positive total value versus energy-only is not identical to capacity income: energy schedules and inventory feedback change too. For example February's capacity income is only AUD 61.61, less than its total AUD 205.56 advantage.

The independent verifier checks 13 source hashes, causal lag alignment, cached energy/solar inputs, first-action solver records, every physical/cash transition, summaries and all **4,032 solver bounds**. The four summary rows compare two actual trajectories against two baselines each; they are not four independent controller runs. See `verification.json`, `summary.csv` and per-window `trajectory.csv` / `solver.csv`.

This control improves both reused zero-call weeks. It still needs fixed independent evaluation and matched activation testing. One cannot infer that persistence is universally better than ridge or that reserve-price accuracy alone controls profit: the [channel-oracle diagnosis](../spike_forensics/README.md) shows the actual reserve path itself can perform worse with the same inaccurate energy forecasts.

```bash
PYTHONPATH=src python scripts/run_reserve_persistence_control.py
PYTHONPATH=src python scripts/verify_reserve_persistence_control.py
```

Existing outputs are protected against overwrite. Inputs come from the frozen inventory-value study. The spec was written before this control's outcomes but after the motivating oracle evidence; this is explicitly post-hoc reuse. There are no activation, NEMDE, hardware or independent-generalization results in this experiment.
