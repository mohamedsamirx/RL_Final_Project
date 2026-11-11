# V43: causal dynamic cap — a negative economic result

**Status:** completed causal experiment. Five state/trailing-price cap rules were
evaluated on the reused V27 panel. None beats the scalar reserve on average.
This is a negative result for heuristic dynamic caps, not for the V42.1
minimal-shield synthesis.

## 1. Rules

At each 5-minute interval the cap is chosen from trailing prices and current
SOC only:

\[
\text{cap}_t=\operatorname{clip}\left(
a+b\,\mathrm{SOC}_t+c\,\text{spike fraction}_{t-24h}
+d\,\text{volatility}_{t-24h},\ 0.05,\ 0.40
\right)\ \text{MWh}.
\]

| Rule | Formula |
|---|---|
| `dyn_soc` | \(0.05+0.20\,\mathrm{SOC}\) |
| `dyn_spike` | \(0.20-0.15\min(1,10\,\text{spike fraction})\) |
| `dyn_soc_spike` | \(0.05+0.20\,\mathrm{SOC}-0.10\min(1,10\,\text{spike fraction})\) |
| `dyn_vol` | \(0.05+0.10\min(1,\text{vol}/50)\) |
| `dyn_soc_vol` | \(0.05+0.20\,\mathrm{SOC}-0.05\min(1,\text{vol}/50)\) |

All use only data available at \(t\). No future prices or future SOC.

## 2. Results

| Controller | Mean AUD/event | Min | Mean gain vs scalar | Wins |
|---|---:|---:|---:|---:|
| scalar R=16 | **96,032** | 2,355 | — | — |
| `dyn_soc_vol` | 63,795 | 7,941 | −32,236 | 1 |
| `dyn_soc_spike` | 52,701 | 8,960 | −43,330 | 2 |
| `dyn_soc` | 51,752 | 8,960 | −44,279 | 2 |
| `dyn_vol` | 43,282 | 8,977 | −52,749 | 1 |
| `dyn_spike` | 33,548 | 4,661 | −62,484 | 2 |
| fixed cap 0.05 | 80,933 | 5,744 | −15,099 | 2 |
| fixed 4/4/4/0 | 51,050 | 8,631 | −44,982 | 2 |

Every dynamic rule loses on the long events. The best rule (`dyn_soc_vol`)
still trails the scalar by 32,236 AUD/event. The rules occasionally win on the
calm and single15k events, but not enough to compensate.

## 3. Interpretation

- The cap is a **representation/implementation** object, not a superior policy.
  V42.1 finds the smallest cap that implements a target; it does not make the
  target economically better.
- Heuristic dynamic caps are not a substitute for a learned multi-period target
  policy. The scalar reserve remains the strongest causal baseline on this
  panel.
- The next economic milestone is a causal multi-period target generator
  (rolling-horizon MPC with a terminal value, or a learned value/policy), not
  another cap schedule.

## 4. Caveats

- The panel is reused; no FWER claim.
- The rules are a small, hand-designed family, not a trained RL controller.
- The cap threshold is fixed at 5000 AUD/MWh; only the cap level is dynamic.
- The result does not invalidate the V42.1 minimal-shield certificates; it
  separates representation from economic performance.

## 5. Files

- `scripts/v43_causal_dynamic_cap.py` — rules and event evaluation.
- `reports/v43/v43_causal_dynamic_cap.json` / `.csv` / `_summary.csv`.
- `tests/test_v43.py` — regression tests.
