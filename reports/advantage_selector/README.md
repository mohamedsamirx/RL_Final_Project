# Value/advantage refinement: stability improved, value did not

## Material Passport

- Completed: 2026-10-27.
- Study: one fixed-budget refinement of the prior fitted-Q expert selector.
- Data: exactly the same observed January/February/April/June training transitions and reused July development week; no new teacher data or test signals.
- Result: the seven-condition promotion gate fails. **August remains unacquired.**
- Model scope: hypothetical plant, exogenous AEMO prices, accepted R6 capacity and synthetic activation; no independent generalization or commercial claim.

## Answer

**Separating common value from action advantages makes the predictions/choices more consistent across these seeds, but does not improve economic value. Do not replace the previous selector with this refinement.**

For each model, average the three matched IID paths, then summarize the three forest seeds by their predeclared median:

| Family/control | July value (AUD) |
|---|---:|
| New advantage FQI24 | **25,431.04** |
| Previous absolute FQI24 | 25,477.29 |
| Two-forest absolute-Q control | 25,327.55 |
| New advantage myopic 1 | 25,451.56 |
| New advantage no-SOC FQI24 | 25,341.63 |
| Original joint MPC, fixed | **25,496.83** |
| Training-selected persistence constant | 25,283.86 |

The primary **median paired** advantage-minus-old-FQI difference is **−41.94 AUD**, with seed differences +48.93, −46.25 and −41.94. Subtracting the two marginal medians instead gives −46.25; those are different summaries. The advantage family's marginal median is **65.79 below original joint**. It beats the split-forest control in two paired seeds, but that does not establish improvement over the stronger previous absolute-Q learner.

Five of seven development criteria pass. The required median value over every fixed controller and the positive paired comparison with old FQI both fail. No seed was selected, no objective changed after outcomes, and the conditional August test was not opened.

![Paired comparisons](paired_contrasts.png)

## What became more consistent

The observed IID seed return range narrows from **249.85 AUD** for old FQI to **158.98** for advantage FQI. The split-forest control's range is 256.46. These are ranges from three forest seeds on one market week, not confidence intervals or estimates of population variance.

On common training states, inverse-propensity-weighted first-control disagreement between seed pairs averages **1.60%** for old FQI and **0.21%** for advantage FQI. Restricted to the 1,237 states with distinct saved first proposals, those scores are **9.49%** and **1.25%**. Controls compare charge, discharge, fractional curtailment and reserve at tolerance 1e−7; irrelevant mode flags are excluded. This diagnostic is on training query states, not independently held-out actions or episode regret. Label switches can be physically irrelevant when expert proposals agree.

Greater agreement is not necessarily greater accuracy. The new method's first-update weighted action-gap fit MSE, averaged over seeds on the same target, is **2,130.53 AUD²**, versus **1,762.53** for old myopic and **1,705.42** for the split-forest first update. On distinct-control states it is also worse. These are in-sample counterfactual-label fit errors, not out-of-sample value losses; current actual prices used in labels were unavailable as policy features.

The new family also loses the previous RL model's favorable observed downside: median seed mean daily CVaR loss 0.75 is **27.08**, versus **11.43** for old FQI and **19.85** for original joint (lower is better). It is only slightly better than the training-selected constant's 27.51. Seven daily outcomes per path make these descriptive scores, not reliable tail protection.

## Method and controls

Keep the old causal observations, same-state four-expert library, original inverse-propensity weights, nine SOC grid values, two separate no-call/full-call outcomes with pi=1/96 and telescoping marked reward. No new market or teacher samples are generated. All learned weights are frozen during validation. Each five-minute decision invokes the selected expert at actual SOC; forecasts, hard constraints, pricing and inventory marks are unchanged.

At each Bellman round, decompose its four-head target Y into its mean across experts and centered expert differences. Fit a scalar common regressor and a four-output advantage regressor, each with 32 trees. Predict Q as common value plus explicitly zero-mean advantage. The common regressor is an expert-target mean, not a proven optimal state value. Twenty-four undiscounted updates remain finite-lookahead approximation, not convergence to a weekly optimum.

The absolute-split control fits two 32-tree four-output forests to the full target and averages them. Every new predictor uses 64 trees, matching old FQI. Tree depth 8, leaf 16, weights and source data are matched. The two stream seeds are seed and seed+1000 for primary seeds 42/43/44. Different output dimensions/function classes remain part of the intervention; equal tree count does not establish equal parameter count, runtime or action-specific capacity.

The first primary update is retained as the myopic control, and the no-SOC ablation repeats the primary procedure without inventory input. Twelve scored models produce **48 new replays / 96,768 intervals** on the same zero-request and three IID paths. Three extra first-update split models are diagnostic artifacts, not additional scored policies. All old fixed/learned comparisons are explicitly source reuses. The existing training-selected constant is not reselected from July.

Value/advantage factorization is established prior art. This is a separately supervised tree adaptation, not a reproduction of neural dueling DQN or a new algorithmic claim. See the [method review](../../docs/research/advantage_selector_review.md) and [locked protocol](../../docs/advantage_selector_protocol.md).

## Verification

- **216 independently refitted Bellman update models**, each with two 32-tree streams; 1,502,712 four-head target rows checked. Myopic policies reuse first fits.
- Target centering/reconstruction, stream budgets/seeds, predictor/model hashes and common/advantage/SSE identities checked independently.
- Shared first-update target equality to the previous experiment verified. Later own-bootstrap targets differ and their residuals are not interchangeable quality scores.
- All **48 replays / 96,768 intervals**, choices, actual SOC, exact cache IDs, filter actions, cash and daily scores checked against independent equations.
- **5,974** saved planning records checked; maximum relative gap 9.93468e−7, within the 1e−6 target.
- Old inputs/model package remain unchanged; all seven gate conditions independently recomputed. All old/test roles remain explicit.
- **118 tests pass**, including six new mathematical/budget tests. Numerical PNG and vector PDF figures visually inspected.

The first verifier attempt used an overly tight absolute check for a centered-target mean. Its actual maximum roundoff was 2.13e−14 at target magnitude about 261. The audit now uses an explicit machine-epsilon-scaled bound while still checking reconstruction and saved target hashes exactly. The traceback is retained; no frozen code, model, cash result or gate changed. A later trailing-whitespace cleanup of the audit script preserves identical AST and compiled Python code; the exact executed source is kept compressed under `audit_source/`, linked by `verifier_source_equivalence.json`. The separate audit is not external replication or a clean-environment reproduction.

## Files and reproduction

```bash
PYTHONPATH=src python scripts/run_advantage_selector.py
PYTHONPATH=src python scripts/verify_advantage_selector.py
PYTHONPATH=src python scripts/diagnose_advantage_selector.py
PYTHONPATH=src python scripts/report_advantage_selector.py
PYTHONPATH=src pytest -q
```

Use an isolated copy with an empty new output directory for a new run; the runner refuses overwrite/resume and requires the previous expert-selector artifacts/input caches. Do not rerun old report writers in place during this source-locked study, because they are hashed inputs. No new raw market download is needed for the development experiment.

Start with `summary.json`, `decision.json`, `family_summary.csv`, `seed_contrasts.csv`, `shared_first_target_fit.csv`, `common_state_disagreement.csv`, `verification.json` and `model_lock.json`. Models/traces and diagnostic first fits are in `models/`; all trajectories, choices, queries and planning records are in `validation/`. Full precision is retained. The earlier [absolute-FQI study](../expert_selector/README.md) remains preserved.

## Next scientific question

**Does the current four-controller library offer distinct, valuable alternatives at the states where losses occur?**

The refinement's tighter consensus and poorer value reject the simple assumption that reducing common-score interference is sufficient. Capacity allocation and approximation error remain possible contributors, not confirmed causes. A bounded coverage/opportunity-cost diagnostic should precede further complexity; no new action library, oracle ceiling or additional learner was implemented in this study. August remains untouched.
