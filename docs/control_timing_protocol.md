# V7 controlled curtailment-timing counterfactuals

**Status: post-outcome, separately versioned diagnostic.** Frozen 2026-10-29.
This study changes no battery action, price, forecast, seed, path, reserve
commitment, terminal mark or eight-block calendar result. It is not a new
learned controller and does not reopen the failed selector-promotion gate.
August 2025 remains unacquired.

## Question

How much of the block-1 economic gap is attributable to **when the controller
may react to solar output**, holding battery actions and the rest of the policy
fixed? The existing executor chooses a curtailment fraction before realized
solar is known and then enforces connection headroom at execution. Because
curtailment changes energy revenue but not SOC in this simulator, alternative
curtailment rules can be evaluated on the saved battery trajectory as exact
accounting counterfactuals.

## Contracts

For each saved trajectory, let \(z_t\) be realized solar, \(c_t,d_t\) charge and
discharge, \(r_t\) reserve, \(C=15\) MW connection, and
\(h_t=\max(z_t+d_t-c_t+r_t-C,0)\) the realized headroom requirement.

| Contract | Curtailment \(a_t\) | Information |
|---|---|---|
| **A** | saved production curtailment | saved controller |
| **B** | \(h_t\) | realized solar/headroom feedback |
| **C** | \(\max(h_t,z_t)\) if issued current price \(<0\), else \(h_t\) | causal price forecast + solar feedback |
| **D** | \(\max(h_t,z_t)\) if realized price \(<0\), else \(h_t\) | hindsight diagnostic only |

A is the production contract. B asks what happens if additional planned
curtailment is removed while battery actions and reserve remain fixed. C is a
feasible forecast-sign rule, evaluated only where the issued current price
forecast is available; D uses realized prices and is never a deployable
baseline.

For a fixed trajectory, changing \(a_t\) changes export and energy cash but not
SOC, activation energy, capacity revenue or wear. The marked-value difference
between contracts is therefore

\[
V_X-V_A=\sum_t p_t(a^A_t-a^X_t)\Delta.
\]

The audit verifies this identity against a full ledger for every trajectory.

## Scope

Run on the saved block-1 trajectories, the July 2025 development trajectories,
the reserve-validation weeks and the 2026 seasonal energy-only trajectories
already used by the V6 economic audit. C is computed only for block 1, where the
issued origin forecast is frozen and available. B and D are computed wherever
the saved actions permit. The panel is descriptive; overlapping periods, seeds
and synthetic paths are not independent market weeks.

## Interpretation

Contract B is a **different control-information contract**, not a bug fix. A
positive B−A difference is the counterfactual value of removing extra planned
curtailment under realized solar feedback, at actual prices. It is not a
guaranteed deployable profit: the plant may not be allowed to adjust
curtailment after observing output, the action may interact with dispatch
obligations, and a real controller would reoptimize later actions.

C isolates a causal forecast-sign rule; D is a hindsight reference. Report all
period/method/seed/path results and equal seed/path means. No policy, contract,
forecast, date or horizon may be selected from this diagnostic. The eight-block
replication stays unchanged at 1/8.

## Outputs

`reports/control_timing/` will contain the per-contract panel, summary, block-1
table, independent verification and a README. Do not overwrite the V6 audit or
the eight-block study.
