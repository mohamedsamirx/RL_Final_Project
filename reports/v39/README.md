# V39 correction: retrospective cap diagnostics, the single15k exception, and the structural-completion direction

**Status:** corrected and reinterpreted. V39 is a **retrospective diagnostic**,
not a causal online controller. The representability filter is not a deployment
rule: an explicit cap is itself implementable with the shield, so
“nonrepresentable without a shield” does not mean “not deployable with a
shield.” The correct causal economic check is a chronological expanding-window
selector (with leave-one-event-out as a robustness check), and both select the
scalar at every event.

## 1. What V39 actually computes

The script reads the E5 full-event revenues and the V36/V38 cap
representability results. It combines them per named historical event. It does
not run a controller that chooses caps during a battery simulation.

There is also a timing mismatch:

- the representability test uses `t = start + 120` (10 hours into the event);
- the E5 revenues are full-event simulations beginning at `start`.

Therefore the selection uses information from ten hours into the event to
choose a controller that supposedly operated from the beginning. That is not a
valid event-start causal evaluation. The classification is a **post-event
diagnostic**, and the +388 AUD mean difference is a retrospective combination,
not an online result.

## 2. Corrected V38 support

The earlier V38 claim of a full-model CVaR impossibility certificate is
withdrawn (reversed inequality; see `reports/v38/README.md`). What supports the
cap diagnosis now is:

- the production-consistent 20-band discharge-only test: **24/30** binding-cap
  cells nonrepresentable, fixed ladder **0/5** (V36 E15);
- the corrected V38 **mean-objective** full-model certificate: cap target
  \(q_d=(0.57,0,4.43)\), \(q_c=0\) nonrepresentable over the 17-candidate set
  with slack **18.41 AUD**, including charging and degradation;
- the V38 CVaR case is **open**, not a proof.

The V37 production-scaled 3-band separation and the 57.48 AUD analytic margin
are unaffected.

## 3. Retrospective economic table

| Policy | Mean AUD/event | Min | Wins vs scalar |
|---|---:|---:|---:|
| certificate-based largest-cap selection | **96,420** | 2,355 | 1 |
| certificate-based smallest-cap selection | 95,548 | 2,355 | 0 |
| scalar R=16 | 96,032 | 2,355 | — |
| unfiltered cap 0.05 | 80,933 | 5,744 | 2 |
| fixed 4/4/4/0 | 51,050 | 8,631 | 2 |
| no reserve | 13,534 | 1,368 | 2 |

The +388 AUD (+0.4%) largest-cap gain is driven by one event. It is not
out-of-sample evidence.

### 3.1 Per-event diagnostic

| Event | Representable caps | Selected | Revenue |
|---|---|---:|---:|
| 2024-05 long high-opp | none | scalar | 160,612 |
| 2024-06 calm | none | scalar | 2,355 |
| 2024-09 single15k | 0.05–0.30 | cap 0.30 | 12,894 |
| 2024-11 long | none | scalar | 109,537 |
| 2025-06 long high-opp | none | scalar | 196,702 |

On 2025-06 the cap 0.05 earns **197,452** vs **196,702** for the scalar, a
+750 AUD edge, but it is nonrepresentable without the shield. **That is not a
reason to reject the cap.** The cap is the explicit constraint that implements
the decision; it is deployable with the shield. The economic question is
whether the cap improves future revenue, not whether a value-only controller
could reproduce it.

## 4. Correct causal checks: chronological expanding window

The causal selector uses only events **before** the held-out event. At each
event it chooses the controller with the best mean revenue on the prior events;
the first event has no history and falls back to the scalar. It does not use the
held-out event's revenue or its 10-hour-ahead representability information.

| Event | Prior events | Selected | Revenue | Scalar |
|---|---:|---|---:|---:|
| 2024-05 long high-opp | 0 | scalar | 160,612 | 160,612 |
| 2024-06 calm | 1 | scalar | 2,355 | 2,355 |
| 2024-09 single15k | 2 | scalar | 10,951 | 10,951 |
| 2024-11 long | 3 | scalar | 109,537 | 109,537 |
| 2025-06 long high-opp | 4 | scalar | 196,702 | 196,702 |

The scalar is selected at **every** event. A leave-one-event-out check gives the
same result (scalar in all five folds). The cap is never selected by a causal
economic rule on this panel. This is the correct negative deployment result:
the cap's event-specific gains are not enough to overcome its losses on the
other events in a causal selection.

## 5. The conceptual correction

The audit’s distinction is decisive:

\[
\boxed{
\text{not representable without a shield}
\ne
\text{not deployable with a shield}.
}
\]

A cap \(q_1+\cdots+q_k\le c\) is itself an optimization constraint. It can
implement a bid that no common concave continuation value can reproduce. The
entire point of structural shielding is to implement such decisions. Rejecting
a cap because it is nonrepresentable without the shield is backwards.

The representability certificate should instead answer:

> Which competing alternatives prevent the desired target from being
> implemented by the value function alone, and what is the smallest explicit
> constraint that excludes them while preserving the desired action?

This is **certificate-guided structural policy completion**, not policy
rejection.

## 6. The single15k exception

The one event with representable caps remains `v27_val_2024_09_single15k`.

| Diagnostic | single15k | 2024-05 long high-opp |
|---|---:|---:|
| Exact slack | **0.0** | 1.386 |
| Linear-fit slope | 317.53 AUD/MWh | 351.51 |
| Max absolute residual | **7.60 AUD** | 37.77 |
| RMS residual | **3.73 AUD** | 26.91 |
| Scenarios above 5000 | 1 | 1 |

The exception is a **near-linear boundary case**: the cap binds, but the
induced bid is close enough to a linear-value optimum that a small concave
correction rationalizes it. The exact test is correct.

## 7. The new algorithm direction

The audit’s proposed direction is the right one. Given an economically
motivated target \(q^\star\):

1. Test whether a learned concave value can implement \(q^\star\) without a
   shield.
2. If yes, use the value-only optimizer.
3. If no, use the inverse-optimality certificate to identify the competing
   alternatives that beat \(q^\star\).
4. Construct the **smallest price-contingent constraint** that excludes those
   alternatives while keeping \(q^\star\) feasible.
5. Evaluate the completed policy \( (V,R) \) on a causal economic objective,
   penalizing unnecessary protection.

Conceptually:

\[
\min_{V,R}\quad
\mathcal L_{\rm economic}(\pi_{V,R})+\lambda\Omega(R)
\quad\text{subject to}\quad
\pi_{V,R}\text{ causally implementable}.
\]

The cap is the structural completion, not something to filter out. The V40
proof of concept implements this on the corrected V38 instance: the certificate
identifies 9 blocking alternatives, the minimal completion is the discharge cap
plus the top-band cap, and the completed candidate set admits the target with
mean-objective slack 0. V42 replaces the invalid V41 threshold adjustment with an exact separation
oracle over the full capped polytope: under the **original cap**, 30/30 E15
cells are capped-optimal in 1–3 iterations. The original cap is the minimal
completion; no threshold change is needed. V41 is withdrawn. The remaining work
is to evaluate the completed policy causally. V39’s
retrospective table is a diagnostic input, not the algorithm.

## 8. Files

- `scripts/v39_certificate_guided_cap.py` — retrospective table and LOEO check.
- `scripts/v39_single15k_exception.py` — exact V and curvature diagnostics.
- `reports/v39/v39_certificate_guided_cap.json` / `.csv` — policy results.
- `reports/v39/v39_single15k_exception.json` — exception characterization.
- `reports/v38/README.md` — corrected full-model certificate.
- `reports/v27/v27_future_window_status.json` — December status and scope.
- `tests/test_v39.py` — regression tests.
