# V39: certificate-guided cap selection, the single15k exception, and the prefix-theorem decision

**Status:** applied and theory-closure report. The V38 certificate is turned
into a deployment filter; the one representable cap event is characterized; and
the cross-coordinate prefix proof strategy is rejected as insufficient.

## 1. Certificate-guided cap selection

The E5 economic frontier and the V36 exact inverse test are combined. The
causal rule is:

1. test each cap target for common-concave representability;
2. among representable caps, choose the **largest** (least restrictive) cap;
3. if no cap is representable, fall back to the scalar reserve \(R=16\).

The largest-cap rule is consistent with the target LP objective, which is
nondecreasing in the cap. The smallest-cap rule is also reported as a
conservative control. Neither rule uses realized event revenue.

| Policy | Mean AUD/event | Min | Wins vs scalar |
|---|---:|---:|---:|
| certificate filter, largest representable cap | **96,420** | 2,355 | 1 |
| certificate filter, smallest representable cap | 95,548 | 2,355 | 0 |
| scalar R=16 | 96,032 | 2,355 | — |
| unfiltered cap 0.05 | 80,933 | 5,744 | 2 |
| fixed 4/4/4/0 | 51,050 | 8,631 | 2 |
| no reserve | 13,534 | 1,368 | 2 |

### 1.1 Per-event selection

| Event | Representable caps | Selected | Revenue |
|---|---|---:|---:|
| 2024-05 long high-opp | none | scalar | 160,612 |
| 2024-06 calm | none | scalar | 2,355 |
| 2024-09 single15k | 0.05–0.30 | cap 0.30 | 12,894 |
| 2024-11 long | none | scalar | 109,537 |
| 2025-06 long high-opp | none | scalar | 196,702 |

The cap is representable only on **single15k**. On that event the fixed ladder
still beats the best representable cap (14,878 vs 12,894). On 2025-06 the
unfiltered cap 0.05 earns **197,452**, a +750 AUD edge over the scalar, but it
is **nonrepresentable** (V36 E15). That is the central applied finding: the
cap's economic edge is exactly in the cells a concave value-based controller
cannot represent.

The largest-cap filter's +388 AUD (+0.4%) mean improvement over the scalar is
driven entirely by one reused event. It is not a statistically robust
improvement. The smallest-cap filter is worse than the scalar. The filter's
value is **avoiding unearnable cap revenue**, not producing a new superior
controller.

## 2. The single15k exception

Why is single15k representable when the other four events are not?

At cap 0.05 the target uses a low band plus the top band:
\(q=(0.57,0,4.43)\). The exact occurrence-specific slack is **0.0**. The
rationalizing value function is **near-linear**:

| Diagnostic | single15k | 2024-05 long high-opp |
|---|---:|---:|
| Exact slack | **0.0** | 1.386 |
| Linear-fit slope (AUD/MWh) | 317.53 | 351.51 |
| Max absolute residual (AUD) | **7.60** | 37.77 |
| RMS residual (AUD) | **3.73** | 26.91 |
| Scenarios above 5000 | 1 | 1 |
| Scenarios above lowest target band | 3 | 3 |

The single15k cap is a **near-linear boundary case**: the cap binds, but the
induced bid is close enough to a linear-value optimum that a small concave
correction rationalizes it. The nonrepresentable event requires a much more
curved value function and still has a positive exact slack. The difference is
the price geometry (the lowest target band is 94.1 in single15k and 129.1 in
2024-05), not the simple count of high-price scenarios.

This is why the exception is real and not a test failure: the exact test is
correct; the event simply lies near the linear-representable boundary.

## 3. Prefix-ladder theory decision

The natural cross-coordinate separation proof is **not sufficient**. The
obstruction is stronger than the audit's \(y_i=(8,7,6)\), \(y_j=(9,8,7)\)
example:

- A kink at \(PE_{i,k}\) changes the derivative at **every** lower post-energy
  level, including higher bands. The difference equation for band \(b\) sees
  the sum of kinks above \(PE_{i,b}\), not only the kink at \(PE_{i,b}\).
- Even with all cross-state kinks outside the other state's interval, the
  **within-state** superposition remains. For \(B=2\), absorbing the reserve
  multiplier requires a kink slope \(\delta=\lambda/w_1\), which changes the
  band-2 condition by \(w_2\delta\). The total-capacity multiplier must satisfy
  \(\mu\ge (w_2/w_1)\lambda\); if it does not, the construction fails.
- For a nonbinding state, a cross-state kink **below** its post-energy points
  shifts its two band conditions by different amounts (\(- \delta\) and
  \(-w_2\delta\)), which a single total-capacity multiplier cannot absorb. The
  kink must be **above** the state's points to be constant and harmless.

Therefore the general fixed-prefix absorption conjecture remains **open**. The
defensible results are:

- the all-binding, constant-active-set theorem (proven);
- the exact occurrence-specific scans: **0/10,622** prefix cells;
- the B=2 multiplier condition as a sufficient condition for a **single-state**
  construction, not a general multi-state theorem.

This is a negative result about the proof strategy, not about the conjecture.
The exact scans remain the empirical evidence.

## 4. December 2026 window

The window remains frozen at 2026-11-09 for **2026-12-01 through 2026-12-07**.
At the current date (2026-11-11) it is in the future; no data exist and no
controller was evaluated. The V38/V39 cap results are exploratory and are not
part of the prospective primary endpoint. The pre-registration file is
unchanged; its SHA-256 is recorded in
`reports/v27/v27_future_window_status.json`. No FWER claim is made.

## 5. Files

- `scripts/v39_certificate_guided_cap.py` — cap filter and economic table.
- `scripts/v39_single15k_exception.py` — exact V and curvature diagnostics.
- `reports/v39/v39_certificate_guided_cap.json` / `.csv` — policy results.
- `reports/v39/v39_single15k_exception.json` — exception characterization.
- `reports/v27/v27_future_window_status.json` — December status and scope.
- `tests/test_v39.py` — regression tests.
