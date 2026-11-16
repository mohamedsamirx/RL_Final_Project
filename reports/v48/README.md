# V48: Prospective December 2026 addendum — frozen, pending

**Status:** **pre-registered and pending.** The protocol was frozen on the
project local date 2026-11-15 (recorded 2026-11-16 04:11 UTC), before any
2026-12-01..07 data exist. The AEMO archive check returned **404 for all 16
files** (warm-up plus seven days, prices and solar). No controller was
evaluated.

- Protocol hash: `9ac6a3f1ce86cde0c9c6f0c27ac84e325e0b4b9b48eaf64c9d25ee94c6001a92`
- Evaluation-code hash: `00632c7b7666f298e0032cafcca19c153e83ef022f36b37b255ad8abfcac5c26`
- Frozen protocol: `v48_preregistration.json`
- Pending status: `v48_prospective_status.json`
- Human-readable protocol: `preregistration.md`

## Why this is a separate pre-registration

V27 already froze a prospective protocol for the V26/V27 protection class
(`reports/v27/preregistration.md`, frozen 2026-11-09). V48 is a **separate
addendum** for the V46/V47 reserve comparison on the **same** window. It does
not replace or modify V27. Because both analyses use the same seven days, they
are **not independent tests**; no FWER or combined confirmatory claim is made.

## Frozen question

On the complete 2026-12-01..07 NSW1 window, does the V46 SOC-release rule beat

1. the scalar \(R=16\), and
2. the fine-tuned constant \(R=15.80\)

on **mean daily total battery revenue**?

The V46 rule is

\[
R(E)=\operatorname{clip}\!\bigl(16-4\max(0,E-16),\,0,\,20\bigr),
\]

with the reserve row applied at the 5,000 AUD/MWh threshold.

## Frozen policies

| Policy | Reserve |
|---|---|
| `scalar_r16` | \(R=16.0\) |
| `v46_rule` | \(R(E)=\operatorname{clip}(16-4\max(0,E-16),0,20)\) |
| `const_15.80` | \(R=15.80\) |

All three use the same LP controller: hand continuation value with
`base_value=110`, `scarcity_value=40`, `beta_cvar=0.05`, six-band price grid,
NSW1 20 MWh / 5 MW battery, 10 AUD/MWh degradation, and the pre-event median
terminal mark.

## Primary endpoint

**Mean daily total battery revenue** over the seven evaluation days:
operating revenue plus the terminal adjustment on the final day. Paired
differences:

- `v46_rule − scalar_r16`
- `v46_rule − const_15.80`

The secondary endpoints are operating revenue, event total, worst/best day,
spike revenue at \(\ge 5000\), cycles, throughput, final energy, and
boundary-layer occupancy \(16<E<16.438596\).

## Decision rule

- **Support:** both paired means are positive, and each has at least 5 of 7
  positive days.
- **Contradiction:** either paired mean is negative, or either has at most 2
  positive days.
- **Inconclusive:** everything else, including a bootstrap interval that
  includes zero.

The exact \(2^7\) sign-flip distribution and a day bootstrap are reported as
descriptive statistics. One week is not a confirmatory test and no FWER claim
is made.

## Course deadline and partial data

The course project is due **2026-12-03**, before the full window ends on
**2026-12-07**. On December 3 only December 1–2 data can exist. They are **not**
the prospective test. The report will remain **pending**; the window is not
shortened, redefined, or replaced by the 2025 December historical stress
folders (`data/expanded/december_confirmatory`,
`data/expanded/december_stress`).

The primary runner does not evaluate partial data. If a partial run is ever
reported, it must be labelled `interim_exploratory`, with
`primary_test_completed=false`, and it cannot be merged into the primary
result.

## How to run after the window is published

```bash
cd /home/anovate/Master/Fall2026/reinforcement_learning/Final_Project_Reinforcment_Learning
export PYTHONPATH=src:scripts:.

# status only, no evaluation
python scripts/v48_prospective_eval.py --status

# after all 16 archive files exist:
python scripts/v48_prospective_eval.py --evaluate
```

The runner verifies both hashes before doing anything. If the protocol or the
evaluation code changed, it refuses to run the primary test until the protocol
is explicitly re-frozen.

## What would change the V47 conclusion

- **Support:** the mean daily total is positive against both baselines with at
  least 5/7 positive days. This would be a genuinely prospective confirmation
  of the V47 direction, still descriptive for one week.
- **Contradiction:** either mean is negative. This would show the V47 panel
  result did not transfer to the frozen week.
- **Inconclusive:** positive means but weak day counts or an interval
  containing zero. This is the most likely outcome for a seven-day window and
  would not rescue or refute the historical result.

The prospective test is a **bias-control device**, not a power fix. It cannot
certify the 0.24% historical effect.

## Artifacts

- `v48_preregistration.json` — authoritative frozen protocol and hashes.
- `preregistration.md` — human-readable protocol.
- `v48_prospective_status.json` — pending status and 16 archive checks.
- `v48_prospective_results.json` — written only after a complete window.
- `v48_prospective_summary.csv`, `v48_prospective_daily.csv` — written only
  after a complete window.
