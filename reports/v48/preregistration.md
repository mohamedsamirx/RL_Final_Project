# V48 prospective pre-registration — December 2026 addendum

**Frozen:** project local date 2026-11-15 (recorded 2026-11-16 04:11 UTC),
before any 2026-12-01..07 data exist.

**Authoritative machine-readable file:** `v48_preregistration.json`.

**Protocol hash:**
`9ac6a3f1ce86cde0c9c6f0c27ac84e325e0b4b9b48eaf64c9d25ee94c6001a92`

**Evaluation-code hash:**
`00632c7b7666f298e0032cafcca19c153e83ef022f36b37b255ad8abfcac5c26`

## 1. Relation to the V27 pre-registration

V27 already froze a prospective protocol for the V26/V27 protection class on
the same window (`reports/v27/preregistration.md`, frozen 2026-11-09). V48 is
a **separate addendum** for the V46/V47 reserve comparison.

- V27 remains the primary prospective test of the V26/V27 protection class.
- V48 does not replace, modify, or re-rank V27.
- The two analyses share the same seven days and are **not independent**.
- No FWER or combined confirmatory claim is made.

## 2. Window

| Field | Value |
|---|---|
| Timezone | `Etc/GMT-10` |
| Warm-up start | 2026-11-30 |
| Evaluation start | 2026-12-01 |
| Evaluation end | 2026-12-07 |
| Evaluation intervals | 2,016 (seven 288-interval days) |
| Warm-up intervals | 288 |
| Total acquisition | 2,304 five-minute intervals |
| Full week required | **yes** |

A complete acquisition is the 288 warm-up intervals plus the 2,016 evaluation
intervals. A partial week is not the primary test.

## 3. Data

- Source: AEMO daily `DispatchIS` and `Dispatch_SCADA` archives.
- Region: NSW1.
- Solar: NYNGAN1 `SCADAVALUE`, scaled by \(20/102\).
- Interval: 5 minutes, non-intervention observations only.
- No interpolation; any missing solar or RRP observation is a hard error.
- The 2025 December folders `data/expanded/december_confirmatory` and
  `data/expanded/december_stress` are **historical stress data**, not the 2026
  window. They must not be substituted, concatenated, or used as a fallback.

## 4. Battery

| Parameter | Value |
|---|---:|
| Capacity | 20 MWh |
| Power | 5 MW |
| Initial energy | 10 MWh |
| Charge efficiency | 0.94868 |
| Discharge efficiency | 0.94868 |
| Degradation | 10 AUD/MWh |
| Connection | 5 MW |
| Terminal mark | median RRP of the causal prefix before 2026-12-01 |

## 5. Frozen controllers

All controllers use the same LP:

- `kind="lp"`, `value="hand"`.
- `base_value=110.0`, `scarcity_value=40.0`.
- `beta_cvar=0.05`.
- Six-band price grid from the V25/V46 scenario LP.
- Reserve threshold 5,000 AUD/MWh.

| Name | Reserve |
|---|---|
| `scalar_r16` | \(R=16.0\) MWh |
| `v46_rule` | \(R(E)=\operatorname{clip}(16-4\max(0,E-16),0,20)\) |
| `const_15.80` | \(R=15.80\) MWh |

The V46 rule is evaluated exactly as in `scripts/v46_reserve_sweep.py`; the
constant 15.80 is the best fine constant from `reports/v47/v47_scalar_challenge.json`.

## 6. Primary endpoint

**Mean daily total battery revenue** over the seven evaluation days:

\[
\text{daily total}_d
=
\text{operating battery revenue}_d
+
\mathbf{1}\{d=\text{final day}\}\cdot
\text{terminal adjustment}.
\]

The two paired differences are:

1. `v46_rule − scalar_r16`.
2. `v46_rule − const_15.80`.

Higher is better.

## 7. Secondary endpoints

- Daily operating revenue (excluding the terminal adjustment).
- Event total battery revenue.
- Worst and best day.
- Spike revenue and spike intervals at RRP \(\ge 5000\) AUD/MWh.
- Cycles and throughput.
- Final energy.
- Boundary-layer occupancy: fraction of intervals with
  \(16<E<16.438596\) MWh.
- Number of intervals with \(R(E)<16\).

## 8. Statistics

- Exact \(2^7=128\)-pattern paired sign-flip distribution, two-sided and
  one-sided, **descriptive**.
- Day bootstrap with 20,000 draws, seed `20261115`, 95% percentile interval.
- No confirmatory p-value; no FWER claim; one week is one event.

## 9. Decision rule

Let \(m_s\) be the mean of `v46_rule − scalar_r16` and \(m_c\) the mean of
`v46_rule − const_15.80`, with \(p_s,p_c\) the number of positive days out of
seven.

- **Support:** \(m_s>0\), \(m_c>0\), \(p_s\ge5\), \(p_c\ge5\).
- **Contradiction:** \(m_s<0\) or \(m_c<0\), or \(p_s\le2\), or \(p_c\le2\).
- **Inconclusive:** all other outcomes, including a bootstrap interval that
  contains zero.

## 10. Partial-data policy

The course project deadline is **2026-12-03**, before the evaluation window
ends on 2026-12-07. On December 3, only December 1–2 data can exist.

- They are **not** the prospective test.
- The primary runner does not evaluate partial data.
- The report remains **pending**.
- The window is not shortened, redefined, or replaced.
- If a partial run is ever reported, it must be labelled
  `interim_exploratory` with `primary_test_completed=false`; it cannot be
  merged into the primary result.

## 11. Exclusions

- No policy or parameter change after this freeze.
- No use of the 2025 December historical folders as the 2026 window.
- No shortened or redefined window.
- No p-hacking or interim result presented as the primary test.
- No FWER or confirmatory claim from one seven-day window.

## 12. Analysis code

The frozen runner is `scripts/v48_prospective_eval.py`, with SHA256
`00632c7b7666f298e0032cafcca19c153e83ef022f36b37b255ad8abfcac5c26`.

The runner verifies both the protocol hash and its own code hash before doing
anything. If either changed, it refuses to run the primary test until the
protocol is explicitly re-frozen.

## 13. Reproduction

```bash
cd /home/anovate/Master/Fall2026/reinforcement_learning/Final_Project_Reinforcment_Learning
export PYTHONPATH=src:scripts:.

python scripts/v48_preregister.py          # already frozen; refuses hash change
python scripts/v48_prospective_eval.py --status
# after all 16 archive files exist:
python scripts/v48_prospective_eval.py --evaluate
```

## Amendment 01 (pre-data, 2026-11-16)

The original protocol and hash above are preserved. The amendment is pre-data
and changes only the decision-rule implementation and the secondary boundary
diagnostic; the three policy definitions and the primary endpoint are
unchanged.

- Original protocol hash:
  `9ac6a3f1ce86cde0c9c6f0c27ac84e325e0b4b9b48eaf64c9d25ee94c6001a92`
- Amendment hash:
  `99da7f99f601b7ced1a2444faa545d5d5bd4dff2f56198ab0153188ec3e2de61`
- Effective protocol hash:
  `13c8f0a40e2089cde9005a169d9de7a37b313e33a9f4cc0b0abb01f5b17688bf`
- Effective runner:
  `scripts/v48_prospective_eval_v2.py`
- Effective code hash:
  `3992bea43d02b83dc0e578d0bdd47370001430a2d467b1be3261328980d96fe7`

The effective support rule requires both paired means to be positive, both to
have at least 5/7 positive days, **and both 95% day-bootstrap lower bounds to
be strictly above zero**. The effective boundary-occupancy diagnostic uses
`eta_discharge=0.94868`, giving a layer of
\(16<E<16.439206757\) rather than \(16.438596\). The effective runner and its
runtime dependencies are SHA256-pinned in the amendment.

Use the v2 runner for the primary test:

```bash
python scripts/v48_prospective_eval_v2.py --status
python scripts/v48_prospective_eval_v2.py --evaluate
```

The original runner remains for provenance only.
