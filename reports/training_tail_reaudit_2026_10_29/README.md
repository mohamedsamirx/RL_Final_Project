# Additional implementation audit — 2026-10-29

This review checks the training-tail implementation and its evidence, beyond
headline values. Reviewed starting commit: fed9a8e; numerical milestone: 1fad479.
The complete original trace verifier was rerun with read-only input aliases and
separate output files, and the additional dependency/physical/weighting checker
was independently executed. This is within-project reconstruction, not external
replication or a claim that every historical project component is defect-free.

## Findings and resolution

| Finding | Importance | Evidence and resolution |
|---|---|---|
| Dynamic advantage prediction code absent from original pre-execution lock | Moderate provenance gap | Current code exactly matches its prior advantage spec hash and Git milestone; explicit predictions match all twelve week/seed arrays. Added retrospective evidence; original lock is preserved. No observed drift or numerical invalidation. |
| Range described as a mean continuation correction | Minor reporting error | AUD 44.0120 / 4.8265 are mean across-expert ranges, not mean raw corrections. Corrected README and generator; numerical tables unchanged. |
| Generic origin statistic can be misread within a SOC stratum | Interpretation hazard | Original field means materiality anywhere on the full grid, conditional on representation in a stratum. Clarified helper documentation and supplied separately named within-stratum fractions and a regression test. Current highlighted price-stratum results are unchanged. |

Low-SOC origin fractions differ: 7.356% full-grid legacy meaning versus 3.389%
within-low-SOC. High-SOC fractions are 7.356% versus 1.712%. These describe a
fixed SOC design grid, not a policy's visitation distribution.

## Verification scope

- All 62 original source hashes and the omitted class dependency's prior/Git
  anchors checked; chronological features, horizon eligibility and week-local
  joins inspected.
- Original full verifier replays 6,921 states, 27,684 candidate scores, 55,368
  activation branches, 134,201 suffix nodes and 135,737 solver records.
- Independent physical feasibility scan confirms bounds up to floating-point
  roundoff. First/prefix/full-horizon cash and SOC, exact cache use, model choices,
  ranking sets and all reported aggregates reconcile.
- Independent inverse-inclusion calculation gives material numerator 623 and
  denominator 8,469: 7.356240406%. Origins use `(week, decision_index)` keys.
- Original numerical tables/models and pre-execution locks remain unchanged.
  The original report's text is corrected; its historical verification is
  retained and the corrected text is separately verified.

## Evidence files

- `full_verification.json`, `full_audit.json`, `full_replay.log`: successful complete
  numerical recheck using the original verifier implementation.
- `dependencies.json` and `scripts/verify_training_tail_dependencies.py`:
  additional implementation checks and historical dependency anchors.
- `corrected_report_verification.json`: current corrected report checks.
- `stratum_origin_semantics.csv`: explicit legacy and within-stratum meanings.
- `historical_README.md` and `historical_report_verification.json`: pre-correction
  documentation evidence.
- [Implementation review](../../docs/research/training_tail_implementation_audit_2026_10_29.md).

The temporary shadow report verifier initially followed a symlink when writing
its own manifest. That passive metadata file was restored byte-for-byte from
the pre-task clean Git version; no numerical table, model or computational code
changed. The incident and digests are recorded in
`audit_setup_manifest_incident.json`. All 210 subsequent experiment source hashes
were checked after restoration. The temporary aliases have been removed.

Recheck the lightweight independent implementation evidence with
`PYTHONPATH=src:scripts python scripts/verify_training_tail_dependencies.py`.
Use an isolated copy or separate output aliases for the full legacy verifier;
its output files should not overwrite historical study records.
