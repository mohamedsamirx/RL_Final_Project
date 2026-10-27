# Reserve validation: source-data failure addendum

Recorded before any new-window forecast fits or controller outcomes, 2026-10-26.
The original four-window config/protocol/design lock remain unchanged.

The locked September 2024 window fails the predefined complete-data requirement:
NYNGAN1 has no consolidated SCADA rows for nine consecutive intervals on September 5,
13:30–14:10 NEM time. The known official daily archive URL returns HTTP 404.
The missing timestamps, monthly source hash and recovery attempt are retained in
`reports/reserve_validation/data_failure_2024_09.json`.

No interpolation, zero-fill, asset substitution, date shift or model change is allowed.
Retain September as a failed planned block, and execute the other three originally
specified blocks only if each passes the same complete-data requirement. Finish
acquisition and write the eligibility manifest before any model fitting or policy
results. Apply the same rule to any further source failure; never choose a replacement
based on outcomes. This implements the protocol's instruction to fail and document
missing data while permitting the other prespecified comparisons to finish; it
changes the achievable sample size, not the original sampling dates or controller.

With September unavailable and all other blocks eligible, execute 39 actual runs /
78,624 intervals and 9 energy-only aliases (48 evaluated logical cells), retaining
16 additional planned cells as unavailable. The original 52-run/64-cell four-season
study is not fully achieved. Report planned, unavailable and completed counts
separately; seasonal conclusions exclude spring and are weaker. Summary means apply
to the eligible windows, not an imputed four-window sample. Eligibility is a source
availability condition and can itself limit representativeness.
