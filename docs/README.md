# Documentation index

Start with the repository [README](../README.md). This directory contains the
technical guides and the preserved historical log.

| Document | What it covers |
|---|---|
| [MATHEMATICS.md](MATHEMATICS.md) | Battery dynamics, bid LP, mean-CVaR, reserve boundary, inverse certificates, claims and limits |
| [CODE_STRUCTURE.md](CODE_STRUCTURE.md) | Source modules, experiment scripts, tests, reports and generated artifacts |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Environment, data, full test suite, V49 data/site/poster/report builds |
| [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) | Research families from V18 through V49 and their status |
| [research_log.md](research_log.md) | Original chronological lab log, preserved for provenance |

## Reading order for a new collaborator

1. Root `README.md` — the research question and verified headline results.
2. `docs/MATHEMATICS.md` — the formal object and claim boundaries.
3. `docs/CODE_STRUCTURE.md` — where each piece lives.
4. `docs/REPRODUCIBILITY.md` — how to run the tests and rebuild the V49 outputs.
5. `reports/v49/README.md` and `reports/v49/v49_3_2_audit.md` — the final
   inverse-certificate correction record.

## Important scope note

The repository contains many historical experiment families. The final
course conclusion is V49.3.2. Older reports are retained as provenance and
should not be read as additional evidence for the final claims unless the
current experiment index says so.
