# Code and Verification Access (Research Repository)

- **Public research &amp; simulation repository:** https://github.com/mohamedsamirx/RL_Final_Project
  - Core implementation: `src/solar_bidding/joint_coopt.py`, `src/solar_bidding/sdp_adp.py`, `scripts/run_joint_coopt_study.py`, `scripts/run_v50_ablations.py`.
  - Earlier 5 MW standalone-battery diagnostics: `scripts/v47_*.py`, `scripts/v49_*.py`.
  - Verification &amp; causality tests: `tests/test_joint_coopt.py` (included in GitHub Actions CI alongside data-free artifact &amp; dataset-manifest checks via `scripts/reconstruct_coopt_data.py --check`; full `535`-test suite runs locally after running `scripts/reconstruct_coopt_data.py --run` per [`data/README.md`](../../data/README.md)).
  - Documentation &amp; mathematical formulation: [`docs/MATHEMATICS.md`](../../docs/MATHEMATICS.md), [`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md).
- **Frozen A1 Scientific Poster PDF (`d9955d938b51fd46e628d81d393416d748c3ec8a`):** [`deliverables/poster/poster.pdf`](../poster/poster.pdf) / [`reports/final/poster.pdf`](../../reports/final/poster.pdf).
- **Interactive Project Website:** https://mohamedsamirx.github.io/rl-final-project-site/
