# Code and data access

## Public repositories (no login required)

- **Research & simulation repository (PUBLIC):** https://github.com/mohamedsamirx/RL_Final_Project
  - Contains `src/solar_bidding/joint_coopt.py`, `src/solar_bidding/sdp_adp.py`, `scripts/run_joint_coopt_study.py`, all inverse/counterfactual/boundary audit scripts, all 534 unit, physics, limiting-case, and end-to-end causality tests (`tests/`), and reproducible documentation (`docs/MATHEMATICS.md`, `docs/REPRODUCIBILITY.md`, `docs/final_defense_2026_12_03.md`).
- **Interactive site (GitHub Pages):** https://mohamedsamirx.github.io/rl-final-project-site/
- **Public site source:** https://github.com/mohamedsamirx/rl-final-project-site
- **Bundled evidence & downloads:** `v50_coopt.json`, `v50_coopt_events15.csv`, `v50_coopt_verification.json`, `v49_data.json`, `v21_learning.json`, `v49_events14.csv`, `v49_verification.json`, `v49_provenance.json`, A1 poster PDF (`solar-storage-poster.pdf`), and slide deck (`presentation.pdf`).

## Why two repositories

Keeping the public GitHub Pages repository (`rl-final-project-site`) strictly scoped to the built static site + downloadable PDFs/CSVs keeps browser asset serving fast and self-contained, while the full research codebase (`RL_Final_Project`) is now also publicly accessible to the instructor, graders, and external reviewers.
