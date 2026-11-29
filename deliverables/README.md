# Deliverables Overview

Public deliverables for **Learning to Co-Optimize Solar, Storage & Reserves** (IFT6162 · Mila / Université de Montréal · Mohamed Samir).

- **Poster (`poster/poster.pdf`, `website/downloads/solar-storage-poster.pdf`):** 1-page A1 landscape poster rendered via headless Chrome + bundled offline KaTeX, summarizing the strictly causal $x_{t+1} = f(x_t, u_t, w_t)$ formulation, held-out 15-window NSW1 (`+79,792 AUD/win`, `57.0%` of Perfect-Foresight MILP benchmark, `7/7` wins over Rolling MILP MPC with CI `[+2,437, +32,526]`), causal $V_\phi$ ablation (`+17,055 AUD/win` `7/7` NSW1; `+11,385 AUD/win` `13/15` all windows), SA1 cross-region adaptation (`SA1-Adapted Neural-ADP` `+37,072 AUD/win`, `8/8` wins `+18,678`), and the earlier 5 MW standalone-battery boundary/inverse diagnostics.
- **Print Proofs (`evidence/poster_a4_check.pdf`, `evidence/poster_letter_proof.pdf`):** Landscape A4 and US Letter proofs scaled from `reports/final/poster.pdf` via `pdfjam`.
- **Interactive Website (`website/`, deployed to `https://mohamedsamirx.github.io/rl-final-project-site/`):** Offline-bundled KaTeX 6-part mathematical derivation, interactive 15-window Co-Opt Lab explorer & dispatch replay, 5 MW reserve-boundary explorer, counterfactual browser, code/download links, and full results tables.
- **Technical Report (`report/final_report.pdf`):** Full PDF report unifying the strictly causal 20 MW PV + 20 MWh / 10 MW BESS + 4-FCAS co-optimization study and the earlier 5 MW standalone-battery reserve-boundary / inverse-optimization audit.
- **Presentation (`slides/presentation.pdf`, `slides/presentation.pptx`, `website/downloads/presentation.pdf`):** 15-slide visual presentation deck with speaker notes matching the strictly causal results.
- **Verification & Data Archives (`evidence/CODE_ACCESS.md`, `evidence/v27_manifest.json`, `website/downloads/v50_coopt_events15.csv`, `website/downloads/v50_coopt_verification.json`):** Per-window ledger, solver convergence status (`status = 0`, max MIP gap `9.2e-5`, `0 / 29,664` violations), provenance manifest, and reproducibility instructions (`534` tests passing including the end-to-end future-mutation causality check at `<= 1e-10`).

## Methodology & Scope Notes

- All 15 held-out evaluation windows (7 NSW1 + 8 2026 SA1, `29,664` intervals) are strictly disjoint from pre-Feb 2025 training data. On internal validation prior to holdout evaluation, note that backward-DP critic targets were computed across the full pre-Feb 2025 series before the `85/15` chronological critic fit/val split.
- The `+7,979 AUD/win` (`+11.7%`) co-location comparison measures joint Neural-ADP (`+39,226` incremental + `+36,995` passive solar) against battery-only Neural-ADP (`+31,247`) plus passive solar.
- The `0.4392 MWh` boundary analysis (`+147.22 AUD/event`, `R=15.80` `90.1%`, Spearman `−0.098`, `49/63` inverse certificates, `24.7065 AUD` CVaR minimax) belongs specifically to the earlier 5 MW standalone-battery study.
