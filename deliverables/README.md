# Final deliverables — V50 (Joint Co-Opt + V49.3.2 Diagnostics)

Submission package for **IFT6162 Reinforcement Learning & Optimal Control** (Mila / Université de Montréal).
The course-facing deliverables are the **A1 poster** and the **single-page interactive website**. The final report, slide deck, math/reproducibility docs, and public repository remain complete supporting evidence.

## Map

| Deliverable | Path |
|---|---|
| A1 scientific poster, 841 × 594 mm | `poster/poster.pdf` |
| Public-ready static website | `website/index.html` |
| Final report (V50 + V49.3.2) | `report/final_report.pdf` |
| Slides | `slides/presentation.pdf` |
| Editable slides with speaker notes | `slides/presentation.pptx` |
| Joint co-opt unseen 15-week verification | `website/downloads/v50_coopt_verification.json` |
| Corrected inverse-certificate audit | `evidence/v49_3_2_audit.md` |
| Code and data access (PUBLIC repo) | `evidence/CODE_ACCESS.md` |
| A4 reduction print check | `evidence/poster_a4_check.pdf` |
| Letter proof | `evidence/poster_letter_proof.pdf` |
| Oral defense rehearsal | `../docs/final_defense_2026_12_03.md` |
| Provenance manifest | `evidence/v27_manifest.json` |

## What the poster and site show (V50 + V49)

- **System & Control Formulation:** Co-located 20 MW PV + 20 MWh / 10 MW BESS behind a 15 MW shared connection bidding jointly into AEMO NEM Energy + 4 FCAS markets (`R6`, `L6`, `RReg`, `LReg`), guaranteeing **0 / 29,664 constraint violations** via inverter trapezium bounds, worst-case reserve sustainment, and online solar curtailment recourse.
- **Unseen 15-Week Evaluation (29,664 intervals, Feb 2025 – Nov 2026):**
  - Across all 15 unseen weeks (7 NSW1 + 8 SA1): `Myopic (H=1)` +10,777 AUD/wk (`7.4%` of Oracle) → `Stationary SDP` +36,239 (`25.0%`) → `Neural-ADP` +39,226 (`27.0%`, `12/15` wins over SDP) → `Rolling MILP MPC` +44,359 (`30.6%`) → **`Learned-MPC + V_phi` +49,398 (`34.0%`, `13/15` vs Myopic, `12/15` vs SDP, `11/15` vs Rolling MPC)** → `Oracle` +145,156.
  - On the **7 unseen NSW1 weeks** (in-region chronological holdout): **`Learned-MPC + V_phi` earns +80,018 AUD/wk (`57.2%` of Oracle)** and wins **7/7 weeks** over EVERY causal baseline (`+16,149` over Rolling MPC, `+25,321` over Stationary SDP). `Neural-ADP` (`+63,034`) beats Stationary SDP (`+54,696`) on `6/7` weeks (`+8,337 AUD/wk`, 95% CI `[+1,032, +17,621]`).
  - **Honest cross-region boundary (SA1 2026, zero-shot):** Region-agnostic `Rolling MILP MPC` (`+27,289`) beats NSW1-trained models zero-shot (`+22,606` L-MPC, `+18,394` N-ADP), pinpointing regional regime shift as the next adaptation boundary.
- **Value Stacking & Synergy:** Optimal negative-price curtailment adds `+4,850 AUD/wk`, 4-FCAS adds `+3,725 AUD/wk` in `Learned-MPC + V_phi` (`+5,626` in NSW1) and recovers `35.0 MWh/wk` (`54.3 MWh` in NSW1) of clipped solar (`+7,979 AUD/wk` super-additive PV+storage synergy over separate assets).
- **Mechanistic V49.3.2 Diagnostics:** Explains *why* value functions beat ad-hoc local rules — exact `0.439207 MWh` boundary layer (`90.1%` tuned-constant capture), `-584.50` vs `+833.91 AUD` opposite full-horizon outcomes from two positive local shadow duals (Spearman `−0.098`), and `49/63` fixed-weight inverse certificates (`<3×10⁻⁸ AUD` single-state regret).

## Public Links

- **Live interactive site:** https://mohamedsamirx.github.io/rl-final-project-site/
- **Public research code:** https://github.com/mohamedsamirx/RL_Final_Project
- **Public site source repo:** https://github.com/mohamedsamirx/rl-final-project-site
