# Final deliverables — V49.3.2

Submission package for IFT6162 Reinforcement Learning & Optimal Control.
The course-facing deliverables are the **A1 poster** and the **single-page
interactive website**. The report and slide deck remain supporting evidence.

## Map

| Deliverable | Path |
|---|---|
| A1 scientific poster, 841 × 594 mm | `poster/poster.pdf` |
| Public-ready static website | `website/index.html` |
| Final report, 16 pages | `report/final_report.pdf` |
| Slides, 15 pages | `slides/presentation.pdf` |
| Editable slides with speaker notes | `slides/presentation.pptx` |
| Corrected inverse-certificate audit | `evidence/v49_3_2_audit.md` |
| Code and data access | `evidence/CODE_ACCESS.md` |
| A4 reduction print check | `evidence/poster_a4_check.pdf` |
| Letter proof | `evidence/poster_letter_proof.pdf` |
| Oral defense rehearsal | `../docs/final_defense_2026_12_03.md` |
| Provenance manifest | `evidence/v27_manifest.json` |

## What the poster and site show

- Exact effective reserve boundary: `δ = 0.4392067575 MWh`, so V46 differs
  from `R = 16` only on `16 < E < 16.439207`.
- Matched-state funnel: 19,488 states → 1,294 bid differences → 100 cleared
  action differences → 28 audited counterfactuals.
- Economic result: +147.218 AUD/event versus `R = 16`, but tuned
  `R = 15.80` captures 90.1% of the total gain; residual feedback advantage is
  +14.55 AUD/event with 5/14 wins.
- Counterfactual result: two positive reserve shadow prices, realized
  full-event advantages of −584.50 and +833.91 AUD.
- Inverse result: single-state full certificates forward-verify with objective
  regret below 3×10⁻⁸ AUD; the joint three-state family has no tested
  representable case (13/18 converged, 5 unresolved; robust 49/63 converged,
  14 unresolved). No universal CVaR-subgradient theorem is claimed.

## Website

The site is static and buildless. Serve the folder over HTTP:

```bash
cd deliverables/website
python -m http.server 8765 --bind 127.0.0.1
```

Open `http://127.0.0.1:8765/`. Opening `index.html` directly from the file
system will not load `v49_data.json` through the browser fetch API.

The site is organized as a five-part research narrative: problem → what we
built → experiments → findings → next steps. It contains:

- Learning experiments: verified learned-critic, paired-seed, SPO+ and CEM
  results, including the negative/regime-dependent findings.
- Boundary Lab: exact allowance geometry.
- Bidding microscope: actual precomputed LP bids by price band.
- Saved-trajectory replay: 3 of 14 events, 3 policies, 2,016 intervals.
- Empirical atlas: all 14 paired events against both scalar baselines.
- Full-horizon counterfactual fork with 24 h ↔ full-event zoom.
- Inverse-optimization lab: reduced, single-state and joint certificates.
- Research ledger and limitations.
- Tiered downloads: poster and research code as primary links; slides, V49
  CSV/JSON, public site source code and provenance in an expandable
  reproducibility panel.

The replay and counterfactual data are precomputed from the simulator. The
browser never solves an LP. Times are fixed NEM UTC+10 and are not converted to
the viewer's timezone.

The dedicated V49 downloads are:

- `website/downloads/v49_events14.csv` — all 14 paired events with policy
  net values, operating/terminal decomposition, spike revenue and cycles.
- `website/downloads/v49_verification.json` — recomputed means, wins,
  counterfactual endpoints and inverse-status summary.
- `website/downloads/v49_provenance.json` — SHA256 hashes of the V49 bundle.

The old forecasting/MPC CSVs remain in the repository as unlinked provenance.

## Public interactive site and poster QR

The public, unauthenticated site is:

`https://mohamedsamirx.github.io/rl-final-project-site/`

It is served from the separate public repository
`mohamedsamirx/rl-final-project-site`, which contains only the built
`deliverables/website/` output and a `.nojekyll` marker. The QR on the poster
encodes this URL and was decoded from the generated QR asset.

The older `solar-battery-research-samir.starrymacaw7.chatgpt.site` deployment
remains owner-private and is not used for the poster.

## Verification

- Full test suite: **524 passed**.
- PPTX validation: passed.
- Poster: **A1 landscape, 1 page, about 673 extracted words**. The digital
  Letter reduction was inspected and its QR decoded.
- Report: **16 pages**; slides: **15**.
- Website data export: `website/v49_data.json`, schema 2.
