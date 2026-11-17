# Final course report and presentation

This directory contains the final deliverables for the reinforcement-learning /
control course project.

## Contents

| File | Description |
|---|---|
| `final_report.md` | Full report source, self-contained with figures and tables. |
| `final_report.pdf` | 16-page PDF report. |
| `presentation.pptx` | 15-slide editable slide deck with speaker notes. |
| `presentation.pdf` | Rendered slide deck for viewing/submission. |
| `poster.pdf` | A1 landscape V49 scientific poster with public QR code. |
| `poster.html` | Poster source used for the Chrome print-to-PDF render. |
| `figures/` | Reproducible figures used by the deliverables. |
| `final_report.html` | HTML rendering used to produce the report PDF. |

## One-paragraph summary

The project studies price-contingent inventory constraints for a 20 MWh / 5 MW
battery bidding into a scenario mean-CVaR electricity-market LP. The V46
SOC-release rule beats the scalar `R = 16` by **+147.2 AUD/event (14/14)**, but
a tuned constant `R = 15.80` captures **90.1%** of the total gain; the residual
feedback advantage is **+14.6 AUD/event**, only 5/14 event wins, and a day
interval that includes zero. The effective reserve intervention is a
**0.4392 MWh boundary layer** (`16 < E < 16.439207`), and a boundary-local
policy reproduces V46 exactly. Local reserve shadow prices do **not** rank
long-term advantage: in 28 action-differing states the Spearman correlation is
**−0.098**, with realized advantages from **−584.5** to **+833.9 AUD**. The
controlled joint three-state full CVaR/charging inverse test has **no
representable case** in 18 configurations: **13/18** are converged
fixed-weight certificates and **5/18** are unconverged. Across seven CVaR
initializations and three slope caps, **49/63** are converged, **14/63** are
unconverged, and **0** are representable. The repaired single-state test is
forward-verified: the inverse supporting hyperplanes reproduce the target bid
with less than **3×10⁻⁸ AUD** objective regret. Representability is not
profitability.

## Build

```bash
cd /home/anovate/Master/Fall2026/reinforcement_learning/Final_Project_Reinforcment_Learning
export PYTHONPATH=src:scripts:.

# figures
python scripts/final_assets.py

# report Markdown -> HTML -> PDF
python scripts/final_report_build.py

# slide deck -> PDF
python scripts/final_deck.py
soffice --headless --convert-to pdf --outdir reports/final reports/final/presentation.pptx

# A1 poster -> PDF, copied to website/downloads/
python scripts/poster_assets.py
python scripts/build_v49_poster.py
```

`google-chrome` is used for the report PDF; it honors the editorial CSS,
tables, and page breaks. `python-pptx` and LibreOffice are required for the
deck; `matplotlib` and `Pillow` are required for figures.

## Verification

- Full test suite: **521 passed**.
- PPTX validation: **all validations passed**.
- Report: **16 pages**; deck: **15 slides**; poster: **A1 landscape, 1 page, 531 words**.
- Provenance manifest: regenerated in `reports/v27/v27_manifest.json`.
- Research tag: **`v49.3.2`**; final package tag **`final-v1`**.
- Public interactive site: **https://mohamedsamirx.github.io/rl-final-project-site/**
- V48 prospective branch is not pursued; its files remain provenance only.

## Suggested talk track

1. Motivation: a reserve curve is not automatically a policy improvement.
2. Model and data.
3. Headline economic result and the tuned-constant challenge.
4. The boundary layer and exact equivalence.
5. Matched-state audit and slope sensitivity.
6. Local shadow versus long-term advantage.
7. Decision-point gate as a diagnostic.
8. Representability: reduced, single-state, controlled joint test.
9. CVaR certificate.
10. Negative results and boundaries of the claims.
11. Conclusion: constraint relevance, realized action, long-term value, and
    representability are four different questions.

Speaker notes are embedded in each slide of `presentation.pptx`.
